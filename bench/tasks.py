from __future__ import annotations

import gzip
import json
import random
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "bench" / "data"
CHECKER = Path(__file__).with_name("code_check.py")

SOURCES = {
    "gsm8k.jsonl": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "math500.jsonl": "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl",
    "aime2024.json": "https://datasets-server.huggingface.co/rows?dataset=HuggingFaceH4/aime_2024&config=default&split=train&offset=0&length=100",
    "aime2025-I.jsonl": "https://huggingface.co/datasets/opencompass/AIME2025/resolve/main/aime2025-I.jsonl",
    "aime2025-II.jsonl": "https://huggingface.co/datasets/opencompass/AIME2025/resolve/main/aime2025-II.jsonl",
    "humanevalplus.jsonl.gz": "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
}

MATH_SYSTEM = "Solve the problem. Finish with a last line in the form 'Answer: <integer>'."
CODE_PROMPT = (
    "Complete the following Python function. Reply with the full implementation, "
    "including any imports it needs, in a single ```python code block.\n\n"
)
TOKENS_PER_RECORD = 10
NUMBER = r"-?\d[\d,]*(?:\.\d+)?"


@dataclass
class Item:
    id: str
    dataset: str
    messages: list[dict]
    expected: object
    extra: dict = field(default_factory=dict)


@dataclass
class Graded:
    id: str
    correct: bool
    predicted: object = None
    detail: str = ""


def fetch(name: str) -> Path:
    path = DATA / name
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        response = httpx.get(SOURCES[name], follow_redirects=True, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


def read_jsonl(name: str) -> list[dict]:
    path = fetch(name)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize(value: str) -> str:
    value = value.replace(",", "").strip()
    try:
        number = float(value)
    except ValueError:
        return value
    return str(int(number)) if number.is_integer() else str(number)


def extract_answer(text: str) -> str | None:
    found = (
        re.findall(rf"answer\W{{0,6}}(?:\\boxed\{{)?\s*({NUMBER})", text, flags=re.I)
        or re.findall(rf"\\boxed\{{\s*({NUMBER})\s*\}}", text)
        or re.findall(NUMBER, text)
    )
    return normalize(found[-1]) if found else None


def math_item(id: str, dataset: str, question: str, answer: str) -> Item:
    messages = [{"role": "system", "content": MATH_SYSTEM}, {"role": "user", "content": question}]
    return Item(id, dataset, messages, normalize(answer))


def math_items(n_gsm8k: int, n_math: int, seed: int) -> list[Item]:
    gsm8k = [
        math_item(f"gsm8k/{i}", "gsm8k", r["question"], r["answer"].split("####")[-1])
        for i, r in enumerate(read_jsonl("gsm8k.jsonl"))
    ]
    math500 = [
        math_item(r["unique_id"], "math500", r["problem"], r["answer"])
        for r in read_jsonl("math500.jsonl")
        if re.fullmatch(r"-?\d+", r["answer"].strip())
    ]
    rng = random.Random(seed)
    return rng.sample(gsm8k, min(n_gsm8k, len(gsm8k))) + rng.sample(math500, min(n_math, len(math500)))


def aime_answer(answer: object) -> str:
    """AIME answers are integers from 0 to 999; some datasets add LaTeX such as 336^\\circ."""
    return normalize(re.search(r"\d+", str(answer)).group(0))


def aime_items() -> list[Item]:
    rows = [r["row"] for r in json.loads(fetch("aime2024.json").read_text(encoding="utf-8"))["rows"]]
    items = [math_item(f"aime2024/{r['id']}", "aime2024", r["problem"], aime_answer(r["answer"])) for r in rows]
    for part in ("I", "II"):
        for i, r in enumerate(read_jsonl(f"aime2025-{part}.jsonl"), 1):
            items.append(math_item(f"aime2025/{part}-{i}", "aime2025", r["question"], aime_answer(r["answer"])))
    return items


def regrade(rows: list[dict]) -> list[dict]:
    for row in rows:
        if row["dataset"].startswith("aime") and row.get("expected") is not None and not row.get("error"):
            row["expected"] = aime_answer(row["expected"])
            row["correct"] = row.get("predicted") == row["expected"]
    return rows


def grade_math(item: Item, text: str) -> list[Graded]:
    predicted = extract_answer(text)
    return [Graded(item.id, predicted == item.expected, predicted)]


def code_items(limit: int | None = None) -> list[Item]:
    items = []
    for r in read_jsonl("humanevalplus.jsonl.gz")[:limit]:
        messages = [{"role": "user", "content": CODE_PROMPT + r["prompt"]}]
        spec = {
            "prompt": r["prompt"],
            "reference": r["prompt"] + r["canonical_solution"],
            "entry_point": r["entry_point"],
            "test": r["test"],
            "inputs": r["base_input"] + r["plus_input"],
            "atol": r["atol"],
        }
        items.append(Item(r["task_id"], "humaneval+", messages, spec))
    return items


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    return blocks[-1] if blocks else text


def run_code_check(spec: dict, candidate: str, timeout: float = 60) -> tuple[bool, str]:
    payload = json.dumps({**spec, "candidate": f"{spec['prompt']}\n    pass\n\n{candidate}"})
    with tempfile.TemporaryDirectory() as workdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(CHECKER)],
                input=payload, capture_output=True, text=True, encoding="utf-8", timeout=timeout, cwd=workdir,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    try:
        verdict = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return False, f"checker crashed: {proc.stderr[-300:]}"
    return verdict["ok"], verdict["reason"]


def grade_code(item: Item, text: str) -> list[Graded]:
    ok, reason = run_code_check(item.expected, extract_code(text))
    return [Graded(item.id, ok, None, reason)]


def near_miss(key: str, rng: random.Random) -> str:
    i = rng.randrange(len(key))
    return key[:i] + rng.choice([c for c in "0123456789abcdef" if c != key[i]]) + key[i + 1 :]


def longctx_items(tokens: int, prompts: int, keys_per_prompt: int, seed: int, decoys: int = 0) -> list[Item]:
    rng = random.Random(seed * 1_000_003 + tokens)
    size = tokens // TOKENS_PER_RECORD
    label = f"kv-{tokens // 1000}k"
    items = []
    for p in range(prompts):
        records: dict[str, str] = {}
        while len(records) < size:
            records[f"{rng.getrandbits(32):08x}"] = f"{rng.randrange(10**6):06d}"
        keys = list(records)
        asked = sorted(rng.sample(range(size), keys_per_prompt))
        lines = [f"{k}: {v}" for k, v in records.items()]
        for i in asked:
            for _ in range(decoys):
                decoy = near_miss(keys[i], rng)
                if decoy not in records:
                    lines.insert(rng.randrange(len(lines) + 1), f"{decoy}: {rng.randrange(10**6):06d}")
        body = "\n".join(lines)
        question = (
            "Below is a list of records, one per line, in the form `key: value`.\n\n"
            f"{body}\n\n"
            "Return the values for the following keys as a JSON object that maps each key to its value. "
            f"Reply with the JSON object only.\nKeys: {', '.join(keys[i] for i in asked)}"
        )
        expected = {keys[i]: records[keys[i]] for i in asked}
        depths = {keys[i]: round(i / size, 2) for i in asked}
        items.append(Item(f"{label}/{p}", label, [{"role": "user", "content": question}], expected, {"depth": depths}))
    return items


def grade_longctx(item: Item, text: str) -> list[Graded]:
    match = re.search(r"\{.*\}", text, flags=re.S)
    try:
        answer = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        answer = {}
    if not isinstance(answer, dict):
        answer = {}
    return [
        Graded(f"{item.id}/{key}", str(answer.get(key, "")).strip() == value, answer.get(key), f"depth {item.extra['depth'][key]}")
        for key, value in item.expected.items()
    ]


def sub_ids(item: Item) -> list[str]:
    if item.dataset.startswith("kv-"):
        return [f"{item.id}/{key}" for key in item.expected]
    return [item.id]


GRADERS = {"math": grade_math, "aime": grade_math, "code": grade_code, "longctx": grade_longctx}
