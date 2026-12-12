"""Compare one OpenRouter model across provider quantizations on math word problems."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "bench" / "data"
RESULTS = ROOT / "bench" / "results"
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
SOURCES = {
    "gsm8k": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "math500": "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl",
}
SYSTEM = "Solve the problem. Finish with a last line in the form 'Answer: <integer>'."
NUMBER = r"-?\d[\d,]*(?:\.\d+)?"
RETRYABLE = {408, 429, 500, 502, 503, 504}


def load_env(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.strip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def fetch(name: str) -> list[dict]:
    path = DATA / f"{name}.jsonl"
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        response = httpx.get(SOURCES[name], follow_redirects=True, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def problems(n_gsm8k: int, n_math: int, seed: int) -> list[dict]:
    gsm8k = [
        {"id": f"gsm8k/{i}", "dataset": "gsm8k", "question": r["question"],
         "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
        for i, r in enumerate(fetch("gsm8k"))
    ]
    math500 = [
        {"id": r["unique_id"], "dataset": "math500", "question": r["problem"], "answer": r["answer"].strip()}
        for r in fetch("math500")
        if re.fullmatch(r"-?\d+", r["answer"].strip())
    ]
    rng = random.Random(seed)
    return rng.sample(gsm8k, min(n_gsm8k, len(gsm8k))) + rng.sample(math500, min(n_math, len(math500)))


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


def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


async def call(http: httpx.AsyncClient, body: dict) -> tuple[dict | None, str | None, float]:
    error = None
    for attempt in range(4):
        started = time.perf_counter()
        try:
            response = await http.post(OPENROUTER, json=body)
        except httpx.HTTPError as exc:
            error = type(exc).__name__
        else:
            elapsed = time.perf_counter() - started
            data = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
            if response.status_code == 200 and data.get("choices"):
                return data, None, elapsed
            error = (data.get("error") or {}).get("message") or f"HTTP {response.status_code}"
            if response.status_code not in RETRYABLE and response.status_code != 200:
                break
        await asyncio.sleep(2**attempt)
    return None, error, 0.0


async def solve(http: httpx.AsyncClient, sem: asyncio.Semaphore, args, quant: str, problem: dict) -> dict:
    body = {
        "model": args.model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": problem["question"]}],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "provider": {"quantizations": [quant]},
        "usage": {"include": True},
    }
    async with sem:
        data, error, latency = await call(http, body)
    row = {"id": problem["id"], "dataset": problem["dataset"], "quant": quant, "expected": problem["answer"], "error": error}
    if data:
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        predicted = extract_answer(choice["message"].get("content") or "")
        row |= {
            "provider": data.get("provider"),
            "predicted": predicted,
            "correct": predicted == normalize(problem["answer"]),
            "finish_reason": choice.get("finish_reason"),
            "latency_s": round(latency, 2),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "cost": usage.get("cost", 0.0),
        }
    return row


def summarize(rows: list[dict], model: str) -> str:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["quant"], row["dataset"])].append(row)
        groups[(row["quant"], "all")].append(row)

    lines = [
        f"Model: `{model}`",
        "",
        "| quantization | dataset | n | accuracy | 95% CI | errors | median latency (s) | avg completion tokens | cost ($) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (quant, dataset), group in sorted(groups.items()):
        done = [r for r in group if not r["error"]]
        correct = sum(r["correct"] for r in done)
        low, high = wilson(correct, len(group))
        latency = statistics.median(r["latency_s"] for r in done) if done else 0
        tokens = statistics.mean(r["completion_tokens"] for r in done) if done else 0
        cost = sum(r["cost"] or 0 for r in done)
        lines.append(
            f"| {quant} | {dataset} | {len(group)} | {correct / len(group):.1%} | {low:.1%}–{high:.1%} "
            f"| {len(group) - len(done)} | {latency:.1f} | {tokens:.0f} | {cost:.4f} |"
        )

    providers = defaultdict(lambda: defaultdict(int))
    for row in rows:
        if row.get("provider"):
            providers[row["quant"]][row["provider"]] += 1
    lines.append("")
    for quant, counts in sorted(providers.items()):
        served = ", ".join(f"{name} ({n})" for name, n in sorted(counts.items(), key=lambda kv: -kv[1]))
        lines.append(f"- **{quant}** served by: {served}")
    return "\n".join(lines) + "\n"


async def run(args) -> list[dict]:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set; add it to .env")
    items = problems(args.gsm8k, args.math, args.seed)
    sem = asyncio.Semaphore(args.concurrency)
    headers = {"Authorization": f"Bearer {key}", "X-Title": "switchyard-bench"}
    async with httpx.AsyncClient(headers=headers, timeout=args.timeout) as http:
        tasks = [solve(http, sem, args, quant, p) for quant in args.quant for p in items]
        rows = []
        for i, task in enumerate(asyncio.as_completed(tasks), 1):
            rows.append(await task)
            print(f"\r{i}/{len(tasks)}", end="", flush=True)
    print()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1017")
    parser.add_argument("--quant", nargs="+", default=["fp8", "fp4"])
    parser.add_argument("--gsm8k", type=int, default=100, help="GSM8K problems to sample")
    parser.add_argument("--math", type=int, default=100, help="integer-answer MATH-500 problems to sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--dry-run", action="store_true", help="load the problems and exit")
    args = parser.parse_args()

    load_env()
    if args.dry_run:
        items = problems(args.gsm8k, args.math, args.seed)
        print(f"{len(items)} problems x {len(args.quant)} quantizations = {len(items) * len(args.quant)} requests")
        return

    rows = asyncio.run(run(args))
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    (RESULTS / f"{stamp}-quant.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    report = summarize(rows, args.model)
    (RESULTS / f"{stamp}-quant.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
