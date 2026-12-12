"""Compare one OpenRouter model across provider quantizations (or individual providers)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import httpx

from bench.tasks import (
    GRADERS,
    Item,
    aime_items,
    code_items,
    extract_answer,
    longctx_items,
    math_items,
    normalize,
    regrade,
    sub_ids,
)

__all__ = ["extract_answer", "mcnemar", "normalize", "paired_difference", "summarize", "wilson"]

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
RETRYABLE = {408, 429, 500, 502, 503, 504}


def load_env(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.strip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def arm_of(row: dict) -> str:
    return row.get("arm") or row["quant"]


def problem_of(row: dict) -> str:
    return row.get("problem") or row["id"]


def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def mcnemar(rows: list[dict], a: str, b: str) -> tuple[int, int, float]:
    results = defaultdict(dict)
    for row in rows:
        if not row.get("error"):
            results[(row["id"], row.get("sample", 0))][arm_of(row)] = bool(row.get("correct"))
    pairs = [r for r in results.values() if a in r and b in r]
    only_a = sum(1 for r in pairs if r[a] and not r[b])
    only_b = sum(1 for r in pairs if r[b] and not r[a])
    n = only_a + only_b
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n if n else 0.5
    return only_a, only_b, min(1.0, 2 * tail)


def paired_difference(rows: list[dict], a: str, b: str, iters: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    scores = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if not row.get("error"):
            scores[problem_of(row)][arm_of(row)].append(bool(row.get("correct")))
    diffs = [
        statistics.mean(s[a]) - statistics.mean(s[b])
        for s in scores.values()
        if s[a] and s[b]
    ]
    if not diffs:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    boots = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(iters))
    return statistics.mean(diffs), boots[int(0.025 * iters)], boots[int(0.975 * iters) - 1]


def truncated(rows: list[dict]) -> int:
    return sum(1 for r in rows if r.get("latency_s") is not None and r.get("finish_reason") == "length")


def summarize(rows: list[dict], model: str, order: list[str] | None = None) -> str:
    reasoning = rows[0].get("reasoning", "off") if rows else "off"
    groups = defaultdict(list)
    for row in rows:
        groups[(arm_of(row), row["dataset"])].append(row)
        groups[(arm_of(row), "all")].append(row)
    if len({row["dataset"] for row in rows}) == 1:
        groups = {key: value for key, value in groups.items() if key[1] != "all"}

    lines = [
        f"Model: `{model}`, reasoning: {reasoning}",
        "",
        "| arm | dataset | n | accuracy | 95% CI | errors | median latency (s) | avg completion tokens | cost ($) | truncated |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (arm, dataset), group in sorted(groups.items()):
        done = [r for r in group if not r["error"]]
        correct = sum(bool(r.get("correct")) for r in done)
        low, high = wilson(correct, len(group))
        billed = [r for r in done if r.get("latency_s") is not None]
        latency = statistics.median(r["latency_s"] for r in billed) if billed else 0
        tokens = statistics.mean(r["completion_tokens"] for r in billed) if billed else 0
        cost = sum(r.get("cost") or 0 for r in done)
        lines.append(
            f"| {arm} | {dataset} | {len(group)} | {correct / len(group):.1%} | {low:.1%}–{high:.1%} "
            f"| {len(group) - len(done)} | {latency:.1f} | {tokens:.0f} | {cost:.4f} | {truncated(done)} |"
        )

    present = sorted({arm_of(row) for row in rows if not row.get("error")})
    datasets = sorted({row["dataset"] for row in rows})
    if len(present) == 2:
        pairs = [tuple(present)]
        lines += ["", f"Paired comparison, {present[0]} − {present[1]}:", ""]
    else:
        ordered = [a for a in order or [] if a in present] or present
        pairs = [(arm, ordered[0]) for arm in ordered[1:]]
        lines += ["", f"Paired comparison against {ordered[0]}:", ""]
    for a, b in pairs:
        for dataset in [*datasets, "all"] if len(datasets) > 1 else datasets:
            subset = rows if dataset == "all" else [r for r in rows if r["dataset"] == dataset]
            only_a, only_b, p = mcnemar(subset, a, b)
            diff, low, high = paired_difference(subset, a, b)
            label = dataset if len(pairs) == 1 else f"{a}, {dataset}"
            lines.append(
                f"- **{label}**: {diff * 100:+.1f} pp (95% CI {low * 100:+.1f} to {high * 100:+.1f}); "
                f"only {a} correct {only_a}, only {b} correct {only_b}, exact McNemar p = {p:.2f}"
            )

    providers = defaultdict(list)
    for row in rows:
        if row.get("provider"):
            providers[(arm_of(row), row["provider"])].append(row)
    lines += [
        "",
        "| arm | provider | n | accuracy | median latency (s) | avg completion tokens | truncated |",
        "|---|---|---|---|---|---|---|",
    ]
    for (arm, provider), group in sorted(providers.items(), key=lambda kv: (kv[0][0], -len(kv[1]))):
        accuracy = sum(bool(r.get("correct")) for r in group) / len(group)
        billed = [r for r in group if r.get("latency_s") is not None]
        latency = statistics.median(r["latency_s"] for r in billed) if billed else 0
        tokens = statistics.mean(r["completion_tokens"] for r in billed) if billed else 0
        lines.append(
            f"| {arm} | {provider} | {len(group)} | {accuracy:.1%} | {latency:.1f} | {tokens:.0f} | {truncated(group)} |"
        )
    return "\n".join(lines) + "\n"


QUANTIZATIONS = {"int4", "int8", "fp4", "fp6", "fp8", "fp16", "bf16", "fp32", "unknown"}


def provider_for(arm: str) -> dict:
    return {"quantizations": [arm]} if arm in QUANTIZATIONS else {"only": [arm]}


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


class Budget:
    def __init__(self, limit: float | None) -> None:
        self.limit = limit
        self.spent = 0.0

    def exhausted(self) -> bool:
        return self.limit is not None and self.spent >= self.limit


async def solve(http, sem, args, budget: Budget, grade, arm: str, sample: int, item: Item) -> list[dict]:
    base = {
        "problem": item.id, "dataset": item.dataset, "arm": arm, "sample": sample,
        "reasoning": args.reasoning, "error": None,
    }
    def failed(error: str) -> list[dict]:
        return [{**base, "id": sub, "error": error} for sub in sub_ids(item)]

    async with sem:
        if budget.exhausted():
            return failed("budget")
        body = {
            "model": args.model,
            "messages": item.messages,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "provider": provider_for(arm),
            "usage": {"include": True},
        }
        if args.reasoning != "off":
            body["reasoning"] = {"effort": args.reasoning}
        data, error, latency = await call(http, body)

    if not data:
        return failed(error)
    usage = data.get("usage") or {}
    budget.spent += usage.get("cost") or 0
    choice = data["choices"][0]
    graded = await asyncio.to_thread(grade, item, choice["message"].get("content") or "")
    request = {
        "provider": data.get("provider"),
        "finish_reason": choice.get("finish_reason"),
        "latency_s": round(latency, 2),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
        "cost": usage.get("cost", 0.0),
    }
    rows = []
    for index, g in enumerate(graded):
        billing = request if index == 0 else {**request, "latency_s": None, "cost": 0.0, "completion_tokens": 0}
        rows.append({
            **base, **billing, "id": g.id, "expected": None if args.task == "code" else str(item.expected),
            "predicted": g.predicted, "correct": g.correct, "detail": g.detail,
        })
    return rows


def build_items(args) -> list[Item]:
    if args.task == "math":
        return math_items(args.gsm8k, args.math, args.seed)
    if args.task == "aime":
        return aime_items()[: args.limit]
    if args.task == "code":
        return code_items(args.limit)
    return [
        item
        for tokens in args.context
        for item in longctx_items(tokens, args.prompts, args.keys, args.seed, args.decoys)
    ]


def key_remaining(key: str) -> float | None:
    response = httpx.get("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"}, timeout=30)
    response.raise_for_status()
    return response.json()["data"].get("limit_remaining")


def check_budget(remaining: float | None, max_cost: float | None) -> None:
    if remaining is None:
        return
    if max_cost is None:
        raise SystemExit(f"This key has ${remaining:.2f} left; pass --max-cost to set how much this run may spend.")
    if max_cost > remaining:
        raise SystemExit(f"--max-cost ${max_cost:.2f} is more than the ${remaining:.2f} left on this key.")


async def run(args) -> list[dict]:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set; add it to .env")
    check_budget(key_remaining(key), args.max_cost)
    items = build_items(args)
    grade = GRADERS[args.task]
    sem = asyncio.Semaphore(args.concurrency)
    budget = Budget(args.max_cost)
    headers = {"Authorization": f"Bearer {key}", "X-Title": "switchyard-bench"}
    async with httpx.AsyncClient(headers=headers, timeout=args.timeout) as http:
        tasks = [
            solve(http, sem, args, budget, grade, arm, sample, item)
            for sample in range(args.samples)
            for arm in args.arms
            for item in items
        ]
        rows = []
        for i, task in enumerate(asyncio.as_completed(tasks), 1):
            rows.extend(await task)
            print(f"\r{i}/{len(tasks)}  ${budget.spent:.3f}", end="", flush=True)
    print()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["math", "aime", "code", "longctx"], default="math")
    parser.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1017")
    parser.add_argument("--arms", "--quant", nargs="+", default=["fp8", "fp4"],
                        help="quantizations (fp8, fp4) or provider tags (deepinfra/fp8)")
    parser.add_argument("--samples", type=int, default=1, help="samples per problem and arm")
    parser.add_argument("--gsm8k", type=int, default=100, help="math task: GSM8K problems to sample")
    parser.add_argument("--math", type=int, default=100, help="math task: integer-answer MATH-500 problems to sample")
    parser.add_argument("--limit", type=int, help="aime and code tasks: use only the first N problems")
    parser.add_argument("--context", type=int, nargs="+", default=[32_000, 128_000], help="longctx task: prompt sizes in tokens")
    parser.add_argument("--prompts", type=int, default=40, help="longctx task: prompts per size")
    parser.add_argument("--keys", type=int, default=4, help="longctx task: keys asked per prompt")
    parser.add_argument("--decoys", type=int, default=0, help="longctx task: near-miss keys added per asked key")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reasoning", choices=["off", "low", "medium", "high"], default="off")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-cost", type=float, help="stop sending requests after this many USD")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--dry-run", action="store_true", help="build the items and exit")
    parser.add_argument("--report", type=Path, help="rebuild the report from an existing results .jsonl")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    if args.report:
        rows = regrade([json.loads(line) for line in args.report.read_text(encoding="utf-8").splitlines()])
        args.report.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        report = summarize(rows, args.model, args.arms)
        args.report.with_suffix(".md").write_text(report, encoding="utf-8")
        print(report)
        return

    load_env()
    if args.dry_run:
        items = build_items(args)
        total = len(items) * len(args.arms) * args.samples
        print(f"{len(items)} items x {len(args.arms)} arms x {args.samples} samples = {total} requests")
        return

    rows = asyncio.run(run(args))
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}-{args.task}"
    (RESULTS / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    report = summarize(rows, args.model, args.arms)
    (RESULTS / f"{name}.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
