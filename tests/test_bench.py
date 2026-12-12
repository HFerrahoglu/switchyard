import pytest

from bench.quant import extract_answer, mcnemar, normalize, paired_difference, summarize, wilson
from bench.tasks import Item, extract_code, grade_longctx, longctx_items, run_code_check

SPEC = {
    "prompt": "from typing import List\n\ndef total(xs: List[int]) -> int:\n",
    "reference": "from typing import List\n\ndef total(xs: List[int]) -> int:\n    return sum(xs)\n",
    "entry_point": "total",
    "test": "def check(candidate):\n    assert candidate([1, 2]) == 3\n",
    "inputs": [[[1, 2, 3]], [[]], [[-5, 5]]],
    "atol": 0,
}


def test_code_check_accepts_a_correct_solution():
    assert run_code_check(SPEC, "def total(xs: List[int]) -> int:\n    return sum(xs)\n") == (True, "")


def test_code_check_catches_failures_only_the_extra_inputs_reveal():
    ok, reason = run_code_check(SPEC, "def total(xs):\n    return xs[0] + xs[1]\n")
    assert not ok
    assert reason.startswith("plus input")


def test_code_check_times_out():
    assert run_code_check(SPEC, "def total(xs):\n    while True:\n        pass\n", timeout=2) == (False, "timeout")


def test_extract_code_takes_the_last_python_block():
    text = "Idea:\n```python\nx = 1\n```\nFinal:\n```python\ndef f():\n    return 2\n```"
    assert extract_code(text) == "def f():\n    return 2\n"


def test_longctx_items_hit_the_requested_size():
    item = longctx_items(10_000, 1, 4, seed=0)[0]
    assert item.dataset == "kv-10k"
    assert len(item.expected) == 4
    assert all(key in item.messages[0]["content"] for key in item.expected)


def test_longctx_decoys_differ_from_asked_keys_by_one_character():
    item = longctx_items(2_000, 1, 2, seed=0, decoys=3)[0]
    lines = item.messages[0]["content"].splitlines()
    for key in item.expected:
        close = [line[:8] for line in lines if len(line) > 9 and line[8] == ":" and line[:8] != key
                 and sum(a != b for a, b in zip(line[:8], key)) == 1]
        assert len(close) == 3


def test_longctx_grading_is_per_key():
    item = Item("kv/0", "kv-1k", [], {"aa": "000001", "bb": "000002"}, {"depth": {"aa": 0.1, "bb": 0.9}})
    graded = grade_longctx(item, 'Sure: {"aa": "000001", "bb": "999999"}')
    assert [g.correct for g in graded] == [True, False]


def test_paired_difference_clusters_by_problem():
    rows = []
    for p in range(20):
        for sample in range(2):
            rows.append({"id": f"p{p}", "problem": f"p{p}", "arm": "a", "sample": sample, "correct": True})
            rows.append({"id": f"p{p}", "problem": f"p{p}", "arm": "b", "sample": sample, "correct": p % 2 == 0})
    diff, low, high = paired_difference(rows, "a", "b")
    assert diff == pytest.approx(0.5)
    assert low < 0.5 < high


@pytest.mark.parametrize(
    "text, expected",
    [
        ("so 3 + 4 = 7.\nAnswer: 7", "7"),
        ("**Answer:** 1,250", "1250"),
        ("Answer: $\\boxed{42}$", "42"),
        ("The total is \\boxed{-3}.", "-3"),
        ("First 12, then 15 apples", "15"),
        ("Answer: 18.0", "18"),
        ("Answer: 2\n...on second thought\nAnswer: 5", "5"),
        ("no digits here", None),
    ],
)
def test_extract_answer(text, expected):
    assert extract_answer(text) == expected


def test_normalize_keeps_fractions_and_text():
    assert normalize("3.50") == "3.5"
    assert normalize("1,000") == "1000"
    assert normalize("pi") == "pi"


def test_wilson_interval_contains_point_estimate():
    low, high = wilson(80, 100)
    assert low < 0.8 < high
    assert wilson(0, 0) == (0.0, 0.0)


def test_mcnemar_counts_discordant_pairs():
    rows = [
        {"id": "1", "quant": "fp8", "correct": True}, {"id": "1", "quant": "fp4", "correct": False},
        {"id": "2", "quant": "fp8", "correct": True}, {"id": "2", "quant": "fp4", "correct": True},
        {"id": "3", "quant": "fp8", "correct": False}, {"id": "3", "quant": "fp4", "correct": True},
    ]
    only_fp8, only_fp4, p = mcnemar(rows, "fp8", "fp4")
    assert (only_fp8, only_fp4) == (1, 1)
    assert p == 1.0


def test_failed_requests_are_left_out_of_paired_comparisons():
    rows = [
        {"id": "1", "arm": "fp8", "correct": True, "error": None},
        {"id": "1", "arm": "fp4", "error": "budget"},
        {"id": "2", "arm": "fp8", "correct": True, "error": None},
        {"id": "2", "arm": "fp4", "correct": False, "error": None},
    ]
    assert mcnemar(rows, "fp8", "fp4")[:2] == (1, 0)


def test_many_arms_are_compared_against_the_first_one():
    rows = []
    for arm, right in (("ref", True), ("x", False), ("y", True)):
        rows += [{"id": f"p{i}", "problem": f"p{i}", "dataset": "d", "arm": arm, "error": None, "correct": right,
                  "latency_s": 1.0, "completion_tokens": 10, "finish_reason": "stop"} for i in range(5)]
    report = summarize(rows, "m", order=["ref", "x", "y"])
    assert "Paired comparison against ref" in report
    assert "**x, d**: -100.0 pp" in report
    assert "**y, d**: +0.0 pp" in report


def test_arms_map_to_quantization_filters_or_pinned_providers():
    from bench.quant import provider_for

    assert provider_for("fp4") == {"quantizations": ["fp4"]}
    assert provider_for("deepinfra/fp8") == {"only": ["deepinfra/fp8"]}
    assert provider_for("deepseek") == {"only": ["deepseek"]}


def test_reference_arm_without_any_answers_is_skipped():
    rows = [{"id": f"p{i}", "problem": f"p{i}", "dataset": "d", "arm": "dead", "error": "no endpoint"} for i in range(3)]
    for arm in ("a", "b", "c"):
        rows += [{"id": f"p{i}", "problem": f"p{i}", "dataset": "d", "arm": arm, "error": None, "correct": True,
                  "latency_s": 1.0, "completion_tokens": 10, "finish_reason": "stop"} for i in range(3)]
    assert "Paired comparison against a" in summarize(rows, "m", order=["dead", "a", "b", "c"])


def test_runs_must_fit_within_the_key_limit():
    from bench.quant import check_budget

    check_budget(None, None)
    check_budget(0.93, 0.5)
    with pytest.raises(SystemExit, match="more than"):
        check_budget(0.93, 2.0)
    with pytest.raises(SystemExit, match="--max-cost"):
        check_budget(0.93, None)


def test_truncated_responses_are_counted():
    rows = [{"id": "1", "dataset": "d", "arm": "a", "error": None, "correct": False, "latency_s": 1.0,
             "completion_tokens": 8192, "finish_reason": "length", "provider": "P"}]
    assert "| a | d | 1 | 0.0% |" in summarize(rows, "m")
    assert "| 1 |\n" in summarize(rows, "m")


def test_mcnemar_flags_one_sided_differences():
    rows = []
    for i in range(10):
        rows += [{"id": str(i), "quant": "a", "correct": True}, {"id": str(i), "quant": "b", "correct": False}]
    assert mcnemar(rows, "a", "b")[2] < 0.01


def test_summary_counts_errors_as_wrong():
    rows = [
        {"quant": "fp8", "dataset": "gsm8k", "error": None, "correct": True, "latency_s": 1.0,
         "completion_tokens": 100, "cost": 0.001, "provider": "A"},
        {"quant": "fp8", "dataset": "gsm8k", "error": "HTTP 500", "provider": None},
    ]
    report = summarize(rows, "m")
    assert "| fp8 | gsm8k | 2 | 50.0% |" in report
    assert "| fp8 | A | 1 | 100.0% | 1.0 | 100 |" in report
