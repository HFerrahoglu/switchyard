import pytest

from bench.quant import extract_answer, mcnemar, normalize, summarize, wilson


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
