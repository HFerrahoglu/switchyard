"""Checks a candidate HumanEval+ solution: the original tests plus every base and plus input
compared against the reference solution. Reads a JSON spec on stdin, prints a JSON verdict."""

import copy
import json
import math
import sys


def same(actual, expected, atol):
    if isinstance(actual, float) or isinstance(expected, float):
        try:
            return math.isclose(actual, expected, rel_tol=1e-6, abs_tol=atol or 1e-9)
        except TypeError:
            return False
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(same(a, e, atol) for a, e in zip(actual, expected))
    return actual == expected


def verdict(ok, reason=""):
    sys.stdout.write("\n" + json.dumps({"ok": ok, "reason": reason}))


def main():
    spec = json.loads(sys.stdin.read())
    sys.setrecursionlimit(10_000)
    reference_ns, candidate_ns = {}, {}
    exec(spec["reference"], reference_ns)
    reference = reference_ns[spec["entry_point"]]
    try:
        exec(spec["candidate"], candidate_ns)
        candidate = candidate_ns[spec["entry_point"]]
    except BaseException as exc:
        return verdict(False, f"load: {type(exc).__name__}: {exc}"[:300])

    try:
        test_ns = dict(candidate_ns)
        exec(spec["test"], test_ns)
        test_ns["check"](candidate)
    except BaseException as exc:
        return verdict(False, f"base tests: {type(exc).__name__}"[:300])

    for i, args in enumerate(spec["inputs"]):
        expected = reference(*copy.deepcopy(args))
        try:
            actual = candidate(*copy.deepcopy(args))
        except BaseException as exc:
            return verdict(False, f"plus input {i}: {type(exc).__name__}")
        if not same(actual, expected, spec["atol"]):
            return verdict(False, f"plus input {i}: wrong output")
    verdict(True)


if __name__ == "__main__":
    main()
