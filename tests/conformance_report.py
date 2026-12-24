"""
Run the conformance tests in examples/acceptance_tests (without rewriters)
and print a table of failing tests grouped by failure reason.

Usage: python -m tests.conformance_report [filter-substring]
"""

import collections
import os
import re
import sys
from pathlib import Path

from tabulate import tabulate

from uplc import parse, dumps, UPLCDialect, eval
from uplc.cost_model import Budget
from uplc.transformer import unique_variables
from uplc.transformer.discharge import discharge
from tests.test_acceptance import CONFORMANCE_EVAL_KWARGS

# older upstream test cases use "parse error"
PARSE_ERRORS = ("parse error", "parse/decode error")

ROOT = Path(__file__).parent.parent / "examples" / "acceptance_tests"


def leaf_dirs():
    for dirpath, dirs, files in sorted(os.walk(ROOT)):
        if not dirs:
            yield dirpath


def check(dirpath):
    """Returns None on success, otherwise a short reason string"""
    files = os.listdir(dirpath)
    src = Path(dirpath, next(f for f in files if f.endswith(".uplc"))).read_text()
    expected = Path(
        dirpath, next(f for f in files if f.endswith(".uplc.expected"))
    ).read_text()
    expected = expected.strip()
    try:
        program = parse(src)
    except Exception as e:
        if expected in PARSE_ERRORS:
            return None
        return f"parse: {type(e).__name__}: {str(e)[:60]}"
    res = eval(program, **CONFORMANCE_EVAL_KWARGS)
    if isinstance(res.result, unique_variables.FreeVariableError):
        # the reference implementation rejects free variables before evaluation
        if expected in PARSE_ERRORS:
            return None
        return f"scope: {res.result}"
    if expected in PARSE_ERRORS:
        return "parse: accepted but should fail"
    if isinstance(res.result, Exception):
        if expected == "evaluation failure":
            return None
        return f"eval: {type(res.result).__name__}: {str(res.result)[:60]}"
    if expected == "evaluation failure":
        return "eval: succeeded but should fail"
    exp_term = parse(expected).term
    a = dumps(
        unique_variables.UniqueVariableTransformer().visit(discharge(res.result)),
        dialect=UPLCDialect.LegacyAiken,
    )
    b = dumps(
        unique_variables.UniqueVariableTransformer().visit(exp_term),
        dialect=UPLCDialect.LegacyAiken,
    )
    if a != b:
        return "result mismatch"
    budget_files = [f for f in files if f.endswith("budget.expected")]
    if budget_files:
        content = Path(dirpath, budget_files[0]).read_text()
        nums = dict(re.findall(r"(cpu|mem)\s*:\s*(\d+)", content))
        if nums:
            exp_budget = Budget(int(nums["cpu"]), int(nums["mem"]))
            if exp_budget != res.cost:
                return "budget mismatch"
    return None


def main():
    flt = sys.argv[1] if len(sys.argv) > 1 else ""
    dirs = [d for d in leaf_dirs() if flt in d]
    print(f"conformance report: {len(dirs)} tests under {ROOT}", flush=True)
    by_reason = collections.defaultdict(list)
    for i, d in enumerate(dirs):
        try:
            r = check(d)
        except Exception as e:
            r = f"crash: {type(e).__name__}: {str(e)[:60]}"
        if r is not None:
            by_reason[re.sub(r"\d+", "N", r)].append(os.path.relpath(d, ROOT))
    rows = []
    for reason, ds in sorted(by_reason.items(), key=lambda x: -len(x[1])):
        groups = collections.Counter("/".join(p.split("/")[:3]) for p in ds)
        rows.append(
            [len(ds), reason, ", ".join(f"{g}({n})" for g, n in groups.most_common(8))]
        )
    print(
        tabulate(rows, headers=["n", "reason", "groups"], maxcolwidths=[None, 50, 90])
    )
    n_fail = sum(len(v) for v in by_reason.values())
    print(f"summary: {len(dirs) - n_fail} passed, {n_fail} failed")


if __name__ == "__main__":
    main()
