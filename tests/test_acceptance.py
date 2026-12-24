import json
from pathlib import Path
import os
import re

from parameterized import parameterized
import unittest

from uplc import parse, dumps, UPLCDialect, eval
from uplc.cost_model import Budget
from uplc.protocol_version import NEWEST_PROTOCOL_VERSION, PlutusVersion
from uplc.transformer.unique_variables import UniqueVariableTransformer
from uplc.util import NodeTransformer
from uplc.transformer import unique_variables
from uplc.transformer.discharge import discharge
from uplc.optimizer import (
    pre_evaluation,
    remove_force_delay,
    pre_apply_args,
    deduplicate,
    inline_variables,
)

acceptance_test_path = Path(__file__).parent.parent / "examples/acceptance_tests"

# The conformance tests are generated with the newest semantics
# (newest protocol version and semantics variant, default cost model parameters)
# and without a budget limit (costs saturate at the maximum 64 bit integer)
CONFORMANCE_EVAL_KWARGS = dict(
    protocol_version=NEWEST_PROTOCOL_VERSION,
    plutus_version=PlutusVersion.PlutusV3,
    budget=Budget(2**63 - 1, 2**63 - 1),
)


def acceptance_test_dirs():
    res = []
    for dirpath, dirs, files in sorted(os.walk(acceptance_test_path, topdown=True)):
        if dirs:
            # not a leaf directory
            continue
        res.append(dirpath)
    return res


rewriters = [
    # No transformation -> Checks conformance of implementation of the CEK machine
    NodeTransformer,
    # Rewriting variable names for unique names
    unique_variables.UniqueVariableTransformer,
    # Pre-evaluating subterms - here it will always evaluate the whole expression as there are no missing variables
    pre_evaluation.PreEvaluationOptimizer,
    # Force Delay Removal
    remove_force_delay.ForceDelayRemover,
    # Apply lambda pre-application
    pre_apply_args.ApplyLambdaTransformer,
    # Apply deduplication
    deduplicate.Deduplicate,
    # Inline single-use variables in guaranteed positions
    inline_variables.InlineVariableOptimizer,
]


class AcceptanceTests(unittest.TestCase):
    # check that none of these transformers change semantics
    @parameterized.expand(
        (f"{path}_{rewriter.__name__}", path, rewriter)
        for path in acceptance_test_dirs()
        for rewriter in rewriters
    )
    def test_acceptance_tests(self, _, dirpath, rewriter):
        files = os.listdir(dirpath)
        input_file = next(f for f in files if f.endswith("uplc"))
        input_file_path = os.path.join(dirpath, input_file)
        with open(input_file_path, "r") as fp:
            input = fp.read()
        output_file = next(f for f in files if f.endswith("uplc.expected"))
        output_file_path = os.path.join(dirpath, output_file)
        with open(output_file_path, "r") as fp:
            output = fp.read().strip()
        try:
            input_parsed = parse(input, filename=input_file_path)
        except Exception:
            self.assertIn(
                output,
                ("parse error", "parse/decode error"),
                "Parsing program failed unexpectedly",
            )
            return
        try:
            input_parsed = rewriter().visit(
                UniqueVariableTransformer().visit(input_parsed)
            )
        except unique_variables.FreeVariableError:
            # the reference implementation rejects free variables before evaluation
            self.assertIn(
                output,
                ("parse error", "parse/decode error"),
                "Program with free variables should not be accepted",
            )
            return
        comp_res = eval(input_parsed, **CONFORMANCE_EVAL_KWARGS)
        res = comp_res.result
        if not isinstance(res, Exception):
            res = discharge(res)
        if isinstance(res, Exception):
            self.assertEqual(
                output, "evaluation failure", "Machine failed but should not fail."
            )
            return
        self.assertNotIn(
            output,
            ("parse error", "parse/decode error", "evaluation failure"),
            "Program parsed and evaluated but should have thrown error",
        )
        output_parsed = parse(output, filename=output_file_path).term
        res_parsed_unique = unique_variables.UniqueVariableTransformer().visit(res)
        output_parsed_unique = unique_variables.UniqueVariableTransformer().visit(
            output_parsed
        )
        res_dumps = dumps(res_parsed_unique, dialect=UPLCDialect.LegacyAiken)
        output_dumps = dumps(output_parsed_unique, dialect=UPLCDialect.LegacyAiken)
        self.assertEqual(
            output_dumps, res_dumps, f"Program evaluated to wrong output ({dirpath})"
        )
        try:
            cost_file = next(f for f in files if f.endswith("budget.expected"))
        except StopIteration:
            return
        with open(Path(dirpath).joinpath(cost_file)) as f:
            cost_content = f.read()
        if "error" in cost_content:
            return
        numbers = re.findall(r"(cpu|mem)\s*:\s*(\d+)\b", cost_content)
        self.assertEqual(len(numbers), 2, "Could not parse cost pattern")
        cost = {k: int(v) for k, v in numbers}
        expected_spent_budget = Budget(cost["cpu"], cost["mem"])
        if rewriter in (
            pre_evaluation.PreEvaluationOptimizer,
            remove_force_delay.ForceDelayRemover,
            pre_apply_args.ApplyLambdaTransformer,
            inline_variables.InlineVariableOptimizer,
        ):
            self.assertGreaterEqual(
                expected_spent_budget,
                comp_res.cost,
                "Program cost more after preeval/trace removal rewrite",
            )
        elif rewriter is deduplicate.Deduplicate:
            # deduplication can go either way, more likely more expensive due to an additional apply
            pass
        else:
            self.assertEqual(
                expected_spent_budget,
                comp_res.cost,
                "Program evaluated with wrong cost.",
            )
