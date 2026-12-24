import unittest

from parameterized import parameterized

from uplc import parse, eval
from uplc.ast import *
from uplc.cost_model import (
    default_builtin_cost_model,
    default_cek_machine_cost_model,
    params_from_list,
    param_names,
    MAX_INT64,
)
from uplc.protocol_version import (
    PlutusVersion as LL,
    ProtocolVersion as PV,
    SemanticsVariant,
    semantics_variant,
    builtins_available,
    plc_versions_available,
)


def run(src: str, pv: int, ll: LL = LL.PlutusV3):
    return eval(parse(src), protocol_version=pv, plutus_version=ll).result


def assert_fails(test: unittest.TestCase, res):
    test.assertIsInstance(res, Exception)


class ProtocolVersionTest(unittest.TestCase):

    def assertEqual(self, first, second, msg=None):
        # == on builtin constants returns a (always truthy) BuiltinBool, compare type and value instead
        if isinstance(first, BuiltinInteger) and isinstance(second, BuiltinInteger):
            # repr of huge integers exceeds the int to str conversion limit
            return super().assertEqual(first.value, second.value, msg)
        if isinstance(first, AST) or isinstance(second, AST):
            return super().assertEqual(repr(first), repr(second), msg)
        return super().assertEqual(first, second, msg)

    @parameterized.expand(
        [
            (LL.PlutusV1, PV.PLOMIN, SemanticsVariant.B),
            (LL.PlutusV2, PV.VAN_ROSSEM, SemanticsVariant.D),
            (LL.PlutusV1, PV.DIJKSTRA, SemanticsVariant.F),
            (LL.PlutusV3, PV.CHANG, SemanticsVariant.C),
            (LL.PlutusV3, PV.VAN_ROSSEM, SemanticsVariant.E),
            (LL.PlutusV3, PV.DIJKSTRA, SemanticsVariant.G),
            (LL.PlutusV4, PV.DIJKSTRA, SemanticsVariant.G),
        ]
    )
    def test_semantics_variant(self, ll, pv, variant):
        self.assertEqual(semantics_variant(ll, pv), variant)

    def test_builtins_available(self):
        self.assertNotIn("SerialiseData", builtins_available(LL.PlutusV1, PV.PLOMIN))
        self.assertIn("SerialiseData", builtins_available(LL.PlutusV1, PV.VAN_ROSSEM))
        self.assertIn("IntegerToByteString", builtins_available(LL.PlutusV2, PV.PLOMIN))
        self.assertNotIn("AndByteString", builtins_available(LL.PlutusV3, PV.CHANG))
        self.assertIn("AndByteString", builtins_available(LL.PlutusV3, PV.PLOMIN))
        self.assertNotIn("ExpModInteger", builtins_available(LL.PlutusV3, PV.PLOMIN))
        self.assertIn("ExpModInteger", builtins_available(LL.PlutusV3, PV.VAN_ROSSEM))
        self.assertNotIn("Policies", builtins_available(LL.PlutusV3, PV.VAN_ROSSEM))
        self.assertIn("Policies", builtins_available(LL.PlutusV3, PV.DIJKSTRA))
        self.assertEqual(
            builtins_available(LL.PlutusV1, PV.DIJKSTRA),
            builtins_available(LL.PlutusV4, PV.DIJKSTRA),
        )

    def test_plc_versions_available(self):
        self.assertEqual(
            plc_versions_available(LL.PlutusV1, PV.PLOMIN), frozenset({(1, 0, 0)})
        )
        self.assertEqual(
            plc_versions_available(LL.PlutusV1, PV.VAN_ROSSEM),
            frozenset({(1, 0, 0), (1, 1, 0)}),
        )
        self.assertEqual(
            plc_versions_available(LL.PlutusV3, PV.CHANG),
            frozenset({(1, 0, 0), (1, 1, 0)}),
        )
        self.assertIn((1, 2, 0), plc_versions_available(LL.PlutusV3, PV.DIJKSTRA))

    def test_unavailable_builtin_fails(self):
        src = "(program 1.0.0 [(builtin serialiseData) (con data (I 1))])"
        assert_fails(self, run(src, PV.PLOMIN, LL.PlutusV1))
        self.assertEqual(
            run(src, PV.VAN_ROSSEM, LL.PlutusV1), BuiltinByteString(bytes([1]))
        )

    def test_unavailable_plc_version_fails(self):
        src = "(program 1.1.0 (constr 0))"
        assert_fails(self, run(src, PV.PLOMIN, LL.PlutusV2))
        self.assertEqual(run(src, PV.VAN_ROSSEM, LL.PlutusV2), Constr(0, []))
        self.assertEqual(run(src, PV.PLOMIN, LL.PlutusV3), Constr(0, []))

    def test_unavailable_ledger_language_fails(self):
        assert_fails(
            self, run("(program 1.0.0 (con integer 0))", PV.VAN_ROSSEM, LL.PlutusV4)
        )
        self.assertEqual(
            run("(program 1.0.0 (con integer 0))", PV.DIJKSTRA, LL.PlutusV4),
            BuiltinInteger(0),
        )

    @parameterized.expand(
        [
            "(case (con bool True) (con integer 0) (con integer 1))",
            "(case (con integer 1) (con integer 0) (con integer 1))",
            "(case (con unit ()) (con integer 1))",
            "(case (con (list integer) [1]) (lam x (lam xs x)))",
            "(case (con (pair integer integer) (1, 0)) (lam x (lam y x)))",
        ]
    )
    def test_case_builtin_by_protocol_version(self, term):
        src = f"(program 1.1.0 {term})"
        assert_fails(self, run(src, PV.PLOMIN))
        self.assertEqual(run(src, PV.VAN_ROSSEM), BuiltinInteger(1))
        self.assertEqual(run(src, PV.DIJKSTRA), BuiltinInteger(1))

    def test_case_constr_unaffected(self):
        src = "(program 1.1.0 (case (constr 1) (con integer 0) (con integer 1)))"
        self.assertEqual(run(src, PV.CHANG), BuiltinInteger(1))

    def test_case_data(self):
        term = "(case (con data (Constr 1 [I 5])) (lam fs (con integer 0)) (lam fs fs))"
        expected = BuiltinList([PlutusInteger(5)])
        # case on data requires PV12 and Plutus Core 1.2.0
        self.assertEqual(run(f"(program 1.2.0 {term})", PV.DIJKSTRA), expected)
        assert_fails(self, run(f"(program 1.1.0 {term})", PV.DIJKSTRA))
        assert_fails(self, run(f"(program 1.2.0 {term})", PV.VAN_ROSSEM))
        assert_fails(
            self,
            run("(program 1.2.0 (case (con data (I 1)) (lam fs fs)))", PV.DIJKSTRA),
        )

    def test_free_variable_in_case_scope_check(self):
        # free variable in a branch that is not taken
        src = "(program 1.1.0 (case (constr 0) (con integer 1) x))"
        self.assertEqual(run(src, PV.VAN_ROSSEM), BuiltinInteger(1))
        assert_fails(self, run(src, PV.DIJKSTRA))
        # free variable in the taken branch fails at runtime before PV12
        src = "(program 1.1.0 (case (constr 1) (con integer 1) x))"
        assert_fails(self, run(src, PV.VAN_ROSSEM))
        # free variables outside of case and constr are always rejected
        assert_fails(
            self, run("(program 1.1.0 [(lam y (con integer 1)) x])", PV.VAN_ROSSEM)
        )

    def test_free_variable_name_no_clash(self):
        # the renamed free variable must not be resolved to a bound variable
        src = "(program 1.1.0 [(lam v0 (case (constr 0) v0)) (con integer 1)])"
        self.assertEqual(run(src, PV.VAN_ROSSEM), BuiltinInteger(1))
        src = "(program 1.1.0 [(lam y (case (constr 0) v0)) (con integer 1)])"
        assert_fails(self, run(src, PV.VAN_ROSSEM))

    @parameterized.expand(
        [
            (LL.PlutusV1, PV.PLOMIN, True),
            (LL.PlutusV2, PV.VAN_ROSSEM, True),
            (LL.PlutusV1, PV.DIJKSTRA, True),
            (LL.PlutusV3, PV.PLOMIN, False),
            (LL.PlutusV3, PV.VAN_ROSSEM, False),
            (LL.PlutusV3, PV.DIJKSTRA, False),
        ]
    )
    def test_cons_bytestring_semantics(self, ll, pv, mod_256):
        src = "(program 1.0.0 [(builtin consByteString) (con integer 257) (con bytestring #)])"
        res = run(src, pv, ll)
        if mod_256:
            self.assertEqual(res, BuiltinByteString(bytes([1])))
        else:
            assert_fails(self, res)

    @parameterized.expand(
        [
            (LL.PlutusV3, PV.PLOMIN, False),
            (LL.PlutusV3, PV.VAN_ROSSEM, True),
            (LL.PlutusV1, PV.VAN_ROSSEM, True),
            (LL.PlutusV3, PV.DIJKSTRA, False),
        ]
    )
    def test_integer_bounds(self, ll, pv, bounded):
        def add(x):
            return Program(
                (1, 0, 0),
                Apply(
                    Apply(BuiltIn(BuiltInFun.AddInteger), BuiltinInteger(x)),
                    BuiltinInteger(0),
                ),
            )

        kw = dict(protocol_version=pv, plutus_version=ll)
        self.assertEqual(
            eval(add(2**262143 - 1), **kw).result, BuiltinInteger(2**262143 - 1)
        )
        self.assertEqual(
            eval(add(-(2**262143)), **kw).result, BuiltinInteger(-(2**262143))
        )
        res = eval(add(2**262143), **kw).result
        if bounded:
            assert_fails(self, res)
        else:
            self.assertEqual(res, BuiltinInteger(2**262143))

    def test_bytestring_bound(self):
        def sha(n):
            return Program(
                (1, 0, 0),
                Apply(BuiltIn(BuiltInFun.Sha2_256), BuiltinByteString(bytes(n))),
            )

        # bounded from PV11 on (variants D-G, as in released plutus 1.71 - 1.73)
        for pv in (PV.CHANG, PV.PLOMIN, PV.VAN_ROSSEM, PV.DIJKSTRA):
            for ll in (LL.PlutusV1, LL.PlutusV3):
                kw = dict(protocol_version=pv, plutus_version=ll)
                self.assertIsInstance(eval(sha(65536), **kw).result, BuiltinByteString)
                res = eval(sha(65537), **kw).result
                if pv >= PV.VAN_ROSSEM:
                    assert_fails(self, res)
                else:
                    self.assertIsInstance(res, BuiltinByteString)

    def test_string_costing(self):
        # strings are costed by number of code points before PV11, by utf8 bytes // 4 afterwards
        def cost(s1, s2, pv):
            src = f'(program 1.0.0 [(builtin appendString) (con string "{s1}") (con string "{s2}")])'
            return eval(parse(src), protocol_version=pv).cost

        for pv, (size_long, size_short) in (
            (PV.PLOMIN, (8, 1)),
            (PV.VAN_ROSSEM, (2, 0)),
        ):
            model = default_builtin_cost_model(LL.PlutusV3, pv)
            fun = BuiltInFun.AppendString
            # both programs take the same machine steps, so only the builtin cost differs
            self.assertEqual(
                cost("aaaaaaaa", "aaaaaaaa", pv).cpu - cost("a", "a", pv).cpu,
                model.cpu[fun].cost(size_long, size_long)
                - model.cpu[fun].cost(size_short, size_short),
            )

    def test_constant_folding_respects_protocol_version(self):
        from uplc.tools import compile
        from uplc.compiler_config import OPT_O3_CONFIG

        program = parse(
            "(program 1.1.0 (case (con bool True) (con integer 0) (con integer 1)))"
        )
        folded = compile(program, OPT_O3_CONFIG, protocol_version=PV.VAN_ROSSEM)
        self.assertEqual(folded.term, BuiltinInteger(1))
        not_folded = compile(program, OPT_O3_CONFIG, protocol_version=PV.PLOMIN)
        assert_fails(self, eval(not_folded, protocol_version=PV.PLOMIN).result)

    def test_params_from_list(self):
        names = param_names(LL.PlutusV1)
        params = params_from_list(LL.PlutusV1, [1, 2, 3])
        self.assertEqual(params[names[0]], 1)
        self.assertEqual(params[names[2]], 3)
        self.assertEqual(params[names[3]], MAX_INT64)
        self.assertEqual(len(params), len(names))

    def test_default_cost_models_load(self):
        for ll in LL:
            for pv in PV:
                if pv < PV.CHANG:
                    continue
                default_builtin_cost_model(ll, pv)
                default_cek_machine_cost_model(ll, pv)
