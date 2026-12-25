"""
The optimizers compute their results faster than the straightforward implementations
(sizes of flat encodings without encoding, pre-evaluation without evaluating terms whose result is known).
These tests check that the results are exactly the same as those of the straightforward implementations.
"""

import datetime
import sys
import unittest

import hypothesis
from hypothesis import strategies as hst

from uplc.ast import *
from uplc.flat_size import FlatSizer, bound_flat_length
from uplc.optimizer import pre_apply_args, pre_evaluation
from uplc.protocol_version import ProtocolVersion
from uplc.tools import flatten
from uplc.transformer.unique_variables import UniqueVariableTransformer
from uplc.util import NodeTransformer, bind_variables

from .test_roundtrips import uplc_expr, uplc_name, uplc_program, uplc_program_valid


class ReferenceApplyLambdaTransformer(NodeTransformer):
    """ApplyLambdaTransformer comparing the sizes of the flat encodings"""

    def __init__(self, max_increase=1):
        self.max_increase = max_increase

    def visit_Apply(self, node: Apply) -> AST:
        if isinstance(node.f, Lambda) and isinstance(
            node.x, pre_apply_args._CONSTANT_FINAL_RESULTS
        ):
            new_body = pre_apply_args.Substitute(node.f.var_name, node.x).visit(
                node.f.term
            )
            new_body_size = flatten(bind_variables(new_body))
            node_size = flatten(bind_variables(node))
            if len(new_body_size) <= len(node_size) * self.max_increase:
                return self.visit(new_body)
        return super().generic_visit(node)


class ReferencePreEvaluationOptimizer(NodeTransformer):
    """PreEvaluationOptimizer evaluating every subterm"""

    def __init__(self, skip_traces, protocol_version):
        from uplc.tools import eval

        self.eval = eval
        self.skip_traces = skip_traces
        self.protocol_version = protocol_version
        self.version = (1, 1, 0)

    def visit_Program(self, node: Program) -> Program:
        self.version = node.version
        return Program(version=node.version, term=self.visit(node.term))

    def generic_visit(self, node: AST) -> AST:
        if self.skip_traces and pre_evaluation.TraceFinder().contains_trace(node):
            return super().generic_visit(node)
        try:
            nc = self.eval(
                Program(self.version, node), protocol_version=self.protocol_version
            ).result
        except Exception:
            nc = node
        else:
            if (
                isinstance(nc, Exception)
                or not isinstance(nc, pre_evaluation._CONSTANT_FINAL_RESULTS)
                or not pre_evaluation.flat_encodable(nc)
            ):
                nc = node
        return super().generic_visit(nc)


def expected_length(term: AST) -> int:
    return len(flatten(bind_variables(term)))


def deep_term(depth: int, distances, n_free: int) -> AST:
    """
    Nested lambdas v0 (outermost) ... v{depth-1}, each body refers to the binders at the given
    distances (de Bruijn index = distance + 1) and to free variables, interleaved with
    bytestrings and strings (whose encoding depends on the byte alignment)
    """
    term = Apply(Variable("v0"), BuiltinByteString(b"x" * 3))
    for i in reversed(range(depth)):
        for k in distances:
            if i - k >= 0:
                term = Apply(term, Variable(f"v{i - k}"))
        if n_free:
            term = Apply(term, Variable(f"free{i % n_free}"))
        term = Lambda(f"v{i}", Apply(term, BuiltinString("y" * (i % 5))))
    return term


class FlatSizeTest(unittest.TestCase):
    @hypothesis.given(uplc_expr)
    @hypothesis.settings(max_examples=1000, deadline=datetime.timedelta(seconds=1))
    def test_bound_flat_length(self, term):
        try:
            expected = expected_length(term)
        except Exception as e:
            hypothesis.assume(False)
        self.assertEqual(bound_flat_length(term), expected)
        self.assertEqual(FlatSizer().bound_flat_length(term), expected)

    @hypothesis.given(uplc_expr, hst.one_of(uplc_name, hst.just("x")), uplc_expr)
    @hypothesis.settings(max_examples=1000, deadline=datetime.timedelta(seconds=1))
    def test_bound_flat_length_substitution(self, term, name, value):
        try:
            expected = expected_length(
                pre_apply_args.Substitute(name, value).visit(term)
            )
        except Exception as e:
            hypothesis.assume(False)
        self.assertEqual(bound_flat_length(term, name, value), expected)
        self.assertEqual(FlatSizer().bound_flat_length(term, name, value), expected)

    def test_bound_flat_length_deep(self):
        # de Bruijn indices >= 128 are encoded with more bits, wrapper order matters
        sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))
        for depth, distances, n_free in [
            (140, [0, 126, 127, 128], 0),
            (200, [1, 127, 128, 129], 3),
            (300, [0, 20, 128], 150),
        ]:
            term = deep_term(depth, distances, n_free)
            sizer = FlatSizer()
            nodes = []
            n = term
            while isinstance(n, (Lambda, Apply)):
                nodes.append(n)
                n = n.term if isinstance(n, Lambda) else n.f
            for n in nodes[::5]:
                self.assertEqual(bound_flat_length(n), expected_length(n))
                self.assertEqual(sizer.bound_flat_length(n), expected_length(n))
                for name, value in [
                    ("v3", Variable("free1")),
                    ("v150", Lambda("z", Variable("v0"))),
                ]:
                    sub = pre_apply_args.Substitute(name, value).visit(n)
                    self.assertEqual(
                        sizer.bound_flat_length(n, name, value),
                        expected_length(sub),
                    )


@hst.composite
def builtin_application(draw):
    """A builtin forced and applied to constants (possibly the wrong number of times)"""
    builtin = draw(hst.sampled_from(BuiltInFun))
    arity = BuiltInFunEvalMap[builtin].__code__.co_argcount
    term = BuiltIn(builtin)
    for _ in range(draw(hst.integers(0, 3))):
        term = Force(term)
    args = draw(
        hst.lists(
            hst.one_of(
                hst.builds(BuiltinInteger, hst.integers(-3, 3)),
                hst.builds(BuiltinByteString, hst.binary(max_size=3)),
                hst.builds(BuiltinString, hst.text(max_size=3)),
                hst.builds(BuiltinBool, hst.booleans()),
                hst.just(BuiltinUnit()),
            ),
            min_size=max(arity - 1, 0),
            max_size=arity + 1,
        )
    )
    for a in args:
        term = Apply(term, a)
    return Program((1, 1, 0), term)


class OptimizerEquivalenceTest(unittest.TestCase):
    @hypothesis.given(uplc_program_valid, hst.sampled_from([1, 1.0001, 1.5, 10]))
    @hypothesis.settings(max_examples=1000, deadline=datetime.timedelta(seconds=2))
    def test_apply_lambda_equivalent(self, p, max_increase):
        try:
            p = UniqueVariableTransformer().visit(p)
            expected = ReferenceApplyLambdaTransformer(max_increase).visit(p).dumps()
        except Exception:
            hypothesis.assume(False)
        res = pre_apply_args.ApplyLambdaTransformer(max_increase).visit(p).dumps()
        self.assertEqual(res, expected)

    @hypothesis.given(
        hst.one_of(uplc_program, builtin_application()),
        hst.booleans(),
        hst.sampled_from([ProtocolVersion.VAN_ROSSEM, ProtocolVersion.DIJKSTRA]),
    )
    @hypothesis.settings(max_examples=1000, deadline=datetime.timedelta(seconds=2))
    @hypothesis.example(
        Program(
            (1, 1, 0),
            Apply(
                Apply(BuiltIn(BuiltInFun.AddInteger), BuiltinInteger(1)),
                BuiltinInteger(2),
            ),
        ),
        True,
        ProtocolVersion.VAN_ROSSEM,
    )
    @hypothesis.example(
        Program(
            (1, 1, 0),
            Apply(
                Apply(
                    Apply(
                        Force(BuiltIn(BuiltInFun.IfThenElse)),
                        BuiltinBool(True),
                    ),
                    Lambda("x", BuiltinInteger(1)),
                ),
                Error(),
            ),
        ),
        True,
        ProtocolVersion.VAN_ROSSEM,
    )
    @hypothesis.example(
        # before Dijkstra, the free variable in the unused branch is only detected when evaluated
        Program(
            (1, 1, 0),
            Case(Constr(0, []), [BuiltinInteger(5), Variable("x")]),
        ),
        True,
        ProtocolVersion.VAN_ROSSEM,
    )
    @hypothesis.example(
        # before Dijkstra, the free variable in the unused branch is only detected when evaluated
        Program(
            (1, 1, 0),
            Case(Constr(0, []), [BuiltinInteger(5), Variable("x")]),
        ),
        True,
        ProtocolVersion.DIJKSTRA,
    )
    def test_pre_evaluation_equivalent(self, p, skip_traces, protocol_version):
        try:
            expected = (
                ReferencePreEvaluationOptimizer(skip_traces, protocol_version)
                .visit(p)
                .dumps()
            )
        except Exception:
            hypothesis.assume(False)
        res = (
            pre_evaluation.PreEvaluationOptimizer(
                skip_traces=skip_traces, protocol_version=protocol_version
            )
            .visit(p)
            .dumps()
        )
        self.assertEqual(res, expected)
