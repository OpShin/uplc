from ..util import NodeTransformer, NodeVisitor
from ..ast import *
from ..flat_encoder import flat_encodable
from ..protocol_version import (
    PlutusVersion,
    CURRENT_MAINNET_PROTOCOL_VERSION,
    full_scope_check,
)
from ast import iter_fields
import typing

"""
Optimizes code by pre-evaluating each subterm
If it throws an error, assume it is not safe to pre-evaluate and don't replace, otherwise replace by result.
"""


class TraceFinder(NodeVisitor):
    found = False

    def visit_BuiltIn(self, node: BuiltIn):
        return self.visit_ForcedBuiltIn(node)

    def visit_ForcedBuiltIn(self, node: ForcedBuiltIn):
        if node.builtin == BuiltInFun.Trace:
            self.found = True
            return
        return

    def contains_trace(self, node: AST) -> bool:
        self.visit(node)
        return self.found


_CONSTANT_FINAL_RESULTS = (
    Constant,
    Variable,
    Error,
)


class _SubtermInfo:
    """
    Facts about every subterm of a term, computed in one bottom-up pass:
    - whether it contains a trace (as found by TraceFinder)
    - whether evaluating it on its own fails the scope check of the machine,
      i.e. it contains a variable bound outside of it that is not inside a case or constr term
      (with allow_free_in_case_constr) or any such variable (otherwise).
      None if unknown, i.e. the subterm contains nodes whose variables the scope check treats
      differently from the generic visitors (bound states, builtins with bound arguments).
    """

    def __init__(self, root: AST, allow_free_in_case_constr: bool):
        self.allow_free_in_case_constr = allow_free_in_case_constr
        # id(node) -> (contains_trace, fails_scope_check)
        self.info = {}
        # binder depths per variable name (innermost last)
        self.binders = {}
        self.depth = 0
        self.compute(root)

    def compute(self, node: AST) -> typing.Tuple[bool, float, bool]:
        """
        Returns whether the node contains a trace, the smallest binder depth of the variables
        in it that are relevant for the scope check (0 for unbound variables, inf if there are none)
        and whether that depth is exact
        """
        depth = self.depth
        exact = True
        if isinstance(node, Variable):
            binders = self.binders.get(node.name)
            trace, min_binder = False, binders[-1] if binders else 0
        elif isinstance(node, ForcedBuiltIn):
            # the generic visitors do not visit the bound arguments
            trace, min_binder = node.builtin == BuiltInFun.Trace, float("inf")
            exact = not node.bound_arguments
        else:
            is_lambda = type(node) is Lambda
            if isinstance(node, (BoundStateLambda, BoundStateDelay)):
                exact = type(node) in (Lambda, Delay) and not node.state
            if is_lambda:
                self.depth += 1
                self.binders.setdefault(node.var_name, []).append(self.depth)
            trace, min_binder = False, float("inf")
            for _, child in iter_fields(node):
                child_trace, child_min_binder, child_exact = self.compute(child)
                trace = trace or child_trace
                min_binder = min(min_binder, child_min_binder)
                exact = exact and child_exact
            if is_lambda:
                self.binders[node.var_name].pop()
                self.depth -= 1
            if self.allow_free_in_case_constr and isinstance(node, (Case, Constr)):
                min_binder = float("inf")
        self.info[id(node)] = (trace, (min_binder <= depth) if exact else None)
        return trace, min_binder, exact


def _unsaturated_builtin(node: AST) -> bool:
    """
    Whether the term applies (and forces) a builtin to fewer arguments than it takes.
    Its evaluation results in a builtin value or fails, as the builtin is never called.
    """
    n_args = 0
    while True:
        node_type = type(node)
        if node_type is Apply:
            n_args += 1
            node = node.f
        elif node_type is Force:
            node = node.term
        else:
            break
    if type(node) is not BuiltIn or node.applied_forces or node.bound_arguments:
        return False
    return n_args < BuiltInFunEvalMap[node.builtin].__code__.co_argcount


class PreEvaluationOptimizer(NodeTransformer):
    def __init__(
        self,
        skip_traces: bool = True,
        protocol_version: int = CURRENT_MAINNET_PROTOCOL_VERSION,
        plutus_version: PlutusVersion = PlutusVersion.PlutusV3,
    ):
        """
        Subterms are evaluated with the semantics of the given protocol version and ledger language,
        which must match the ones in which the program is eventually evaluated.
        """
        from ..tools import eval

        self.eval = eval
        self.skip_traces = skip_traces
        self.protocol_version = protocol_version
        self.plutus_version = plutus_version
        # the Plutus Core version of the surrounding program
        self.version = (1, 1, 0)

        self.subterms: typing.Optional[_SubtermInfo] = None

    def visit_Program(self, node: Program) -> Program:
        self.version = node.version
        return Program(version=node.version, term=self.visit(node.term))

    def visit(self, node: AST) -> AST:
        if self.subterms is not None or isinstance(node, Program):
            return super().visit(node)
        # top-level term: analyse all subterms once (the visited nodes are the original subterms)
        self.subterms = _SubtermInfo(
            node,
            allow_free_in_case_constr=not full_scope_check(self.protocol_version),
        )
        try:
            return super().visit(node)
        finally:
            self.subterms = None

    def generic_visit(self, node: AST) -> AST:
        contains_trace, fails_scope_check = self.subterms.info[id(node)]
        if self.skip_traces and contains_trace:
            return super().generic_visit(node)
        if fails_scope_check or (
            fails_scope_check is not None and type(node) in (Lambda, Delay)
        ):
            # evaluation fails or results in a closure, which would not replace the node
            return super().generic_visit(node)
        if isinstance(node, (Constant, Error)) or _unsaturated_builtin(node):
            # a constant evaluates to an equal constant, an error fails,
            # an unsaturated builtin results in a builtin value or fails
            return super().generic_visit(node)
        try:
            nc = self.eval(
                Program(self.version, node),
                protocol_version=self.protocol_version,
                plutus_version=self.plutus_version,
            ).result
        except Exception as e:
            nc = node
        else:
            if (
                isinstance(nc, Exception)
                or not any(isinstance(nc, cfr) for cfr in _CONSTANT_FINAL_RESULTS)
                or not flat_encodable(nc)
            ):
                nc = node
        return super().generic_visit(nc)
