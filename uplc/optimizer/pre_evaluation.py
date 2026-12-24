from ..util import NodeTransformer, NodeVisitor
from ..ast import *
from ..flat_encoder import flat_encodable
from ..protocol_version import (
    PlutusVersion,
    CURRENT_MAINNET_PROTOCOL_VERSION,
)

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

    def visit_Program(self, node: Program) -> Program:
        self.version = node.version
        return Program(version=node.version, term=self.visit(node.term))

    def generic_visit(self, node: AST) -> AST:
        if self.skip_traces and TraceFinder().contains_trace(node):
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
