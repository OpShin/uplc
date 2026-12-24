from copy import copy

from ..util import NodeTransformer, NodeVisitor
from ..ast import *


class FreeVariableError(ValueError):
    pass


class VariableNames(NodeVisitor):
    """Collects the names of all variables occurring in a term"""

    def __init__(self):
        self.names = set()

    def visit_Variable(self, node: Variable):
        self.names.add(node.name)


class UniqueVariableTransformer(NodeTransformer):
    def __init__(self, allow_free_in_case_constr: bool = False):
        """
        :param allow_free_in_case_constr: Do not raise for free variables inside case and constr terms
            (emulates the scope check before protocol version 12). They keep their name
            (bound variables are renamed to names that do not occur in the term) and fail when evaluated.
        """
        self.scopes = []
        self.count = 0
        self.allow_free_in_case_constr = allow_free_in_case_constr
        self.case_constr_depth = 0
        self.reserved_names = None

    def visit(self, node: AST):
        if self.reserved_names is None:
            # top level call: free variables may keep their names, so fresh names must avoid them
            self.reserved_names = set()
            if self.allow_free_in_case_constr:
                collector = VariableNames()
                collector.visit(node)
                self.reserved_names = collector.names
        return super().visit(node)

    def get_map(self, name: str):
        for orig, remap in reversed(self.scopes):
            if orig == name:
                return remap
        if self.allow_free_in_case_constr and self.case_constr_depth > 0:
            return name
        raise FreeVariableError(f"Variable {name} is never assigned")

    def visit_Case(self, node: Case):
        self.case_constr_depth += 1
        res = self.generic_visit(node)
        self.case_constr_depth -= 1
        return res

    def visit_Constr(self, node: Constr):
        self.case_constr_depth += 1
        res = self.generic_visit(node)
        self.case_constr_depth -= 1
        return res

    def push_map(self, name: str):
        new_name = f"v{self.count}"
        self.count += 1
        while new_name in self.reserved_names:
            new_name = f"v{self.count}"
            self.count += 1
        self.scopes.append((name, new_name))
        return new_name

    def pop_map(self):
        self.scopes.pop(-1)

    def visit_BoundStateLambda(self, node: BoundStateLambda):
        new_map = {}
        for k, v in node.state.items():
            nk = self.push_map(k)
            new_map[nk] = self.visit(v)
        n = self.push_map(node.var_name)
        nc = copy(node)
        nc.state = frozendict.frozendict(new_map)
        nc.var_name = n
        nc.term = self.visit(node.term)
        self.pop_map()
        for _ in node.state.keys():
            self.pop_map()
        return nc

    def visit_Lambda(self, node: Lambda):
        return self.visit_BoundStateLambda(node)

    def visit_BoundStateDelay(self, node: BoundStateDelay):
        new_map = {}
        for k, v in node.state.items():
            nk = self.push_map(k)
            new_map[nk] = self.visit(v)
        nc = copy(node)
        nc.state = frozendict.frozendict(new_map)
        nc.term = self.visit(node.term)
        for _ in node.state.keys():
            self.pop_map()
        return nc

    def visit_ForcedBuiltIn(self, node: ForcedBuiltIn):
        nc = copy(node)
        nc.bound_arguments = [self.visit(a) for a in nc.bound_arguments]
        return nc

    def visit_Variable(self, node: Variable):
        nc = copy(node)
        nc.name = self.get_map(node.name)
        return nc
