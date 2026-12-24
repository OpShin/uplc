from ..util import NodeTransformer, NodeVisitor, UnboundVariableVisitor
from ..ast import *
from ..protocol_version import (
    CURRENT_MAINNET_PROTOCOL_VERSION,
    PLC_VERSION_1_1_0,
    Caser,
    caser,
)

"""
Replaces branching via builtins with case on builtin values (available from protocol version 11
in Plutus Core 1.1.0), which takes a single machine step:

force [ifThenElse c (delay t) (delay e)]   ->  case c e t
[ifThenElse c t e]   (t, e values)          ->  case c e t
force [chooseList l (delay n) (delay c)]   ->  case l (lam h (lam t c)) n
[chooseList l n c]   (n, c values)          ->  case l (lam h (lam t c)) n

case evaluates only the selected branch. This is equivalent because values evaluate to
themselves without cost-independent side effects (they can not fail).
"""


def _is_value(t: AST) -> bool:
    return isinstance(t, (Constant, Variable, Lambda, Delay, BuiltIn))


def _match_builtin_app(t: AST, builtin: BuiltInFun, n_forces: int, n_args: int):
    """Returns the arguments if t is a saturated application of the forced builtin"""
    args = []
    for _ in range(n_args):
        if not isinstance(t, Apply):
            return None
        args.append(t.x)
        t = t.f
    for _ in range(n_forces):
        if not isinstance(t, Force):
            return None
        t = t.term
    if not (isinstance(t, BuiltIn) and t.builtin == builtin):
        return None
    return list(reversed(args))


# builtins that always return a bool / a list (if they succeed)
_BOOL_BUILTINS = {
    BuiltInFun.EqualsInteger,
    BuiltInFun.LessThanInteger,
    BuiltInFun.LessThanEqualsInteger,
    BuiltInFun.EqualsByteString,
    BuiltInFun.LessThanByteString,
    BuiltInFun.LessThanEqualsByteString,
    BuiltInFun.EqualsString,
    BuiltInFun.NullList,
    BuiltInFun.EqualsData,
    BuiltInFun.VerifyEd25519Signature,
    BuiltInFun.VerifyEcdsaSecp256k1Signature,
    BuiltInFun.VerifySchnorrSecp256k1Signature,
    BuiltInFun.Bls12_381_G1_Equal,
    BuiltInFun.Bls12_381_G2_Equal,
    BuiltInFun.Bls12_381_FinalVerify,
    BuiltInFun.ReadBit,
    BuiltInFun.ValueContains,
}
_LIST_BUILTINS = {
    BuiltInFun.TailList,
    BuiltInFun.MkCons,
    BuiltInFun.DropList,
    BuiltInFun.UnListData,
    BuiltInFun.UnMapData,
    BuiltInFun.MkNilData,
    BuiltInFun.MkNilPairData,
    BuiltInFun.MultiIndexArray,
    BuiltInFun.Policies,
}


def _saturated_builtin(t: AST):
    """The builtin if t is a saturated application of it (with all forces), else None"""
    n_args = 0
    while isinstance(t, Apply):
        n_args += 1
        t = t.f
    n_forces = 0
    while isinstance(t, Force):
        n_forces += 1
        t = t.term
    if not isinstance(t, BuiltIn):
        return None
    if n_forces != BuiltInFunForceMap[t.builtin] or n_args != _arity(t.builtin):
        return None
    return t.builtin


def _arity(b: BuiltInFun) -> int:
    return BuiltInFunEvalMap[b].__code__.co_argcount


def _is_bool(t: AST) -> bool:
    """Whether t certainly evaluates to a bool (or fails)"""
    return isinstance(t, BuiltinBool) or _saturated_builtin(t) in _BOOL_BUILTINS


def _is_list(t: AST) -> bool:
    """Whether t certainly evaluates to a list (or fails)"""
    if isinstance(t, BuiltinList):
        return True
    b = _saturated_builtin(t)
    if b in _LIST_BUILTINS:
        return True
    # the fields of a constr: sndPair (unConstrData d)
    return (
        b == BuiltInFun.SndPair and _saturated_builtin(t.x) == BuiltInFun.UnConstrData
    )


def _fresh_name(base: str, avoid: set) -> str:
    name = base
    i = 0
    while name in avoid:
        i += 1
        name = f"{base}{i}"
    return name


class _AllNames(NodeVisitor):
    def __init__(self):
        self.names = set()

    def visit_Variable(self, node: Variable):
        self.names.add(node.name)

    def visit_Lambda(self, node: Lambda):
        self.names.add(node.var_name)
        self.visit(node.term)


def _all_names(t: AST) -> set:
    v = _AllNames()
    v.visit(t)
    return v.names


class _HeadTailSubstitution(NodeTransformer):
    """Replaces headList x / tailList x by the given variables (where x is not shadowed)"""

    def __init__(self, list_var: str, head: str, tail: str):
        self.list_var = list_var
        self.replacement = {BuiltInFun.HeadList: head, BuiltInFun.TailList: tail}

    def visit_Lambda(self, node: Lambda) -> AST:
        if node.var_name == self.list_var:
            # shadowed, a different list
            return node
        return Lambda(node.var_name, self.visit(node.term))

    def visit_Apply(self, node: Apply) -> AST:
        b = _saturated_builtin(node)
        if (
            b in self.replacement
            and isinstance(node.x, Variable)
            and node.x.name == self.list_var
        ):
            return Variable(self.replacement[b])
        return self.generic_visit(node)


class CaseBuiltinsOptimizer(NodeTransformer):
    """
    With assume_typed, the program is assumed to be well-typed: the scrutinees of ifThenElse
    are bools and those of chooseList are lists (e.g. because it was generated by a typed compiler).
    Then all occurrences are replaced and, when casing on a list variable x, headList x and
    tailList x in the non-empty branch are replaced by the head and tail bound by case.
    """

    def __init__(
        self,
        protocol_version: int = CURRENT_MAINNET_PROTOCOL_VERSION,
        assume_typed: bool = False,
    ):
        self.protocol_version = protocol_version
        self.assume_typed = assume_typed
        self.enabled = False

    def visit_Program(self, node: Program) -> Program:
        # the case term requires Plutus Core 1.1.0, case on builtin values protocol version 11
        self.enabled = (
            tuple(node.version) >= PLC_VERSION_1_1_0
            and caser(self.protocol_version, tuple(node.version)) != Caser.Unavailable
        )
        if not self.enabled:
            return node
        return Program(version=node.version, term=self.visit(node.term))

    def _branches(self, args, delayed: bool):
        """The (first, second) branch terms if the arguments match the expected shape"""
        first, second = args[1], args[2]
        if delayed:
            if not (isinstance(first, Delay) and isinstance(second, Delay)):
                return None
            return first.term, second.term
        if not (_is_value(first) and _is_value(second)):
            return None
        return first, second

    def _case_list(self, scrutinee: AST, nil_branch: AST, cons_branch: AST) -> Case:
        names = _all_names(cons_branch)
        head = _fresh_name("_case_head", names)
        tail = _fresh_name("_case_tail", names)
        if self.assume_typed and isinstance(scrutinee, Variable):
            cons_branch = _HeadTailSubstitution(scrutinee.name, head, tail).visit(
                cons_branch
            )
        return Case(
            self.visit(scrutinee),
            [
                Lambda(head, Lambda(tail, self.visit(cons_branch))),
                self.visit(nil_branch),
            ],
        )

    def _rewrite(self, app: AST, delayed: bool):
        # case dispatches on the type of the scrutinee, while the builtins fail for other
        # types: only rewrite if the scrutinee certainly has the expected type (or assume_typed)
        args = _match_builtin_app(app, BuiltInFun.IfThenElse, 1, 3)
        if args is not None and (self.assume_typed or _is_bool(args[0])):
            branches = self._branches(args, delayed)
            if branches is not None:
                t, e = branches
                null_list_args = _match_builtin_app(args[0], BuiltInFun.NullList, 1, 1)
                if (
                    self.assume_typed
                    and null_list_args is not None
                    and isinstance(null_list_args[0], Variable)
                ):
                    # if nullList x then t else e: case on the list to bind head and tail
                    return self._case_list(null_list_args[0], t, e)
                return Case(self.visit(args[0]), [self.visit(e), self.visit(t)])
        args = _match_builtin_app(app, BuiltInFun.ChooseList, 2, 3)
        if args is not None and (self.assume_typed or _is_list(args[0])):
            branches = self._branches(args, delayed)
            if branches is not None:
                nil_branch, cons_branch = branches
                return self._case_list(args[0], nil_branch, cons_branch)
        return None

    def visit_Force(self, node: Force) -> AST:
        res = self._rewrite(node.term, delayed=True)
        if res is not None:
            return res
        return self.generic_visit(node)

    def visit_Apply(self, node: Apply) -> AST:
        res = self._rewrite(node, delayed=False)
        if res is not None:
            return res
        return self.generic_visit(node)
