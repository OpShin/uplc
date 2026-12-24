"""
DeBrujin Machine to evaluate UPLC AST
"""

import copy
from dataclasses import replace

from .ast import *
from .transformer.unique_variables import UniqueVariableTransformer, FreeVariableError
from .cost_model import CekMachineCostModel, BuiltinCostModel, CekOp, Budget
from .protocol_version import (
    PlutusVersion,
    ProtocolVersion,
    CURRENT_MAINNET_PROTOCOL_VERSION,
    Caser,
    semantics_variant,
    caser,
    builtins_available,
    plc_versions_available,
    ledger_language_available,
    full_scope_check,
    INTEGER_BOUNDED_VARIANTS,
    INTEGER_BOUNDED_ARGUMENTS,
    BYTESTRING_BOUNDED_ARGUMENTS,
    BYTESTRING_BOUNDED_VARIANTS,
    MIN_BOUND_INTEGER,
    MAX_BOUND_INTEGER,
    MAX_BOUND_BYTESTRING,
    CONS_BYTESTRING_MOD_256_VARIANTS,
    STRING_BYTE_LENGTH_COSTING_VARIANTS,
    STRING_COSTED_BUILTINS,
)
from .util import NodeVisitor

_LOGGER = logging.getLogger(__name__)


@dataclasses.dataclass
class ComputationResult:
    result: Union[AST, Exception]
    logs: List[str]
    cost: Budget


def budget_cost_of_op_on_model(
    model: Union[BuiltinCostModel, CekMachineCostModel],
    op: Union[BuiltInFun, CekOp],
    *args: int,
    values=[],
):
    if op not in model.cpu or op not in model.memory:
        return Budget(0, 0)
    return Budget(
        cpu=model.cpu[op].cost(*args, values=values),
        memory=model.memory[op].cost(*args, values=values),
    )


AST_TO_CEK_OP_MAP = {
    Constant: CekOp.Const,
    Program: CekOp.Startup,
    Variable: CekOp.Var,
    BoundStateLambda: CekOp.Lam,
    ForcedBuiltIn: CekOp.Builtin,
    BoundStateDelay: CekOp.Delay,
    Force: CekOp.Force,
    Apply: CekOp.Apply,
    Constr: CekOp.Constr,
    Case: CekOp.Case,
}


def transfer_arg_stack(args: List[AST], context: Context) -> Context:
    if not args:
        return context
    return transfer_arg_stack(args[:-1], FrameApplyFunArg(args[-1], context))


class UsedBuiltins(NodeVisitor):
    def __init__(self):
        self.builtins = set()

    def visit_ForcedBuiltIn(self, node: ForcedBuiltIn):
        self.builtins.add(node.builtin)
        for a in node.bound_arguments:
            self.visit(a)

    def visit_BuiltIn(self, node: BuiltIn):
        self.visit_ForcedBuiltIn(node)


def case_builtin(value: AST, branches: List[AST], case_mode: Caser):
    if case_mode == Caser.Unavailable:
        raise RuntimeError(
            "'case' on values of built-in types is not supported in this protocol version"
        )
    n_branches = len(branches)
    if isinstance(value, PlutusData):
        if case_mode != Caser.WithData:
            raise RuntimeError("Casing on data is not supported")
        if not isinstance(value, PlutusConstr):
            raise RuntimeError("Casing on data only supports Data.Constr values")
        if 0 <= value.constructor < n_branches:
            return branches[value.constructor], [
                BuiltinList(value.fields, PlutusData())
            ]
        raise RuntimeError(
            f"Case on data constr {value.constructor} out of bounds for {n_branches} branches"
        )
    if isinstance(value, BuiltinUnit):
        if n_branches == 1:
            return branches[0], []
        raise RuntimeError(f"Casing on unit requires 1 branch, got {n_branches}")
    if isinstance(value, BuiltinBool):
        if not value.value and n_branches in (1, 2):
            return branches[0], []
        if value.value and n_branches == 2:
            return branches[1], []
        raise RuntimeError(
            f"Case on bool {value.value} out of bounds for {n_branches} branches"
        )
    if isinstance(value, BuiltinInteger):
        if 0 <= value.value < n_branches:
            return branches[value.value], []
        raise RuntimeError(
            f"Case on integer {value.value} out of bounds for {n_branches} branches"
        )
    if isinstance(value, BuiltinList):
        if n_branches == 1:
            if not value.values:
                raise RuntimeError(
                    "Expected non-empty list, got empty list for casing list"
                )
            return branches[0], [
                value.values[0],
                BuiltinList(value.values[1:], value.sample_value),
            ]
        if n_branches == 2:
            if not value.values:
                return branches[1], []
            return branches[0], [
                value.values[0],
                BuiltinList(value.values[1:], value.sample_value),
            ]
        raise RuntimeError(f"Casing on list requires 1 or 2 branches, got {n_branches}")
    if isinstance(value, BuiltinPair):
        if n_branches == 1:
            return branches[0], [value.l_value, value.r_value]
        raise RuntimeError(f"Casing on pair requires 1 branch, got {n_branches}")
    raise RuntimeError("Scrutinized non-constr in case")


class Machine:
    def __init__(
        self,
        budget: Budget,
        cek_machine_cost_model: CekMachineCostModel,
        builtin_cost_model: BuiltinCostModel,
        slippage: int = 5,
        protocol_version: int = CURRENT_MAINNET_PROTOCOL_VERSION,
        plutus_version: PlutusVersion = PlutusVersion.PlutusV3,
    ):
        """
        :param protocol_version: The major protocol version whose semantics to emulate
        :param plutus_version: The ledger language whose semantics to emulate
        Note that the cost models need to be chosen accordingly by the caller
        (see cost_model.default_builtin_cost_model)
        """
        self.budget = budget
        self.unbudgeted_steps = defaultdict(int)
        self.cek_machine_cost_model = cek_machine_cost_model
        self.builtin_cost_model = builtin_cost_model
        self.slippage = slippage
        self.protocol_version = protocol_version
        self.plutus_version = plutus_version
        self.semantics_variant = semantics_variant(plutus_version, protocol_version)
        self.available_builtins = builtins_available(plutus_version, protocol_version)

    # Cost methods

    def spend_budget(self, budget: Budget):
        # costs are accumulated with saturating 64 bit arithmetic, as in the reference implementation
        self.spent_budget = Budget(
            cpu=min(self.spent_budget.cpu + budget.cpu, SAT_INT_MAX),
            memory=min(self.spent_budget.memory + budget.memory, SAT_INT_MAX),
        )
        if (
            self.spent_budget.cpu > self.budget.cpu
            or self.spent_budget.memory > self.budget.memory
        ):
            raise RuntimeError("Exhausted budget")

    def step_and_maybe_spend(self, term: AST):
        step = [op for ast, op in AST_TO_CEK_OP_MAP.items() if isinstance(term, ast)][0]
        self.unbudgeted_steps[step] += 1
        self.unbudgeted_steps[None] += 1
        if self.unbudgeted_steps[None] >= self.slippage:
            self.spend_unbudgeted_steps()

    def spend_unbudgeted_steps(self):
        for cek_op in CekOp:
            self.spend_budget(
                self.unbudgeted_steps[cek_op]
                * budget_cost_of_op_on_model(self.cek_machine_cost_model, cek_op, 0)
            )
        self.unbudgeted_steps = defaultdict(int)

    # Compute methods

    def check_program(self, program: Program):
        """Checks performed before evaluation, raises a RuntimeError if the program is not admissible"""
        if not ledger_language_available(self.plutus_version, self.protocol_version):
            raise RuntimeError(
                f"{self.plutus_version.value} is not available in protocol version {self.protocol_version}"
            )
        if tuple(program.version) not in plc_versions_available(
            self.plutus_version, self.protocol_version
        ):
            raise RuntimeError(
                f"Plutus Core version {'.'.join(map(str, program.version))} is not available "
                f"for {self.plutus_version.value} in protocol version {self.protocol_version}"
            )
        used = UsedBuiltins()
        used.visit(program.term)
        for b in used.builtins:
            if b.name not in self.available_builtins:
                raise RuntimeError(
                    f"Builtin {b.name} is not available for {self.plutus_version.value} "
                    f"in protocol version {self.protocol_version}"
                )

    def eval(self, program: Program):
        try:
            self.check_program(program)
            program = UniqueVariableTransformer(
                allow_free_in_case_constr=not full_scope_check(self.protocol_version)
            ).visit(program)
        except (FreeVariableError, RuntimeError) as e:
            return ComputationResult(
                e,
                [],
                Budget(0, 0),
            )
        self.case_mode = caser(self.protocol_version, tuple(program.version))
        self.spent_budget = Budget(0, 0)
        self.logs = []
        stack = [
            Compute(
                NoFrame(),
                frozendict.frozendict(),
                program.term,
            )
        ]
        self.spend_budget(
            budget_cost_of_op_on_model(self.cek_machine_cost_model, CekOp.Startup, 0)
        )

        try:
            while stack:
                step = stack.pop()
                if isinstance(step, Compute):
                    stack.append(self.compute(step.term, step.ctx, step.env))
                elif isinstance(step, Return):
                    stack.append(self.return_compute(step.context, step.value))
                elif isinstance(step, Done):
                    stack.append(step.term)
                    break
            self.spend_unbudgeted_steps()
            res = stack.pop()
        except Exception as e:
            res = e
            if not isinstance(res, RuntimeError):
                _LOGGER.error(f"Error during execution: {e}", exc_info=True)

        return ComputationResult(
            res,
            self.logs,
            self.spent_budget,
        )

    def compute(self, term: AST, context: Context, state: frozendict.frozendict):
        if isinstance(term, Error):
            raise RuntimeError(f"Execution called Error")
        self.step_and_maybe_spend(term)
        if isinstance(term, Constant):
            return Return(context, term)
        elif isinstance(term, BoundStateLambda):
            return Return(
                context,
                BoundStateLambda(term.var_name, term.term, term.state | state),
            )
        elif isinstance(term, BoundStateDelay):
            return Return(context, BoundStateDelay(term.term, term.state | state))
        elif isinstance(term, Force):
            return Compute(
                FrameForce(
                    context,
                ),
                state,
                term.term,
            )
        elif isinstance(term, ForcedBuiltIn):
            return Return(context, term)
        elif isinstance(term, Apply):
            return Compute(
                FrameApplyArg(
                    state,
                    term.x,
                    context,
                ),
                state,
                term.f,
            )
        elif isinstance(term, Variable):
            if term.name not in state:
                # only possible for free variables that are not detected before evaluation
                raise RuntimeError(f"Access to free variable {term.name}")
            return Return(context, state[term.name])
        elif isinstance(term, Constr):
            if term.fields:
                return Compute(
                    FrameConstr(
                        state,
                        term.tag,
                        term.fields[1:],
                        [],
                        context,
                    ),
                    state,
                    term.fields[0],
                )
            else:
                return Return(
                    context,
                    term,
                )
        elif isinstance(term, Case):
            return Compute(
                FrameCases(
                    state,
                    term.branches,
                    context,
                ),
                state,
                term.scrutinee,
            )
        raise NotImplementedError(f"Invalid term to compute: {term}")

    def return_compute(self, context, value):
        if isinstance(context, FrameApplyFun):
            return self.apply_evaluate(context.ctx, context.fun, value)
        elif isinstance(context, FrameApplyFunArg):
            return self.apply_evaluate(context.ctx, value, context.arg)
        elif isinstance(context, FrameApplyArg):
            return Compute(
                FrameApplyFun(
                    value,
                    context.ctx,
                ),
                context.env,
                context.term,
            )
        elif isinstance(context, FrameForce):
            return self.force_evaluate(context.ctx, value)
        elif isinstance(context, NoFrame):
            term = value
            return Done(term)
        elif isinstance(context, FrameConstr):
            resolved_fields = context.resolved_fields + [value]
            if context.fields:
                return Compute(
                    replace(
                        context,
                        fields=context.fields[1:],
                        resolved_fields=resolved_fields,
                    ),
                    context.env,
                    context.fields[0],
                )
            else:
                return Return(
                    context.ctx,
                    Constr(context.tag, resolved_fields),
                )
        elif isinstance(context, FrameCases):
            if isinstance(value, Constr):
                try:
                    branch = context.branches[value.tag]
                except IndexError as e:
                    raise RuntimeError("No branch provided for constr tag") from None
                fields = value.fields
            else:
                branch, fields = case_builtin(value, context.branches, self.case_mode)
            return Compute(
                transfer_arg_stack(fields, context.ctx),
                context.env,
                branch,
            )
        raise NotImplementedError(f"Invalid context to return compute: {context}")

    def check_builtin_arguments(self, builtin: BuiltInFun, arguments: List[AST]):
        """Argument bounds that depend on the semantics variant (CInteger, CByteString)"""
        if self.semantics_variant in INTEGER_BOUNDED_VARIANTS:
            for i in INTEGER_BOUNDED_ARGUMENTS.get(builtin.name, ()):
                arg = arguments[i]
                if isinstance(arg, BuiltinInteger) and not (
                    MIN_BOUND_INTEGER <= arg.value <= MAX_BOUND_INTEGER
                ):
                    raise RuntimeError(f"Integer out of bounds in {builtin.name}")
        if self.semantics_variant not in BYTESTRING_BOUNDED_VARIANTS:
            return
        for i in BYTESTRING_BOUNDED_ARGUMENTS.get(builtin.name, ()):
            arg = arguments[i]
            if (
                isinstance(arg, BuiltinByteString)
                and len(arg.value) > MAX_BOUND_BYTESTRING
            ):
                raise RuntimeError(f"ByteString overflow in {builtin.name}")

    def builtin_argument_sizes(self, builtin: BuiltInFun, arguments: List[AST]):
        """The sizes of the arguments as seen by the costing function"""
        if builtin in BuiltInFunArgSizeMap:
            return BuiltInFunArgSizeMap[builtin](arguments)
        if (
            builtin.name in STRING_COSTED_BUILTINS
            and self.semantics_variant in STRING_BYTE_LENGTH_COSTING_VARIANTS
        ):
            return [
                (
                    len(arg.value.encode("utf8")) // 4
                    if isinstance(arg, BuiltinString)
                    else arg.ex_mem()
                )
                for arg in arguments
            ]
        return [arg.ex_mem() for arg in arguments]

    def apply_evaluate(self, context, function, argument):
        if isinstance(function, BoundStateLambda):
            return Compute(
                context,
                function.state | {function.var_name: argument},
                function.term,
            )
        if isinstance(function, ForcedBuiltIn):
            eval_fun = BuiltInFunEvalMap[function.builtin]
            needs_forces = BuiltInFunForceMap[function.builtin]
            if function.applied_forces == needs_forces:
                if eval_fun.__code__.co_argcount == len(function.bound_arguments) + 1:
                    arguments = [*function.bound_arguments, argument]
                    self.check_builtin_arguments(function.builtin, arguments)
                    try:
                        sizes = self.builtin_argument_sizes(function.builtin, arguments)
                    except Exception as e:
                        # size measures fail for arguments of the wrong type
                        raise RuntimeError(
                            f"Invalid arguments for builtin {function.builtin}: {arguments}"
                        ) from e
                    cost = budget_cost_of_op_on_model(
                        self.builtin_cost_model,
                        function.builtin,
                        *sizes,
                        values=arguments,
                    )
                    self.spend_budget(cost)
                    if (
                        function.builtin == BuiltInFun.ConsByteString
                        and self.semantics_variant in CONS_BYTESTRING_MOD_256_VARIANTS
                        and isinstance(arguments[0], BuiltinInteger)
                    ):
                        arguments[0] = BuiltinInteger(arguments[0].value % 256)
                    if function.builtin == BuiltInFun.Trace:
                        # Hack to add this side effect to the machine
                        self.logs.append(arguments[0].value)
                    try:
                        res = eval_fun(*arguments)
                    except Exception as e:
                        raise RuntimeError(
                            f"Error when evaluating builtin {function.builtin} on arguments {arguments}"
                        ) from e
                else:
                    res = ForcedBuiltIn(
                        function.builtin,
                        function.applied_forces,
                        function.bound_arguments + [argument],
                    )
                return Return(context, res)
        raise RuntimeError(f"Tried to apply arguments to improper object: {function}")

    def force_evaluate(self, context, value):
        if isinstance(value, BoundStateDelay):
            return Compute(context, value.state, value.term)
        if isinstance(value, ForcedBuiltIn):
            needs_forces = BuiltInFunForceMap[value.builtin]
            if value.applied_forces < needs_forces:
                res = ForcedBuiltIn(
                    value.builtin, value.applied_forces + 1, value.bound_arguments
                )
                # Theoretically we could check if the builtin requires 0 arguments, but this is not the case for any function
                return Return(context, res)
        raise RuntimeError(f"Forcing an unforceable object: {context}")
