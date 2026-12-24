import cbor2

from .compiler_config import DEFAULT_CONFIG
from .cost_model import (
    default_budget,
    Budget,
    CekMachineCostModel,
    default_cek_machine_cost_model_plutus_v2,
    BuiltinCostModel,
    default_builtin_cost_model_plutus_v2,
    default_cek_machine_cost_model_plutus_v3,
    default_builtin_cost_model_plutus_v3,
    default_cek_machine_cost_model,
    default_builtin_cost_model,
)
from .protocol_version import (
    PlutusVersion,
    ProtocolVersion,
    CURRENT_MAINNET_PROTOCOL_VERSION,
)
from typing import Optional
from .optimizer.deduplicate import Deduplicate
from .optimizer.inline_variables import InlineVariableOptimizer
from .optimizer.pre_apply_args import ApplyLambdaTransformer
from .optimizer.pre_evaluation import PreEvaluationOptimizer
from .optimizer.remove_force_delay import ForceDelayRemover
from .optimizer.case_builtins import CaseBuiltinsOptimizer
from .parser import ParseError, parse_program
from .machine import Machine
from .ast import AST, UPLCDialect, Program, plutus_cbor_dumps, PlutusByteString, Apply
from .flat_encoder import FlatEncodingVisitor
from .flat_decoder import UplcDeserializer
from .transformer.debrujin_variables import DeBrujinVariableTransformer
from .transformer.undebrujin_variables import UnDeBrujinVariableTransformer
from .transformer.unique_variables import UniqueVariableTransformer
from .transformer.plutus_version_enforcer import PlutusVersionEnforcer, UnsupportedTerm
from .util import NoOp


def flatten(x: Program) -> bytes:
    """Returns the properly CBOR wrapped program"""
    x_debrujin = DeBrujinVariableTransformer().visit(x)
    flattener = FlatEncodingVisitor()
    flattener.visit(x_debrujin)
    x_flattened = flattener.bit_writer.finalize()
    return cbor2.dumps(x_flattened)


def unflatten(x_cbor: bytes) -> Program:
    """Returns the program from a singly-CBOR wrapped flat encoding"""
    x = cbor2.loads(x_cbor)
    x_bin = "".join(f"{i:08b}" for i in x)
    reader = UplcDeserializer(x_bin)
    x_debrujin = reader.read_program()
    x_uplc = UnDeBrujinVariableTransformer().visit(x_debrujin)
    return x_uplc


def parse(s: str, filename=None):
    """
    Parses the given UPLC program and returns the AST
    """
    try:
        program = parse_program(s)
    except ParseError as e:
        lineno = s.count("\n", 0, e.pos) + 1
        line_start = s.rfind("\n", 0, e.pos) + 1
        line_end = s.find("\n", e.pos)
        source = s[line_start : len(s) if line_end == -1 else line_end]
        raise SyntaxError(
            f"Parsing failed: {e.message}",
            (filename, lineno, e.pos - line_start + 1, source),
        ) from None
    return program


def apply(code: Program, *args: AST) -> Program:
    """
    Applies the given arguments to the given code and returns the program
    """
    version = code.version
    code = code.term
    for d in args:
        code = Apply(code, d)
    code = Program(version, code)
    return code


def eval(
    u: AST,
    *args: AST,
    budget: Budget = default_budget(),
    cek_machine_cost_model: Optional[CekMachineCostModel] = None,
    builtin_cost_model: Optional[BuiltinCostModel] = None,
    protocol_version: int = CURRENT_MAINNET_PROTOCOL_VERSION,
    plutus_version: PlutusVersion = PlutusVersion.PlutusV3,
):
    """
    Evaluates the given UPLC program and returns the result

    The semantics (available builtins and Plutus Core versions, case on builtin values,
    builtin semantics variants and cost models) follow the given protocol version and
    ledger language (Plutus version). The default cost models are chosen accordingly
    (see cost_model.default_builtin_cost_model) unless explicitly given.
    """
    if cek_machine_cost_model is None:
        cek_machine_cost_model = default_cek_machine_cost_model(
            plutus_version, protocol_version
        )
    if builtin_cost_model is None:
        builtin_cost_model = default_builtin_cost_model(
            plutus_version, protocol_version
        )
    m = Machine(
        budget,
        cek_machine_cost_model,
        builtin_cost_model,
        protocol_version=protocol_version,
        plutus_version=plutus_version,
    )
    if not isinstance(u, Program):
        u = Program((1, 1, 0), u)
    u = apply(u, *args)
    return m.eval(u)


def dumps(u: AST, dialect=UPLCDialect.Plutus):
    """
    Print the AST as UPLC code
    """
    return u.dumps(dialect)


def compile(
    x: Program,
    config=DEFAULT_CONFIG,
    protocol_version: int = CURRENT_MAINNET_PROTOCOL_VERSION,
    plutus_version: PlutusVersion = PlutusVersion.PlutusV3,
) -> Program:
    """
    Returns compiled UPLC code in... UPLC
    This is useful for applying low-level optimizations to the program
    :param x: the program to compile
    :param protocol_version: the protocol version the program will be evaluated in (relevant for constant folding)
    :param plutus_version: the ledger language the program will be evaluated in (relevant for constant folding)
    """
    # pre-processing: ensure that the input has unique variable names for later steps
    for step in [
        UniqueVariableTransformer() if config.unique_variable_names else NoOp(),
    ]:
        x = step.visit(x)
    prev_dump = None
    new_dump = x.dumps(UPLCDialect.Plutus)
    while prev_dump != new_dump:
        for step in [
            (
                PreEvaluationOptimizer(
                    skip_traces=config.constant_folding_keep_traces is None
                    or config.constant_folding_keep_traces,
                    protocol_version=protocol_version,
                    plutus_version=plutus_version,
                )
                if config.constant_folding
                else NoOp()
            ),
            ForceDelayRemover() if config.remove_force_delay else NoOp(),
            (
                CaseBuiltinsOptimizer(
                    protocol_version=protocol_version,
                    assume_typed=bool(config.case_builtins_assume_typed),
                )
                if config.case_builtins
                else NoOp()
            ),
            (
                ApplyLambdaTransformer(max_increase=config.fold_apply_lambda_increase)
                if config.unique_variable_names
                and config.fold_apply_lambda_increase is not None
                else NoOp()
            ),
            (
                Deduplicate()
                if config.unique_variable_names and config.deduplicate is not None
                else NoOp()
            ),
            (
                InlineVariableOptimizer()
                if config.unique_variable_names and config.inline_variables
                else NoOp()
            ),
        ]:
            x = step.visit(x)
        prev_dump = new_dump
        new_dump = x.dumps(UPLCDialect.Plutus)
    # post-processing: ensure that the output has unique variable names (and minimal)
    for step in [
        UniqueVariableTransformer() if config.unique_variable_names else NoOp(),
    ]:
        x = step.visit(x)
    return x
