import copy
import dataclasses
import datetime
import enum
import functools
import json
import math
from pathlib import Path
from typing import Dict, Any, Union, List
from enum import Enum


from .ast import BuiltInFun, AST
from .protocol_version import (
    PlutusVersion,
    semantics_variant,
    COST_MODEL_FILE_FOR_VARIANT,
    CURRENT_MAINNET_PROTOCOL_VERSION,
    ledger_language_available,
)


class BudgetMode(Enum):
    CPU = "cpu"
    Memory = "memory"


@dataclasses.dataclass
class Budget:
    cpu: int
    memory: int

    def __add__(self, other: "Budget") -> "Budget":
        return Budget(self.cpu + other.cpu, self.memory + other.memory)

    def __sub__(self, other: "Budget") -> "Budget":
        return Budget(self.cpu - other.cpu, self.memory - other.memory)

    def __mul__(self, other: int) -> "Budget":
        return Budget(self.cpu * other, self.memory * other)

    def __isub__(self, other: "Budget") -> "Budget":
        self.cpu -= other.cpu
        self.memory -= other.memory
        return self

    def __iadd__(self, other: "Budget") -> "Budget":
        self.cpu += other.cpu
        self.memory += other.memory
        return self

    def __imul__(self, other: int) -> "Budget":
        self.cpu *= other
        self.memory *= other
        return self

    def __radd__(self, other: "Budget") -> "Budget":
        return Budget(self.cpu + other.cpu, self.memory + other.memory)

    def __rsub__(self, other: "Budget") -> "Budget":
        return Budget(self.cpu - other.cpu, self.memory - other.memory)

    def __rmul__(self, other: int) -> "Budget":
        return Budget(self.cpu * other, self.memory * other)

    def __ge__(self, other: "Budget") -> bool:
        return self.cpu >= other.cpu and self.memory >= other.memory

    def __gt__(self, other: "Budget") -> bool:
        return self.cpu > other.cpu and self.memory > other.memory

    def __lt__(self, other: "Budget") -> bool:
        return self.cpu < other.cpu and self.memory < other.memory

    def __le__(self, other: "Budget") -> bool:
        return self.cpu <= other.cpu and self.memory <= other.memory

    def __eq__(self, other: "Budget") -> bool:
        return self.cpu == other.cpu and self.memory == other.memory

    def exhausted(self):
        return self.cpu < 0 or self.memory < 0


# Costing functions
# See plutus-core/plutus-core/src/PlutusCore/Evaluation/Machine/CostingFun/Core.hs
# Each costing function receives the sizes of the builtin arguments (x, y, z, u, ...)
# in the order of the arguments.


class CostingFun:
    def cost(self, *memories: int, values: List[AST] = ()) -> int:
        raise NotImplementedError("Abstract cost not implemented")

    @classmethod
    def from_arguments(cls, arguments: Union[Dict[str, Any], int]):
        """Parses the arguments of the Plutus Core cost model description"""
        return cls(**arguments)


@dataclasses.dataclass
class ConstantCost(CostingFun):
    constant: int = 0

    def cost(self, *memories: int, values=()) -> int:
        return self.constant

    @classmethod
    def from_arguments(cls, arguments: int):
        return cls(arguments)


@dataclasses.dataclass
class LinearCost(CostingFun):
    """intercept + slope * size, where size is selected from the arguments by the subclass"""

    intercept: int = 0
    slope: int = 0

    def size(self, memories) -> int:
        raise NotImplementedError()

    def cost(self, *memories: int, values=()) -> int:
        return self.intercept + self.slope * self.size(memories)


class LinearInX(LinearCost):
    def size(self, memories):
        return memories[0]


class LinearInY(LinearCost):
    def size(self, memories):
        return memories[1]


class LinearInZ(LinearCost):
    def size(self, memories):
        return memories[2]


class LinearInU(LinearCost):
    def size(self, memories):
        return memories[3]


class AddedSizes(LinearCost):
    def size(self, memories):
        return sum(memories)


class MultipliedSizes(LinearCost):
    def size(self, memories):
        return math.prod(memories)


class MinSize(LinearCost):
    def size(self, memories):
        return min(memories)


class MaxSize(LinearCost):
    def size(self, memories):
        return max(memories)


class LinearInMaxYz(LinearCost):
    def size(self, memories):
        return max(memories[1], memories[2])


@dataclasses.dataclass
class SubtractedSizes(LinearCost):
    minimum: int = 0

    def size(self, memories):
        return max(memories[0] - memories[1], self.minimum)


@dataclasses.dataclass
class LinearInY2(LinearCost):
    # parsed but ignored by the reference implementation
    minimum: int = 0

    def size(self, memories):
        return memories[1]


@dataclasses.dataclass
class TwoVariableLinearCost(CostingFun):
    intercept: int = 0
    slope1: int = 0
    slope2: int = 0


class LinearInXAndY(TwoVariableLinearCost):
    def cost(self, *memories: int, values=()) -> int:
        return self.intercept + self.slope1 * memories[0] + self.slope2 * memories[1]


class LinearInYAndZ(TwoVariableLinearCost):
    def cost(self, *memories: int, values=()) -> int:
        return self.intercept + self.slope1 * memories[1] + self.slope2 * memories[2]


@dataclasses.dataclass
class QuadraticCost(CostingFun):
    """c0 + c1 * size + c2 * size^2"""

    c0: int = 0
    c1: int = 0
    c2: int = 0
    index = 0

    def cost(self, *memories: int, values=()) -> int:
        s = memories[self.index]
        return self.c0 + self.c1 * s + self.c2 * s * s


class QuadraticInX(QuadraticCost):
    index = 0


class QuadraticInY(QuadraticCost):
    index = 1


class QuadraticInZ(QuadraticCost):
    index = 2


@dataclasses.dataclass
class QuadraticInXAndY(CostingFun):
    c00: int = 0
    c10: int = 0
    c01: int = 0
    c20: int = 0
    c11: int = 0
    c02: int = 0
    minimum: int = 0

    def cost(self, *memories: int, values=()) -> int:
        x, y = memories[0], memories[1]
        poly = (
            self.c00
            + self.c10 * x
            + self.c01 * y
            + self.c20 * x * x
            + self.c11 * x * y
            + self.c02 * y * y
        )
        return max(poly, self.minimum)


@dataclasses.dataclass
class WithInteractionInXAndY(CostingFun):
    c00: int = 0
    c10: int = 0
    c01: int = 0
    c11: int = 0

    def cost(self, *memories: int, values=()) -> int:
        x, y = memories[0], memories[1]
        return self.c00 + self.c10 * x + self.c01 * y + self.c11 * x * y


@dataclasses.dataclass
class ExpModCost(CostingFun):
    """Costing of expModInteger a e m, penalized by 50% if a is larger than m"""

    coefficient00: int = 0
    coefficient11: int = 0
    coefficient12: int = 0

    def cost(self, *memories: int, values=()) -> int:
        aa, ee, mm = memories[0], memories[1], memories[2]
        cost0 = (
            self.coefficient00
            + self.coefficient11 * ee * mm
            + self.coefficient12 * ee * mm * mm
        )
        if aa <= mm:
            return cost0
        return cost0 + cost0 // 2


@dataclasses.dataclass
class LiteralInYOrLinearInZ(LinearCost):
    """
    For integerToByteString: if the width (y) is zero, linear in z, otherwise y
    """

    def cost(self, *memories: int, values=()) -> int:
        if memories[1] == 0:
            return self.intercept + self.slope * memories[2]
        return memories[1]


@dataclasses.dataclass
class ModelWithConstant(CostingFun):
    """A costing function combining a constant and another model, depending on the diagonal"""

    constant: int
    model: CostingFun

    @classmethod
    def from_arguments(cls, arguments: Dict[str, Any]):
        return cls(arguments["constant"], parse_costing_fun(arguments["model"]))


class ConstAboveDiagonal(ModelWithConstant):
    def cost(self, *memories: int, values=()) -> int:
        if memories[0] < memories[1]:
            return self.constant
        return self.model.cost(*memories, values=values)


class ConstBelowDiagonal(ModelWithConstant):
    def cost(self, *memories: int, values=()) -> int:
        if memories[0] > memories[1]:
            return self.constant
        return self.model.cost(*memories, values=values)


class ConstOffDiagonal(ModelWithConstant):
    def cost(self, *memories: int, values=()) -> int:
        if memories[0] != memories[1]:
            return self.constant
        return self.model.cost(memories[0], values=values)


class AboveAndBelowDiagonal(ModelWithConstant):
    """Ignores the constant and runs the model on (max(x, y), min(x, y))"""

    def cost(self, *memories: int, values=()) -> int:
        x, y = memories[0], memories[1]
        return self.model.cost(max(x, y), min(x, y), values=values)


class LinearOnDiagonal(ConstOffDiagonal):
    """Backwards compatible name for const_off_diagonal with a linear model on the diagonal"""

    @classmethod
    def from_arguments(cls, arguments: Dict[str, Any]):
        return cls(
            arguments["constant"],
            LinearInX(arguments["intercept"], arguments["slope"]),
        )


COSTING_FUN_DICT = {
    fun.__name__: fun
    for fun in (
        ConstantCost,
        LinearInX,
        LinearInY,
        LinearInZ,
        LinearInU,
        AddedSizes,
        MultipliedSizes,
        MinSize,
        MaxSize,
        LinearInMaxYz,
        SubtractedSizes,
        LinearInY2,
        LinearInXAndY,
        LinearInYAndZ,
        QuadraticInX,
        QuadraticInY,
        QuadraticInZ,
        QuadraticInXAndY,
        WithInteractionInXAndY,
        ExpModCost,
        LiteralInYOrLinearInZ,
        ConstAboveDiagonal,
        ConstBelowDiagonal,
        ConstOffDiagonal,
        AboveAndBelowDiagonal,
        LinearOnDiagonal,
    )
}


def parse_costing_fun(model: dict) -> CostingFun:
    type, arguments = model["type"], model["arguments"]
    CamelCaseType = "".join(x.capitalize() for x in type.split("_"))
    return COSTING_FUN_DICT[CamelCaseType].from_arguments(arguments)


@dataclasses.dataclass
class BuiltinCostModel:
    cpu: Dict[BuiltInFun, CostingFun]
    memory: Dict[BuiltInFun, CostingFun]
    # the JSON description this model was parsed from (allows updating parameters)
    source: dict = None


class CekOp(enum.Enum):
    Const = enum.auto()
    Var = enum.auto()
    Lam = enum.auto()
    Apply = enum.auto()
    Delay = enum.auto()
    Force = enum.auto()
    Builtin = enum.auto()
    Startup = enum.auto()
    Constr = enum.auto()
    Case = enum.auto()


@dataclasses.dataclass
class CekMachineCostModel:
    cpu: Dict[CekOp, ConstantCost]
    memory: Dict[CekOp, ConstantCost]
    # the JSON description this model was parsed from (allows updating parameters)
    source: dict = None


def builtin_fun_from_cost_model_name(name: str) -> BuiltInFun:
    builtin_fun_name = "_".join(x[:1].capitalize() + x[1:] for x in name.split("_"))
    return BuiltInFun.__members__[builtin_fun_name]


def parse_builtin_cost_model(model: dict) -> BuiltinCostModel:
    """
    Parses a builtin cost model JSON description.
    Entries for builtins unknown to this implementation are skipped.
    """
    cost_model = BuiltinCostModel({}, {}, model)
    for fun, d in model.items():
        try:
            builtin_fun = builtin_fun_from_cost_model_name(fun)
        except KeyError:
            continue
        cost_model.memory[builtin_fun] = parse_costing_fun(d["memory"])
        cost_model.cpu[builtin_fun] = parse_costing_fun(d["cpu"])
    return cost_model


def parse_cek_machine_cost_model(model: dict) -> CekMachineCostModel:
    cost_model = CekMachineCostModel({}, {}, model)
    for op, d in model.items():
        enum_name = str(op)[len("cek") :][: -len("Cost")]
        cek_op = CekOp.__members__[enum_name]
        cost_model.memory[cek_op] = ConstantCost(d["exBudgetMemory"])
        cost_model.cpu[cek_op] = ConstantCost(d["exBudgetCPU"])
    return cost_model


# Cost model parameters (as set by the ledger)
# See plutus-core/plutus-core/src/PlutusCore/Evaluation/Machine/CostModelInterface.hs

COST_MODEL_FILES_DIR = Path(__file__).parent.joinpath("cost_model_files")
VARIANTS_DIR = COST_MODEL_FILES_DIR.joinpath("variants")
PARAM_NAMES_DIR = COST_MODEL_FILES_DIR.joinpath("param_names")
NETWORK_CONFIG_DIR = COST_MODEL_FILES_DIR
# Parameters missing from the ledger parameter list are set to this value
MAX_INT64 = 2**63 - 1


def flatten_params(model: dict, prefix: str = "") -> Dict[str, int]:
    """Flattens the numeric entries of a cost model description to parameter names joined by '-'"""
    res = {}
    for k, v in model.items():
        name = f"{prefix}-{k}" if prefix else k
        if isinstance(v, dict):
            res.update(flatten_params(v, name))
        elif isinstance(v, int):
            res[name] = v
    return res


def apply_params(model: dict, params: Dict[str, int]) -> dict:
    """
    Returns a copy of the cost model description with the given parameters (by name) overridden.
    Raises a KeyError for parameter names that do not exist in the model.
    """
    model = copy.deepcopy(model)
    flat = flatten_params(model)
    for name, value in params.items():
        if name not in flat:
            raise KeyError(f"Unknown cost model parameter {name}")
        # walk the path; keys may contain '-'-free names only
        path = name.split("-")
        d = model
        for p in path[:-1]:
            d = d[p]
        d[path[-1]] = value
    return model


@functools.lru_cache()
def param_names(plutus_version: PlutusVersion) -> List[str]:
    """The ledger cost model parameter names, in the order of the ledger parameter list"""
    with open(PARAM_NAMES_DIR.joinpath(f"{plutus_version.value}.json")) as f:
        return json.load(f)


def params_from_list(plutus_version: PlutusVersion, values: List[int]):
    """
    Maps a ledger cost model parameter list to named parameters.
    Like the ledger, missing parameters are set to the maximum 64 bit integer,
    superfluous parameters are ignored.
    """
    names = param_names(plutus_version)
    values = list(values) + [MAX_INT64] * (len(names) - len(values))
    return dict(zip(names, values))


def params_from_network_config(plutus_version: PlutusVersion, network_config: dict):
    """
    Named parameters of the network config for one ledger language.
    Parameters known to the ledger language but not set in the config are set to the maximum 64 bit
    integer (as the ledger does for parameter lists that are too short).
    """
    return {n: network_config.get(n, MAX_INT64) for n in param_names(plutus_version)}


def _builtin_params(params: Dict[str, int], model: dict) -> Dict[str, int]:
    keys = flatten_params(model)
    return {k: v for k, v in params.items() if k in keys}


def updated_builtin_cost_model_from_network_config(
    builtin_cost_model: BuiltinCostModel, network_config: Dict[str, int]
) -> BuiltinCostModel:
    """Overrides the parameters of the cost model with the (named) parameters of the network config"""
    return parse_builtin_cost_model(
        apply_params(
            builtin_cost_model.source,
            _builtin_params(network_config, builtin_cost_model.source),
        )
    )


def updated_cek_machine_cost_model_from_network_config(
    cek_machine_cost_model: CekMachineCostModel, network_config: Dict[str, int]
) -> CekMachineCostModel:
    """Overrides the parameters of the cost model with the (named) parameters of the network config"""
    return parse_cek_machine_cost_model(
        apply_params(
            cek_machine_cost_model.source,
            _builtin_params(network_config, cek_machine_cost_model.source),
        )
    )


@functools.lru_cache()
def _variant_json(kind: str, file_variant: str) -> dict:
    with open(VARIANTS_DIR.joinpath(f"{kind}{file_variant}.json")) as f:
        return json.load(f)


def load_network_config(config_date: datetime.date):
    """
    Loads the network config from the network config directory that was released last before the given date
    """
    latest_date = None
    latest_dir_name = None
    for dir in NETWORK_CONFIG_DIR.iterdir():
        if not dir.is_dir():
            continue
        try:
            dir_date = datetime.date.fromisoformat(dir.name)
        except ValueError:
            continue
        if dir_date > config_date:
            continue
        if latest_date is None or dir_date > latest_date:
            latest_date = dir_date
            latest_dir_name = dir.name
    network_config_dir = NETWORK_CONFIG_DIR.joinpath(latest_dir_name)
    (file,) = [f for f in network_config_dir.iterdir() if f.suffix == ".json"]
    with open(file) as f:
        return json.load(f)


@functools.lru_cache(maxsize=1)
def latest_network_config():
    """
    Loads the latest network config from the network config directory that is most recent
    """
    return load_network_config(datetime.date.today())


def latest_network_config_plutus(plutus_version: PlutusVersion):
    return latest_network_config()[plutus_version.value]


def _cost_model_json(
    kind: str, plutus_version: PlutusVersion, protocol_version: int
) -> dict:
    variant = semantics_variant(plutus_version, protocol_version)
    model = _variant_json(kind, COST_MODEL_FILE_FOR_VARIANT[variant])
    if protocol_version <= CURRENT_MAINNET_PROTOCOL_VERSION and (
        ledger_language_available(plutus_version, protocol_version)
    ):
        # the network parameters are only meaningful for protocol versions that are (or were) active
        params = params_from_network_config(
            plutus_version, latest_network_config_plutus(plutus_version)
        )
        model = apply_params(model, _builtin_params(params, model))
    return model


@functools.lru_cache()
def default_builtin_cost_model(
    plutus_version: PlutusVersion,
    protocol_version: int = CURRENT_MAINNET_PROTOCOL_VERSION,
) -> BuiltinCostModel:
    """
    The builtin cost model for the ledger language and protocol version.
    For protocol versions up to the current mainnet version, the parameters are the latest mainnet parameters,
    for future protocol versions the default parameters of the reference implementation.
    """
    return parse_builtin_cost_model(
        _cost_model_json("builtinCostModel", plutus_version, protocol_version)
    )


@functools.lru_cache()
def default_cek_machine_cost_model(
    plutus_version: PlutusVersion,
    protocol_version: int = CURRENT_MAINNET_PROTOCOL_VERSION,
) -> CekMachineCostModel:
    """See default_builtin_cost_model"""
    return parse_cek_machine_cost_model(
        _cost_model_json("cekMachineCosts", plutus_version, protocol_version)
    )


def default_builtin_cost_model_plutus_v1():
    return default_builtin_cost_model(PlutusVersion.PlutusV1)


def default_builtin_cost_model_plutus_v2():
    return default_builtin_cost_model(PlutusVersion.PlutusV2)


def default_builtin_cost_model_plutus_v3():
    return default_builtin_cost_model(PlutusVersion.PlutusV3)


def default_cek_machine_cost_model_plutus_v1():
    return default_cek_machine_cost_model(PlutusVersion.PlutusV1)


def default_cek_machine_cost_model_plutus_v2():
    return default_cek_machine_cost_model(PlutusVersion.PlutusV2)


def default_cek_machine_cost_model_plutus_v3():
    return default_cek_machine_cost_model(PlutusVersion.PlutusV3)


def default_budget():
    return Budget(memory=14000000, cpu=10000000000)
