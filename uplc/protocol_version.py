"""
Protocol version and ledger language dependent behaviour of the Plutus evaluator.

Mirrors IntersectMBO/plutus (plutus-ledger-api/src/PlutusLedgerApi/Common/Versions.hs,
ProtocolVersions.hs, V*/EvaluationContext.hs and Common/Eval.hs).
"""

import enum
from typing import Dict, FrozenSet, List, Tuple


class PlutusVersion(enum.Enum):
    """The Plutus ledger language"""

    PlutusV1 = "PlutusV1"
    PlutusV2 = "PlutusV2"
    PlutusV3 = "PlutusV3"
    PlutusV4 = "PlutusV4"


class ProtocolVersion(enum.IntEnum):
    """Major Cardano protocol versions"""

    ALONZO = 5
    VASIL = 7
    VALENTINE = 8
    CHANG = 9
    PLOMIN = 10
    VAN_ROSSEM = 11
    DIJKSTRA = 12


# the protocol version currently active on mainnet
CURRENT_MAINNET_PROTOCOL_VERSION = ProtocolVersion.VAN_ROSSEM
NEWEST_PROTOCOL_VERSION = ProtocolVersion.DIJKSTRA


class SemanticsVariant(enum.Enum):
    """DefaultFunSemanticsVariant{A..G}"""

    A = "A"
    B = "B"
    C = "C"
    D = "D"
    E = "E"
    F = "F"
    G = "G"


class Caser(enum.Enum):
    """Which constants may be scrutinized by case"""

    # case on constants is not available (only constr values)
    Unavailable = "unavailable"
    # unit, bool, integer, list and pair
    NoData = "no-data"
    # additionally Data (Constr only)
    WithData = "with-data"


PlcVersion = Tuple[int, int, int]
PLC_VERSION_1_0_0: PlcVersion = (1, 0, 0)
PLC_VERSION_1_1_0: PlcVersion = (1, 1, 0)
PLC_VERSION_1_2_0: PlcVersion = (1, 2, 0)

# Builtin batches, by BuiltInFun member name
BATCH_1 = [
    "AddInteger",
    "SubtractInteger",
    "MultiplyInteger",
    "DivideInteger",
    "QuotientInteger",
    "RemainderInteger",
    "ModInteger",
    "EqualsInteger",
    "LessThanInteger",
    "LessThanEqualsInteger",
    "AppendByteString",
    "ConsByteString",
    "SliceByteString",
    "LengthOfByteString",
    "IndexByteString",
    "EqualsByteString",
    "LessThanByteString",
    "LessThanEqualsByteString",
    "Sha2_256",
    "Sha3_256",
    "Blake2b_256",
    "VerifyEd25519Signature",
    "AppendString",
    "EqualsString",
    "EncodeUtf8",
    "DecodeUtf8",
    "IfThenElse",
    "ChooseUnit",
    "Trace",
    "FstPair",
    "SndPair",
    "ChooseList",
    "MkCons",
    "HeadList",
    "TailList",
    "NullList",
    "ChooseData",
    "ConstrData",
    "MapData",
    "ListData",
    "IData",
    "BData",
    "UnConstrData",
    "UnMapData",
    "UnListData",
    "UnIData",
    "UnBData",
    "EqualsData",
    "MkPairData",
    "MkNilData",
    "MkNilPairData",
]
BATCH_2 = ["SerialiseData"]
BATCH_3 = ["VerifyEcdsaSecp256k1Signature", "VerifySchnorrSecp256k1Signature"]
BATCH_4A = [
    "Bls12_381_G1_Add",
    "Bls12_381_G1_Neg",
    "Bls12_381_G1_ScalarMul",
    "Bls12_381_G1_Equal",
    "Bls12_381_G1_HashToGroup",
    "Bls12_381_G1_Compress",
    "Bls12_381_G1_Uncompress",
    "Bls12_381_G2_Add",
    "Bls12_381_G2_Neg",
    "Bls12_381_G2_ScalarMul",
    "Bls12_381_G2_Equal",
    "Bls12_381_G2_HashToGroup",
    "Bls12_381_G2_Compress",
    "Bls12_381_G2_Uncompress",
    "Bls12_381_MillerLoop",
    "Bls12_381_MulMlResult",
    "Bls12_381_FinalVerify",
    "Keccak_256",
    "Blake2b_224",
]
BATCH_4B = ["IntegerToByteString", "ByteStringToInteger"]
BATCH_5 = [
    "AndByteString",
    "OrByteString",
    "XorByteString",
    "ComplementByteString",
    "ReadBit",
    "WriteBits",
    "ReplicateByte",
    "ShiftByteString",
    "RotateByteString",
    "CountSetBits",
    "FindFirstSetBit",
    "Ripemd_160",
]
BATCH_6 = [
    "ExpModInteger",
    "DropList",
    "LengthOfArray",
    "ListToArray",
    "IndexArray",
    "Bls12_381_G1_MultiScalarMul",
    "Bls12_381_G2_MultiScalarMul",
    "InsertCoin",
    "LookupCoin",
    "UnionValue",
    "ValueContains",
    "ValueData",
    "UnValueData",
    "ScaleValue",
]
BATCH_7 = ["MultiIndexArray", "Policies", "AssetCount", "KeepPolicies", "DropPolicies"]

PV = ProtocolVersion
LL = PlutusVersion

LEDGER_LANGUAGE_INTRODUCED_IN: Dict[PlutusVersion, ProtocolVersion] = {
    LL.PlutusV1: PV.ALONZO,
    LL.PlutusV2: PV.VASIL,
    LL.PlutusV3: PV.CHANG,
    LL.PlutusV4: PV.DIJKSTRA,
}

BUILTINS_INTRODUCED_IN: Dict[PlutusVersion, Dict[ProtocolVersion, List[str]]] = {
    LL.PlutusV1: {
        PV.ALONZO: BATCH_1,
        PV.VAN_ROSSEM: BATCH_2 + BATCH_3 + BATCH_4A + BATCH_4B + BATCH_5 + BATCH_6,
        PV.DIJKSTRA: BATCH_7,
    },
    LL.PlutusV2: {
        PV.VASIL: BATCH_1 + BATCH_2,
        PV.VALENTINE: BATCH_3,
        PV.PLOMIN: BATCH_4B,
        PV.VAN_ROSSEM: BATCH_4A + BATCH_5 + BATCH_6,
        PV.DIJKSTRA: BATCH_7,
    },
    LL.PlutusV3: {
        PV.CHANG: BATCH_1 + BATCH_2 + BATCH_3 + BATCH_4A + BATCH_4B,
        PV.PLOMIN: BATCH_5,
        PV.VAN_ROSSEM: BATCH_6,
        PV.DIJKSTRA: BATCH_7,
    },
    LL.PlutusV4: {
        PV.DIJKSTRA: BATCH_1
        + BATCH_2
        + BATCH_3
        + BATCH_4A
        + BATCH_4B
        + BATCH_5
        + BATCH_6
        + BATCH_7,
    },
}

PLC_VERSIONS_INTRODUCED_IN: Dict[PlutusVersion, Dict[ProtocolVersion, List]] = {
    LL.PlutusV1: {
        PV.ALONZO: [PLC_VERSION_1_0_0],
        PV.VAN_ROSSEM: [PLC_VERSION_1_1_0],
        PV.DIJKSTRA: [PLC_VERSION_1_2_0],
    },
    LL.PlutusV2: {
        PV.VASIL: [PLC_VERSION_1_0_0],
        PV.VAN_ROSSEM: [PLC_VERSION_1_1_0],
        PV.DIJKSTRA: [PLC_VERSION_1_2_0],
    },
    LL.PlutusV3: {
        PV.CHANG: [PLC_VERSION_1_0_0, PLC_VERSION_1_1_0],
        PV.DIJKSTRA: [PLC_VERSION_1_2_0],
    },
    LL.PlutusV4: {
        PV.DIJKSTRA: [PLC_VERSION_1_0_0, PLC_VERSION_1_1_0, PLC_VERSION_1_2_0],
    },
}


def _collect_up_to(table: Dict[ProtocolVersion, List], pv: int) -> FrozenSet:
    return frozenset(x for intro, xs in table.items() if intro <= pv for x in xs)


def ledger_language_available(ll: PlutusVersion, pv: int) -> bool:
    return LEDGER_LANGUAGE_INTRODUCED_IN[ll] <= pv


def builtins_available(ll: PlutusVersion, pv: int) -> FrozenSet[str]:
    """Names of the BuiltInFun members available in the ledger language at the protocol version"""
    return _collect_up_to(BUILTINS_INTRODUCED_IN[ll], pv)


def plc_versions_available(ll: PlutusVersion, pv: int) -> FrozenSet[PlcVersion]:
    return _collect_up_to(PLC_VERSIONS_INTRODUCED_IN[ll], pv)


def semantics_variant(ll: PlutusVersion, pv: int) -> SemanticsVariant:
    if ll in (LL.PlutusV1, LL.PlutusV2):
        if pv < PV.CHANG:
            return SemanticsVariant.A
        if pv < PV.VAN_ROSSEM:
            return SemanticsVariant.B
        if pv < PV.DIJKSTRA:
            return SemanticsVariant.D
        return SemanticsVariant.F
    if ll == LL.PlutusV3:
        if pv < PV.VAN_ROSSEM:
            return SemanticsVariant.C
        if pv < PV.DIJKSTRA:
            return SemanticsVariant.E
        return SemanticsVariant.G
    if ll == LL.PlutusV4:
        return SemanticsVariant.G
    raise NotImplementedError(f"Unknown ledger language {ll}")


def caser(pv: int, plc_version: PlcVersion) -> Caser:
    if pv < PV.VAN_ROSSEM:
        return Caser.Unavailable
    if pv < PV.DIJKSTRA or plc_version < PLC_VERSION_1_2_0:
        return Caser.NoData
    return Caser.WithData


def full_scope_check(pv: int) -> bool:
    """
    Before Dijkstra, free variables inside case and constr terms are not detected
    before evaluation (they only fail when evaluated).
    """
    return pv >= PV.DIJKSTRA


# The cost model file (shape and default values) used by each semantics variant
COST_MODEL_FILE_FOR_VARIANT: Dict[SemanticsVariant, str] = {
    SemanticsVariant.A: "A",
    SemanticsVariant.B: "B",
    SemanticsVariant.C: "C",
    SemanticsVariant.D: "D",
    SemanticsVariant.E: "E",
    SemanticsVariant.F: "D",
    SemanticsVariant.G: "E",
}


# Builtins whose integer arguments must lie within the Cardano integer bounds (semvar D and E only)
INTEGER_BOUNDED_VARIANTS = frozenset({SemanticsVariant.D, SemanticsVariant.E})
MIN_BOUND_INTEGER = -(2**262143)
MAX_BOUND_INTEGER = 2**262143 - 1
MAX_BOUND_BYTESTRING = 65536

# argument positions unlifted as CInteger in the integer bounded variants
INTEGER_BOUNDED_ARGUMENTS: Dict[str, Tuple[int, ...]] = {
    "AddInteger": (0, 1),
    "SubtractInteger": (0, 1),
    "MultiplyInteger": (0, 1),
    "DivideInteger": (0, 1),
    "QuotientInteger": (0, 1),
    "RemainderInteger": (0, 1),
    "ModInteger": (0, 1),
    "LessThanInteger": (0, 1),
    "LessThanEqualsInteger": (0, 1),
    # only relevant with mod 256 semantics, otherwise the argument must be a byte anyways
    "ConsByteString": (0,),
}

# variants in which bytestring arguments are unlifted as CByteString (length <= 65536).
# Released plutus (1.71 - 1.73) uses D-G; plutus master (#8059, unreleased) applies it to all variants.
BYTESTRING_BOUNDED_VARIANTS = frozenset(
    {SemanticsVariant.D, SemanticsVariant.E, SemanticsVariant.F, SemanticsVariant.G}
)

# argument positions unlifted as CByteString in the bytestring bounded variants
BYTESTRING_BOUNDED_ARGUMENTS: Dict[str, Tuple[int, ...]] = {
    "AppendByteString": (0, 1),
    "ConsByteString": (1,),
    "SliceByteString": (2,),
    "IndexByteString": (0,),
    "EqualsByteString": (0, 1),
    "LessThanByteString": (0, 1),
    "LessThanEqualsByteString": (0, 1),
    "Sha2_256": (0,),
    "Sha3_256": (0,),
    "Blake2b_256": (0,),
    "VerifyEd25519Signature": (1,),
    "VerifySchnorrSecp256k1Signature": (1,),
    "DecodeUtf8": (0,),
    "Bls12_381_G1_HashToGroup": (0,),
    "Bls12_381_G2_HashToGroup": (0,),
    "Keccak_256": (0,),
    "Blake2b_224": (0,),
    "ByteStringToInteger": (1,),
    "AndByteString": (1, 2),
    "OrByteString": (1, 2),
    "XorByteString": (1, 2),
    "ComplementByteString": (0,),
    "ReadBit": (0,),
    "CountSetBits": (0,),
    "FindFirstSetBit": (0,),
    "Ripemd_160": (0,),
}

STRING_COSTED_BUILTINS = frozenset({"AppendString", "EqualsString", "EncodeUtf8"})

# consByteString: V1 semantics (integer mod 256) or V2 semantics (integer must be a byte)
CONS_BYTESTRING_MOD_256_VARIANTS = frozenset(
    {SemanticsVariant.A, SemanticsVariant.B, SemanticsVariant.D, SemanticsVariant.F}
)

# appendString/equalsString/encodeUtf8 cost strings by utf-8 byte length // 4 in these variants
# (and by number of code points in A, B, C)
STRING_BYTE_LENGTH_COSTING_VARIANTS = frozenset(
    {SemanticsVariant.D, SemanticsVariant.E, SemanticsVariant.F, SemanticsVariant.G}
)
