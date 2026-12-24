import collections.abc
import dataclasses
import enum
import functools
import json
import logging
import sys
import typing
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum, auto
import hashlib
from itertools import zip_longest
from typing import List, Any, Dict, Union, Callable

import bitarray
import cbor2
import frozendict
from frozenlist2 import frozenlist
from collections import UserList

import nacl.bindings
import nacl.exceptions
from Crypto.Hash import keccak
from Crypto.Hash.RIPEMD160 import RIPEMD160Hash

try:
    import pysecp256k1
except ImportError as e:
    pysecp256k1 = None

try:
    import pysecp256k1.extrakeys
    import pysecp256k1.schnorrsig as schnorrsig
except (RuntimeError, ImportError) as e:
    schnorrsig = None

try:
    from pyblst import BlstP1Element, BlstP2Element, BlstFP12Element
except ImportError:
    BlstP1Element, BlstP2Element, BlstFP12Element = (
        type("BlstP1Element", (), {}),
        type("BlstP2Element", (), {}),
        type("BlstFP12Element", (), {}),
    )

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(32000)
else:
    pass  # Python <= 3.10


@functools.lru_cache()
def pyblst():
    try:
        import pyblst
    except ImportError:
        raise RuntimeError(
            "BLS extensions not installed. Run 'pip install \"uplc[bls]\"', 'pip install pyblst' or 'uv sync --dev' for bls primitive support."
        )
    return pyblst


class UPLCDialect(enum.Enum):
    LegacyAiken = "legacy-aiken"
    Plutus = "plutus"


class Context:
    pass


@dataclass
class FrameApplyFun(Context):
    fun: Any
    ctx: Context


@dataclass
class FrameApplyArg(Context):
    env: frozendict.frozendict
    term: "AST"
    ctx: Context


@dataclass
class FrameApplyFunArg(Context):
    arg: Any
    ctx: Context


@dataclass
class FrameForce(Context):
    ctx: Context


@dataclass
class NoFrame(Context):
    pass


@dataclass
class FrameConstr(Context):
    env: frozendict.frozendict
    tag: int
    fields: List["AST"]
    resolved_fields: List["AST"]
    ctx: Context


@dataclass
class FrameCases(Context):
    env: frozendict.frozendict
    branches: List["AST"]
    ctx: Context


class Step:
    pass


@dataclass
class Return:
    context: Context
    value: Any


@dataclass
class Compute:
    ctx: Context
    env: frozendict.frozendict
    term: "AST"


@dataclass
class Done:
    term: "AST"


_LOGGER = logging.getLogger(__name__)


class AST:
    _fields = []

    def dumps(self, dialect=UPLCDialect.Plutus) -> str:
        raise NotImplementedError()

    def ex_mem(self) -> int:
        """The memory consumption of this element"""
        raise NotImplementedError()

    def literal_cost(self):
        """The memory consumption of this element if interpreted literally as size"""
        raise NotImplementedError()


@dataclass(frozen=True)
class Constant(AST):
    def dumps(self, dialect=UPLCDialect.Plutus) -> str:
        return f"(con {self.typestring(dialect=dialect)} {self.valuestring(dialect=dialect)})"

    def valuestring(self, dialect=UPLCDialect.Plutus):
        raise NotImplementedError()

    def typestring(self, dialect=UPLCDialect.Plutus):
        raise NotImplementedError()


@dataclass(frozen=True)
class BuiltinUnit(Constant):
    def typestring(self, dialect=UPLCDialect.Plutus):
        return "unit"

    def valuestring(self, dialect=UPLCDialect.Plutus):
        return "()"

    def ex_mem(self) -> int:
        return 1


@dataclass(frozen=True)
class BuiltinBool(Constant):
    value: bool

    def typestring(self, dialect=UPLCDialect.Plutus):
        return "bool"

    def valuestring(self, dialect=UPLCDialect.Plutus):
        return str(self.value)

    def ex_mem(self) -> int:
        return 1


@dataclass(frozen=True)
class BuiltinInteger(Constant):
    value: int

    def typestring(self, dialect=UPLCDialect.Plutus):
        return "integer"

    def valuestring(self, dialect=UPLCDialect.Plutus):
        return str(self.value)

    def ex_mem(self) -> int:
        if self.value == 0:
            return 1
        return ((self.value.bit_length() - 1) // 64) + 1

    def literal_cost(self):
        # based on https://github.com/aiken-lang/aiken/blob/620fe6b2997537aab655fefaf27b43e5c8ed1916/crates/uplc/src/machine/value.rs#L256
        # also found in https://github.com/IntersectMBO/plutus/blob/2ccdd22919e930b5b12d19ad8a934aa586734554/plutus-core/plutus-core/src/PlutusCore/Evaluation/Machine/ExMemoryUsage.hs#L199
        if self.value == 0:
            return 0
        return (self.value - 1) // 8 + 1

    def __add__(self, other):
        assert isinstance(
            other, BuiltinInteger
        ), "Trying to add two non-builtin-integers"
        return BuiltinInteger(self.value + other.value)

    def __sub__(self, other):
        assert isinstance(
            other, BuiltinInteger
        ), "Trying to sub two non-builtin-integers"
        return BuiltinInteger(self.value - other.value)

    def __mul__(self, other):
        assert isinstance(
            other, BuiltinInteger
        ), "Trying to mul two non-builtin-integers"
        return BuiltinInteger(self.value * other.value)

    def __floordiv__(self, other):
        assert isinstance(
            other, BuiltinInteger
        ), "Trying to floordiv two non-builtin-integers"
        return BuiltinInteger(self.value // other.value)

    def __mod__(self, other):
        assert isinstance(
            other, BuiltinInteger
        ), "Trying to mod two non-builtin-integers"
        return BuiltinInteger(self.value % other.value)

    def __neg__(self):
        return BuiltinInteger(-self.value)

    def __eq__(self, other):
        assert isinstance(
            other, BuiltinInteger
        ), "Trying to eq two non-builtin-integers"
        return BuiltinBool(self.value == other.value)

    def __le__(self, other):
        assert isinstance(
            other, BuiltinInteger
        ), "Trying to le two non-builtin-integers"
        return BuiltinBool(self.value <= other.value)

    def __lt__(self, other):
        assert isinstance(
            other, BuiltinInteger
        ), "Trying to lt two non-builtin-integers"
        return BuiltinBool(self.value < other.value)


@dataclass(frozen=True)
class BuiltinByteString(Constant):
    value: bytes

    def typestring(self, dialect=UPLCDialect.Plutus):
        return "bytestring"

    def valuestring(self, dialect=UPLCDialect.Plutus):
        return f"#{self.value.hex()}"

    def ex_mem(self) -> int:
        if not self.value:
            return 1
        return ((len(self.value) - 1) // 8) + 1

    def __add__(self, other):
        assert isinstance(
            other, BuiltinByteString
        ), "Trying to add two non-builtin-bytestrings"
        return BuiltinByteString(self.value + other.value)

    def __len__(self):
        return BuiltinInteger(len(self.value))

    def __eq__(self, other):
        assert isinstance(
            other, BuiltinByteString
        ), "Trying to eq two non-builtin-bytestrings"
        return BuiltinBool(self.value == other.value)

    def __le__(self, other):
        assert isinstance(
            other, BuiltinByteString
        ), "Trying to le two non-builtin-bytestrings"
        return BuiltinBool(self.value <= other.value)

    def __lt__(self, other):
        assert isinstance(
            other, BuiltinByteString
        ), "Trying to lt two non-builtin-bytestrings"
        return BuiltinBool(self.value < other.value)

    def __getitem__(self, item):
        if isinstance(item, BuiltinInteger):
            assert 0 <= item.value <= len(self.value), "Out of bounds"
            return BuiltinInteger(self.value[item.value])
        raise NotImplementedError()

    def decode(self, *args):
        return BuiltinString(self.value.decode("utf8"))


_HASKELL_ESCAPES = {
    **{chr(i): f"\\^{chr(i + 64)}" for i in range(0x20)},
    "\a": "\\a",
    "\b": "\\b",
    "\f": "\\f",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
    "\v": "\\v",
    "\x7f": "\\DEL",
    "\\": "\\\\",
    '"': '\\"',
}


@dataclass(frozen=True)
class BuiltinString(Constant):
    value: str

    def typestring(self, dialect=UPLCDialect.Plutus):
        return "string"

    def valuestring(self, dialect=UPLCDialect.Plutus):
        # Haskell string literal syntax (as parsed by the reference implementation)
        # non-ASCII characters are printed as is
        escaped = "".join(_HASKELL_ESCAPES.get(c, c) for c in self.value)
        return f'"{escaped}"'

    def ex_mem(self) -> int:
        return len(self.value)

    def __add__(self, other):
        assert isinstance(other, BuiltinString), "Can only add two bytestrings"
        return BuiltinString(self.value + other.value)

    def __eq__(self, other):
        assert isinstance(
            other, BuiltinString
        ), "Can only compare two bytestrings for equality"
        return BuiltinBool(self.value == other.value)

    def encode(self, *args):
        return BuiltinByteString(self.value.encode())


@dataclass(frozen=True)
class BuiltinBLS12381G1Element(Constant):
    value: BlstP1Element

    def typestring(self, dialect=UPLCDialect.Plutus):
        return "bls12_381_G1_element"

    def valuestring(self, dialect=UPLCDialect.Plutus):
        return f"0x{self.value.compress().hex()}"

    def __getstate__(self):
        return self.value.compress()

    def __setstate__(self, state):
        object.__setattr__(self, "value", BlstP1Element.uncompress(state))

    def ex_mem(self) -> int:
        # based on https://github.com/IntersectMBO/plutus/blob/2ccdd22919e930b5b12d19ad8a934aa586734554/plutus-core/plutus-core/src/PlutusCore/Evaluation/Machine/ExMemoryUsage.hs#L333
        return 18


@dataclass(frozen=True)
class BuiltinBLS12381G2Element(Constant):
    value: BlstP2Element

    def typestring(self, dialect=UPLCDialect.Plutus):
        return "bls12_381_G2_element"

    def valuestring(self, dialect=UPLCDialect.Plutus):
        return f"0x{self.value.compress().hex()}"

    def ex_mem(self) -> int:
        return 36


@dataclass(frozen=True)
class BuiltinBLS12381Mlresult(Constant):
    value: BlstFP12Element

    def typestring(self, dialect=UPLCDialect.Plutus):
        return "bls12_381_mlresult"

    def valuestring(self, dialect=UPLCDialect.Plutus):
        return "<opaque>"

    def ex_mem(self) -> int:
        return 72


# Invariants of the builtin value type (see PlutusCore/Value.hs)
VALUE_MAX_KEY_LEN = 32
VALUE_QUANTITY_MIN = -(2**127)
VALUE_QUANTITY_MAX = 2**127 - 1


def _check_value_key(key: bytes, ctx: str) -> bytes:
    if len(key) > VALUE_MAX_KEY_LEN:
        raise ValueError(f"{ctx}: invalid key: {key.hex()}")
    return key


def _check_value_quantity(q: int, ctx: str) -> int:
    if not VALUE_QUANTITY_MIN <= q <= VALUE_QUANTITY_MAX:
        raise ValueError(f"{ctx}: quantity out of bounds: {q}")
    return q


@dataclass(frozen=True)
class BuiltinValue(Constant):
    """
    Multi-asset value: a map from currency symbol to a map from token name to quantity.
    Stored as a canonical tuple of (currency, ((token, quantity), ...)) pairs, with
    strictly ascending keys, no empty inner maps and no zero quantities.
    Keys are at most 32 bytes and quantities are signed 128-bit integers.
    Construct via build_value (validating) or BuiltinValue.from_dict (normalizing).
    """

    value: tuple = ()

    @classmethod
    def from_dict(cls, d: Dict[bytes, Dict[bytes, int]]) -> "BuiltinValue":
        """Normalizing constructor: drops zero quantities and empty inner maps (upstream `pack`)"""
        entries = []
        for c in sorted(d):
            inner = tuple((t, q) for t, q in sorted(d[c].items()) if q != 0)
            if inner:
                entries.append((c, inner))
        return cls(tuple(entries))

    def as_dict(self) -> Dict[bytes, Dict[bytes, int]]:
        return {c: dict(inner) for c, inner in self.value}

    def typestring(self, dialect=UPLCDialect.Plutus):
        return "value"

    def valuestring(self, dialect=UPLCDialect.Plutus):
        outer = []
        for c, inner in self.value:
            tokens = ", ".join(f"(#{t.hex()}, {q})" for t, q in inner)
            outer.append(f"(#{c.hex()}, [{tokens}])")
        return f"[{', '.join(outer)}]"

    def total_size(self) -> int:
        """Number of (currency, token) pairs (upstream `totalSize`, the ValueTotalSize measure)"""
        return sum(len(inner) for _, inner in self.value)

    def outer_size(self) -> int:
        """Number of currencies (upstream ValueOuterSize measure)"""
        return len(self.value)

    def max_inner_size(self) -> int:
        return max((len(inner) for _, inner in self.value), default=0)

    def outer_depth(self) -> int:
        """upstream ValueOuterDepth measure: floor(log2(outer size)) + 1, and 1 for the empty value"""
        return max(self.outer_size().bit_length(), 1)

    def max_depth(self) -> int:
        """upstream ValueMaxDepth measure: depth of the outer map plus depth of the largest inner map"""
        return self.outer_size().bit_length() + self.max_inner_size().bit_length()

    def has_negative(self) -> bool:
        return any(q < 0 for _, inner in self.value for _, q in inner)

    def ex_mem(self) -> int:
        # upstream: ExMemoryUsage Value = ValueTotalSize
        return self.total_size()


def build_value(entries, ctx: str = "value") -> BuiltinValue:
    """
    Build a value from a list of (currency, [(token, quantity)]) entries, failing unless
    keys are at most 32 bytes, quantities are in the signed 128-bit range and non-zero,
    currencies and tokens (per currency) are strictly ascending and no token list is empty.
    This corresponds to upstream `buildValueWith` (used by the parser, flat decoder and unValueData).
    """
    res = []
    prev_c = None
    for c, inner_entries in entries:
        _check_value_key(c, ctx)
        if prev_c is not None and not prev_c < c:
            raise ValueError(f"{ctx}: currency symbols not strictly ascending")
        prev_c = c
        inner = []
        prev_t = None
        for t, q in inner_entries:
            _check_value_key(t, ctx)
            _check_value_quantity(q, ctx)
            if prev_t is not None and not prev_t < t:
                raise ValueError(f"{ctx}: token names not strictly ascending")
            prev_t = t
            if q == 0:
                raise ValueError(f"{ctx}: zero quantity")
            inner.append((t, q))
        if not inner:
            raise ValueError(f"{ctx}: empty inner map")
        res.append((c, tuple(inner)))
    return BuiltinValue(tuple(res))


@dataclass(frozen=True)
class BuiltinPair(Constant):
    l_value: Constant
    r_value: Constant

    def typestring(self, dialect=UPLCDialect.Plutus):
        if dialect == UPLCDialect.LegacyAiken:
            return f"pair<{self.l_value.typestring(dialect=dialect)}, {self.r_value.typestring(dialect=dialect)}>"
        return f"(pair {self.l_value.typestring(dialect=dialect)} {self.r_value.typestring(dialect=dialect)})"

    def valuestring(self, dialect=UPLCDialect.Plutus):
        if dialect == UPLCDialect.LegacyAiken:
            return f"[{self.l_value.valuestring(dialect=dialect)}, {self.r_value.valuestring(dialect=dialect)}]"
        return f"({self.l_value.valuestring(dialect=dialect)}, {self.r_value.valuestring(dialect=dialect)})"

    def ex_mem(self) -> int:
        # the reference implementation never costs pairs by size and sets this to maxBound
        return 2**63 - 1

    def __getitem__(self, item):
        if isinstance(item, int):
            if item == 0:
                return self.l_value
            elif item == 1:
                return self.r_value
        raise ValueError()


@dataclass(frozen=True, init=False)
class BuiltinList(Constant):
    values: List[Constant]
    # dirty hack to handle the type of empty lists
    sample_value: Constant

    def __init__(self, values, sample_value=None):
        object.__setattr__(self, "values", frozenlist(values))
        if not values:
            assert (
                sample_value is not None
            ), "Need to provide a sample value for empty lists to infer the type"
            object.__setattr__(self, "sample_value", sample_value)
        else:
            object.__setattr__(self, "sample_value", values[0])

    def typestring(self, dialect=UPLCDialect.Plutus):
        if dialect == UPLCDialect.LegacyAiken:
            return f"list<{self.sample_value.typestring(dialect=dialect)}>"
        return f"(list {self.sample_value.typestring(dialect=dialect)})"

    def valuestring(self, dialect=UPLCDialect.Plutus):
        return f"[{', '.join(v.valuestring(dialect=dialect) for v in self.values)}]"

    def ex_mem(self) -> int:
        # lists are costed by their length
        return len(self.values)

    def __add__(self, other):
        assert isinstance(other, BuiltinList), "Can only append two lists"
        assert (
            other.typestring() == self.typestring()
        ), f"Expected {self.typestring()} but got {other.typestring()}"
        return BuiltinList(self.values + other.values)

    def __eq__(self, other):
        assert isinstance(other, BuiltinList), "Can only compare two lists"
        return self.values == other.values

    def __getitem__(self, item):
        if isinstance(item, int):
            return self.values[item]
        elif isinstance(item, slice):
            return BuiltinList(self.values[item], self.sample_value)


@dataclass(frozen=True, init=False)
class BuiltinArray(Constant):
    values: List[Constant]
    # the element type, as for BuiltinList
    sample_value: Constant

    def __init__(self, values, sample_value=None):
        object.__setattr__(self, "values", frozenlist(values))
        if not values:
            assert (
                sample_value is not None
            ), "Need to provide a sample value for empty arrays to infer the type"
            object.__setattr__(self, "sample_value", sample_value)
        else:
            object.__setattr__(self, "sample_value", values[0])

    def typestring(self, dialect=UPLCDialect.Plutus):
        if dialect == UPLCDialect.LegacyAiken:
            return f"array<{self.sample_value.typestring(dialect=dialect)}>"
        return f"(array {self.sample_value.typestring(dialect=dialect)})"

    def valuestring(self, dialect=UPLCDialect.Plutus):
        return f"[{', '.join(v.valuestring(dialect=dialect) for v in self.values)}]"

    def ex_mem(self) -> int:
        # upstream: the memory usage of an array is its length
        return len(self.values)

    def __eq__(self, other):
        assert isinstance(other, BuiltinArray), "Can only compare two arrays"
        return (
            self.values == other.values
            and self.sample_value.typestring() == other.sample_value.typestring()
        )


@dataclass(frozen=True)
class PlutusData(Constant):
    def dumps(self, dialect=UPLCDialect.Plutus):
        internal_string = self.valuestring(dialect=dialect)
        if dialect == UPLCDialect.Plutus:
            internal_string = f"({internal_string})"
        return f"(con data {internal_string})"

    def valuestring(self, dialect=UPLCDialect.Plutus) -> str:
        if dialect == UPLCDialect.LegacyAiken:
            return f"#{plutus_cbor_dumps(self).hex()}"
        return f"{self.plutus_valuestring()}"

    def plutus_valuestring(self):
        raise NotImplementedError

    def typestring(self, dialect=UPLCDialect.Plutus):
        return "data"

    def to_cbor(self) -> Any:
        """Returns a CBOR encodable representation of this object"""
        raise NotImplementedError

    def to_json(self) -> dict:
        """Returns a JSON encodable representation of this object"""
        raise NotImplementedError

    def ex_mem(self) -> int:
        return 4 + self.d_ex_mem()

    def d_ex_mem(self) -> int:
        """Ex-Mem without the constant 4 cost for deconstruction"""
        raise NotImplementedError()


@dataclass(frozen=True)
class PlutusAtomic(PlutusData):
    value: Any

    def to_cbor(self):
        return self


@dataclass(frozen=True, eq=True)
class PlutusInteger(PlutusAtomic):
    value: int

    def to_json(self):
        return {"int": self.value}

    def plutus_valuestring(self):
        return f"I {self.value}"

    def d_ex_mem(self) -> int:
        return BuiltinInteger(self.value).ex_mem()


@dataclass(frozen=True, eq=True)
class PlutusByteString(PlutusAtomic):
    value: bytes

    def to_json(self):
        return {"bytes": self.value.hex()}

    def plutus_valuestring(self):
        return f"B #{self.value.hex()}"

    def d_ex_mem(self) -> int:
        return BuiltinByteString(self.value).ex_mem()


@dataclass(frozen=True, eq=True)
class PlutusList(PlutusData):
    value: Union[List[PlutusData], frozenlist]

    def __post_init__(self):
        object.__setattr__(self, "value", frozenlist(self.value))

    def to_cbor(self):
        return frozenlist([d.to_cbor() for d in self.value])

    def to_json(self):
        return {"list": [v.to_json() for v in self.value]}

    def plutus_valuestring(self):
        return f"List [{', '.join(x.plutus_valuestring() for x in self.value)}]"

    def d_ex_mem(self) -> int:
        return sum(v.ex_mem() for v in self.value)


class MapPairs:
    """
    Immutable ordered list of key-value pairs with a read-only dict-like interface.
    Unlike a dict, duplicate keys are kept and equality depends on the order.
    Lookups by key return the value of the first matching pair.
    """

    __slots__ = ("_pairs",)

    def __init__(self, pairs=()):
        if isinstance(pairs, MapPairs):
            pairs = pairs._pairs
        elif hasattr(pairs, "items"):
            pairs = pairs.items()
        object.__setattr__(self, "_pairs", tuple((k, v) for k, v in pairs))

    def __setattr__(self, key, value):
        raise AttributeError("MapPairs is immutable")

    def items(self):
        return self._pairs

    def keys(self):
        return tuple(k for k, _ in self._pairs)

    def values(self):
        return tuple(v for _, v in self._pairs)

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(self._pairs)

    def __contains__(self, key):
        return any(k == key for k, _ in self._pairs)

    def __getitem__(self, key):
        for k, v in self._pairs:
            if k == key:
                return v
        raise KeyError(key)

    def get(self, key, default=None):
        for k, v in self._pairs:
            if k == key:
                return v
        return default

    def __eq__(self, other):
        if isinstance(other, MapPairs):
            return self._pairs == other._pairs
        if hasattr(other, "items"):
            return self._pairs == MapPairs(other)._pairs
        return NotImplemented

    def __hash__(self):
        return hash(self._pairs)

    def __repr__(self):
        return f"MapPairs({list(self._pairs)!r})"


@dataclass(frozen=True, eq=True)
class PlutusMap(PlutusData):
    """
    A Data map: an ordered list of key-value pairs, which may contain duplicate keys
    (as in the reference implementation). Accepts a dict or an iterable of pairs.
    """

    value: "MapPairs"

    def __post_init__(self):
        object.__setattr__(self, "value", MapPairs(self.value))

    def to_cbor(self):
        return self.value

    def to_json(self):
        return {
            "map": [{"k": k.to_json(), "v": v.to_json()} for k, v in self.value.items()]
        }

    def plutus_valuestring(self):
        recursive_val_strings = (
            f"({x.plutus_valuestring()}, {y.plutus_valuestring()})"
            for x, y in self.value.items()
        )
        return f"Map [{', '.join(recursive_val_strings)}]"

    def d_ex_mem(self) -> int:
        return sum(v.ex_mem() + k.ex_mem() for k, v in self.value.items())


@dataclass(frozen=True, eq=True)
class PlutusConstr(PlutusData):
    constructor: int
    fields: Union[List[PlutusData], frozenlist]

    def __post_init__(self):
        object.__setattr__(self, "fields", frozenlist(self.fields))

    def to_cbor(self):
        if self.fields:
            fields = IndefiniteList([f.to_cbor() for f in self.fields])
        else:
            fields = []
        if 0 <= self.constructor < 7:
            return cbor2.CBORTag(self.constructor + 121, fields)
        elif 7 <= self.constructor < 128:
            return cbor2.CBORTag((self.constructor - 7) + 1280, fields)
        else:
            return cbor2.CBORTag(102, [self.constructor, fields])

    def to_json(self):
        return {
            "constructor": self.constructor,
            "fields": [v.to_json() for v in self.fields],
        }

    def plutus_valuestring(self):
        return f"Constr {self.constructor} [{', '.join(x.plutus_valuestring() for x in self.fields)}]"

    def d_ex_mem(self) -> int:
        return sum(v.ex_mem() for v in self.fields)


class IndefiniteList(UserList):
    """A list that is CBOR encoded with indefinite length (like pycardano.IndefiniteList)"""


def _int_to_bytes(x: int):
    return x.to_bytes((x.bit_length() + 7) // 8, byteorder="big")


def default_encoder(encoder: cbor2.CBOREncoder, value: Union[PlutusData, UserList]):
    """A fallback function that encodes PlutusData objects"""
    if isinstance(value, UserList):
        # Currently, cbor2 doesn't support indefinite list, therefore we need special
        # handling here to explicitly write header (b'\x9f'), each body item, and footer (b'\xff') to
        # the output bytestring.
        encoder.write(b"\x9f")
        for item in value:
            encoder.encode(item)
        encoder.write(b"\xff")
        return
    if isinstance(value, MapPairs):
        # definite length map, keeping duplicate keys and the order
        encoder.encode_length(5, len(value))
        for k, v in value.items():
            encoder.encode(k)
            encoder.encode(v)
        return
    if isinstance(value, frozendict.frozendict):
        encoder.encode(dict(value))
        return
    if isinstance(value, frozenlist):
        encoder.encode(list(value))
        return
    if not isinstance(value, PlutusData):
        raise NotImplementedError(f"Can not encode type {type(value)}")
    value = value.to_cbor()
    if isinstance(value, PlutusByteString):
        # the encoder can not handle indefinite length arrays, but the plutus standard
        # requires encoding bytes as indefinite byte sequence where each chunk is at most 64 bytes long
        byts = value.value
    elif isinstance(value, PlutusInteger):
        if -(2**64) <= value.value <= 2**64 - 1:
            encoder.encode(value.value)
            return
        if value.value >= 0:
            byts = _int_to_bytes(value.value)
            encoder.write(b"\xc2")
        else:
            byts = _int_to_bytes(-value.value - 1)
            encoder.write(b"\xc3")
    else:
        encoder.encode(value)
        return
    if len(byts) <= 64:
        encoder.encode(byts)
        return
    encoder.write(b"\x5f")
    max_chunk_len = 64
    n = len(byts)
    pos = 0
    while pos < n:
        n_chunk = min(n - pos, max_chunk_len)
        chunk = byts[pos : pos + n_chunk]
        encoder.encode(chunk)
        pos += n_chunk
    encoder.write(b"\xff")


def _cbor_head(major: int, n: int) -> bytes:
    """CBOR initial byte(s) with the shortest encoding of the argument"""
    if n < 24:
        return bytes([(major << 5) | n])
    for info, size in ((24, 1), (25, 2), (26, 4), (27, 8)):
        if n < 1 << (8 * size):
            return bytes([(major << 5) | info]) + n.to_bytes(size, "big")
    raise ValueError(f"CBOR argument too large: {n}")


def _cbor_bytes(b: bytes) -> bytes:
    # bytestrings longer than 64 bytes are split into 64 byte chunks (see encodeBs)
    if len(b) <= 64:
        return _cbor_head(2, len(b)) + b
    chunks = (b[i : i + 64] for i in range(0, len(b), 64))
    return b"\x5f" + b"".join(_cbor_head(2, len(c)) + c for c in chunks) + b"\xff"


def _cbor_integer(i: int) -> bytes:
    if 0 <= i < 2**64:
        return _cbor_head(0, i)
    if -(2**64) <= i < 0:
        return _cbor_head(1, -1 - i)
    if i > 0:
        return b"\xc2" + _cbor_bytes(_int_to_bytes(i))
    return b"\xc3" + _cbor_bytes(_int_to_bytes(-1 - i))


def _cbor_data_list(items) -> bytes:
    # lists are encoded with indefinite length unless empty (Serialise [a] in cborg)
    if not items:
        return b"\x80"
    return b"\x9f" + b"".join(_cbor_data(d) for d in items) + b"\xff"


def _cbor_data(d: "PlutusData") -> bytes:
    """CBOR encoding of Data, as encodeData in PlutusCore/Data.hs"""
    if isinstance(d, PlutusInteger):
        return _cbor_integer(d.value)
    if isinstance(d, PlutusByteString):
        return _cbor_bytes(d.value)
    if isinstance(d, PlutusList):
        return _cbor_data_list(d.value)
    if isinstance(d, PlutusMap):
        return _cbor_head(5, len(d.value)) + b"".join(
            _cbor_data(k) + _cbor_data(v) for k, v in d.value.items()
        )
    if isinstance(d, PlutusConstr):
        c = d.constructor
        if 0 <= c < 7:
            return _cbor_head(6, 121 + c) + _cbor_data_list(d.fields)
        if 7 <= c < 128:
            return _cbor_head(6, 1280 + c - 7) + _cbor_data_list(d.fields)
        return (
            _cbor_head(6, 102)
            + _cbor_head(4, 2)
            + _cbor_integer(c)
            + _cbor_data_list(d.fields)
        )
    raise NotImplementedError(f"Can not CBOR encode {type(d)}")


def plutus_cbor_dumps(x: "PlutusData") -> bytes:
    """CBOR encoding of Data (independent of the cbor2 version)"""
    return _cbor_data(x)


def data_from_cbortag(cbor) -> PlutusData:
    if isinstance(cbor, cbor2.CBORTag):
        if 121 <= cbor.tag <= 121 + 6:
            constructor = cbor.tag - 121
            fields = cbor.value
        elif 1280 <= cbor.tag <= 1280 + (127 - 7):
            constructor = cbor.tag - 1280 + 7
            fields = cbor.value
        elif cbor.tag == 102:
            constructor, fields = cbor.value
        else:
            raise ValueError(f"Invalid cbor with tag {cbor.tag}")
        fields = frozenlist(list(map(data_from_cbortag, fields)))
        return PlutusConstr(constructor, fields)
    if isinstance(cbor, int):
        return PlutusInteger(cbor)
    if isinstance(cbor, bytes):
        return PlutusByteString(cbor)
    # cbor2 decodes lists in map keys to tuples and nested maps in map keys to FrozenDict
    if isinstance(cbor, (list, tuple, UserList)):
        entries = frozenlist(list(map(data_from_cbortag, cbor)))
        return PlutusList(entries)
    if isinstance(cbor, collections.abc.Mapping):
        return PlutusMap(
            [(data_from_cbortag(k), data_from_cbortag(v)) for k, v in cbor.items()]
        )
    raise NotImplementedError(f"Unknown cbor type notation in {cbor}")


class _DataCborDecoder:
    """
    Decodes CBOR encoded Data, keeping duplicate map keys.
    In strict mode exactly like decodeData in PlutusCore/Data.hs (64 byte limit on bytestring
    chunks, only Data types). Otherwise longer bytestring chunks and booleans (as integers 0/1)
    are accepted, which is convenient for data produced by other tools.
    """

    def __init__(self, b: bytes, strict: bool):
        self.b = b
        self.pos = 0
        self.strict = strict

    def byte(self) -> int:
        if self.pos >= len(self.b):
            raise ValueError("Unexpected end of CBOR input")
        x = self.b[self.pos]
        self.pos += 1
        return x

    def head(self):
        """Returns (major type, argument); argument is None for indefinite length"""
        ib = self.byte()
        major, info = ib >> 5, ib & 0x1F
        if info < 24:
            return major, info
        if info <= 27:
            n = 1 << (info - 24)
            if self.pos + n > len(self.b):
                raise ValueError("Unexpected end of CBOR input")
            arg = int.from_bytes(self.b[self.pos : self.pos + n], "big")
            self.pos += n
            return major, arg
        if info == 31 and major in (2, 3, 4, 5, 7):
            return major, None
        raise ValueError(f"Invalid CBOR initial byte {ib:#x}")

    def peek_break(self) -> bool:
        if self.pos < len(self.b) and self.b[self.pos] == 0xFF:
            self.pos += 1
            return True
        return False

    def chunk(self, n: int) -> bytes:
        """The payload of a definite length bytestring whose head (length n) was read"""
        if self.strict and n > 64:
            raise ValueError("ByteString exceeds 64 bytes")
        if self.pos + n > len(self.b):
            raise ValueError("Unexpected end of CBOR input")
        res = self.b[self.pos : self.pos + n]
        self.pos += n
        return res

    def bytestring(self, n) -> bytes:
        """A bytestring whose head (length n, None if indefinite) was read"""
        if n is not None:
            return self.chunk(n)
        chunks = []
        while not self.peek_break():
            major, cn = self.head()
            if major != 2 or cn is None:
                raise ValueError("Expected a definite length bytestring chunk")
            chunks.append(self.chunk(cn))
        return b"".join(chunks)

    def sequence(self, n, item):
        res = []
        if n is None:
            while not self.peek_break():
                res.append(item())
        else:
            for _ in range(n):
                res.append(item())
        return res

    def data(self) -> PlutusData:
        major, n = self.head()
        if major == 0:
            return PlutusInteger(n)
        if major == 1:
            return PlutusInteger(-1 - n)
        if major == 2:
            return PlutusByteString(self.bytestring(n))
        if major == 4:
            return PlutusList(frozenlist(self.sequence(n, self.data)))
        if major == 5:
            return PlutusMap(self.sequence(n, lambda: (self.data(), self.data())))
        if major == 6:
            if n in (2, 3):
                bmajor, bn = self.head()
                if bmajor != 2:
                    raise ValueError("Bignum must contain a byte string")
                i = int.from_bytes(self.bytestring(bn), "big")
                return PlutusInteger(i if n == 2 else -1 - i)
            if n == 102:
                ln_major, ln = self.head()
                if ln_major != 4:
                    raise ValueError("Expected a list in constructor encoding")
                i_major, i = self.head()
                if i_major != 0 or i is None:
                    raise ValueError("Expected an unsigned integer constructor tag")
                fields = self.list_of_data()
                if ln is None:
                    if not self.peek_break():
                        raise ValueError("Expected exactly two elements")
                elif ln != 2:
                    raise ValueError("Expected exactly two elements")
                return PlutusConstr(i, fields)
            if 121 <= n < 128:
                return PlutusConstr(n - 121, self.list_of_data())
            if 1280 <= n < 1401:
                return PlutusConstr(n - 1280 + 7, self.list_of_data())
            raise ValueError(f"Unrecognized tag {n}")
        if major == 7 and n in (20, 21) and not self.strict:
            # CBOR false / true
            return PlutusInteger(n - 20)
        raise ValueError(f"Unrecognized CBOR major type {major}")

    def list_of_data(self):
        major, n = self.head()
        if major != 4:
            raise ValueError("Expected a list")
        return frozenlist(self.sequence(n, self.data))


def data_from_cbor(cbor: bytes, strict: bool = False) -> PlutusData:
    """
    Decodes CBOR encoded Data.
    :param strict: decode exactly like the reference implementation (used for data in scripts),
        otherwise also accept bytestring chunks longer than 64 bytes and booleans (as 0/1)
    """
    decoder = _DataCborDecoder(cbor, strict)
    res = decoder.data()
    if decoder.pos != len(cbor):
        raise ValueError("Trailing bytes after CBOR encoded data")
    return res


def data_from_json_dict(d: dict) -> PlutusData:
    if not isinstance(d, dict):
        raise ValueError("Expected a dictionary")
    if "constructor" in d:
        assert isinstance(
            d["constructor"], int
        ), "Expected integer in 'constructor' field"
        assert isinstance(d["fields"], list), "Expected a list in 'fields' field"
        fields = frozenlist([data_from_json_dict(f) for f in d["fields"]])
        return PlutusConstr(d["constructor"], fields)
    if "int" in d:
        assert (
            isinstance(d["int"], int) and round(d["int"]) == d["int"]
        ), "Expected integer in 'int' field"
        return PlutusInteger(d["int"])
    if "bytes" in d:
        assert isinstance(d["bytes"], str), "Expected bytes in 'bytes' field"
        try:
            return PlutusByteString(bytes.fromhex(d["bytes"]))
        except ValueError as e:
            raise ValueError("Invalid hex string in 'bytes' field") from e
    if "list" in d:
        assert isinstance(d["list"], list), "Expected a list in 'list' field"
        entries = frozenlist(list(map(data_from_json_dict, d["list"])))
        return PlutusList(entries)
    if "map" in d:
        assert isinstance(
            d["map"], list
        ), "Expected a list in 'map' field (entries are dicts with field 'k' and 'v')"
        return PlutusMap(
            [
                (data_from_json_dict(m["k"]), data_from_json_dict(m["v"]))
                for m in d["map"]
            ]
        )
    raise NotImplementedError(f"Unknown JSON notation in {d}")


def data_from_json(json_string: str) -> PlutusData:
    try:
        raw_datum = json.loads(json_string)
        return data_from_json_dict(raw_datum)
    except json.JSONDecodeError as e:
        raise ValueError("Invalid JSON") from e
    except KeyError as e:
        raise ValueError(f"Invalid PlutusData JSON, expected key {e}") from e
    except Exception as e:
        raise ValueError(f"Invalid PlutusData JSON, {e}") from e


def plutus_json_dumps(x: PlutusData):
    return json.dumps(x.to_json())


class ConstantType(Enum):
    integer = auto()
    bytestring = auto()
    string = auto()
    unit = auto()
    bool = auto()
    pair = auto()
    list = auto()
    data = auto()


# As found in https://plutonomicon.github.io/plutonomicon/builtin-functions
# NOTE it is crucial that the values matches table C.3 in the plutus core spec
# https://ci.iog.io/build/1230997/download/1/plutus-core-specification.pdf
class BuiltInFun(Enum):
    # Integers
    AddInteger = 0
    SubtractInteger = 1
    MultiplyInteger = 2
    DivideInteger = 3
    QuotientInteger = 4
    RemainderInteger = 5
    ModInteger = 6
    EqualsInteger = 7
    LessThanInteger = 8
    LessThanEqualsInteger = 9
    # Bytestrings
    AppendByteString = 10
    ConsByteString = 11
    SliceByteString = 12
    LengthOfByteString = 13
    IndexByteString = 14
    EqualsByteString = 15
    LessThanByteString = 16
    LessThanEqualsByteString = 17
    # Cryptography and hashes
    Sha2_256 = 18
    Sha3_256 = 19
    Blake2b_256 = 20
    # Keccak_256 = 71
    # Blake2b_224 = 72
    VerifyEd25519Signature = 21  # formerly verifySignature
    VerifyEcdsaSecp256k1Signature = 52
    VerifySchnorrSecp256k1Signature = 53
    # Strings
    AppendString = 22
    EqualsString = 23
    EncodeUtf8 = 24
    DecodeUtf8 = 25
    # Bool
    IfThenElse = 26
    # Unit
    ChooseUnit = 27
    # Tracing
    Trace = 28
    # Pairs
    FstPair = 29
    SndPair = 30
    # Lists
    ChooseList = 31
    MkCons = 32
    HeadList = 33
    TailList = 34
    NullList = 35
    # Data
    ChooseData = 36
    ConstrData = 37
    MapData = 38
    ListData = 39
    IData = 40
    BData = 41
    UnConstrData = 42
    UnMapData = 43
    UnListData = 44
    UnIData = 45
    UnBData = 46
    EqualsData = 47
    SerialiseData = 51
    # Misc monomorphized constructors
    MkPairData = 48
    MkNilData = 49
    MkNilPairData = 50
    # BLS Builtins
    Bls12_381_G1_Add = 54
    Bls12_381_G1_Neg = 55
    Bls12_381_G1_ScalarMul = 56
    Bls12_381_G1_Equal = 57
    Bls12_381_G1_Compress = 58
    Bls12_381_G1_Uncompress = 59
    Bls12_381_G1_HashToGroup = 60
    Bls12_381_G2_Add = 61
    Bls12_381_G2_Neg = 62
    Bls12_381_G2_ScalarMul = 63
    Bls12_381_G2_Equal = 64
    Bls12_381_G2_Compress = 65
    Bls12_381_G2_Uncompress = 66
    Bls12_381_G2_HashToGroup = 67
    Bls12_381_MillerLoop = 68
    Bls12_381_MulMlResult = 69
    Bls12_381_FinalVerify = 70
    Keccak_256 = 71
    Blake2b_224 = 72
    IntegerToByteString = 73
    ByteStringToInteger = 74
    AndByteString = 75
    OrByteString = 76
    XorByteString = 77
    ComplementByteString = 78
    ReadBit = 79
    WriteBits = 80
    ReplicateByte = 81
    ShiftByteString = 82
    RotateByteString = 83
    CountSetBits = 84
    FindFirstSetBit = 85
    Ripemd_160 = 86
    # Batch 6
    ExpModInteger = 87
    DropList = 88
    # Arrays
    LengthOfArray = 89
    ListToArray = 90
    IndexArray = 91
    # BLS12_381 multi scalar multiplication
    Bls12_381_G1_MultiScalarMul = 92
    Bls12_381_G2_MultiScalarMul = 93
    # Values
    InsertCoin = 94
    LookupCoin = 95
    UnionValue = 96
    ValueContains = 97
    ValueData = 98
    UnValueData = 99
    ScaleValue = 100
    # Batch 7
    MultiIndexArray = 101
    Policies = 102
    AssetCount = 103
    KeepPolicies = 104
    DropPolicies = 105


# Builtin names (as printed by the reference implementation) that differ from
# lower-casing the first letter of the BuiltInFun member name
_BUILTIN_NAME_OVERRIDES = {
    BuiltInFun.Bls12_381_G1_Add: "bls12_381_G1_add",
    BuiltInFun.Bls12_381_G1_Neg: "bls12_381_G1_neg",
    BuiltInFun.Bls12_381_G1_ScalarMul: "bls12_381_G1_scalarMul",
    BuiltInFun.Bls12_381_G1_Equal: "bls12_381_G1_equal",
    BuiltInFun.Bls12_381_G1_Compress: "bls12_381_G1_compress",
    BuiltInFun.Bls12_381_G1_Uncompress: "bls12_381_G1_uncompress",
    BuiltInFun.Bls12_381_G1_HashToGroup: "bls12_381_G1_hashToGroup",
    BuiltInFun.Bls12_381_G2_Add: "bls12_381_G2_add",
    BuiltInFun.Bls12_381_G2_Neg: "bls12_381_G2_neg",
    BuiltInFun.Bls12_381_G2_ScalarMul: "bls12_381_G2_scalarMul",
    BuiltInFun.Bls12_381_G2_Equal: "bls12_381_G2_equal",
    BuiltInFun.Bls12_381_G2_Compress: "bls12_381_G2_compress",
    BuiltInFun.Bls12_381_G2_Uncompress: "bls12_381_G2_uncompress",
    BuiltInFun.Bls12_381_G2_HashToGroup: "bls12_381_G2_hashToGroup",
    BuiltInFun.Bls12_381_MillerLoop: "bls12_381_millerLoop",
    BuiltInFun.Bls12_381_MulMlResult: "bls12_381_mulMlResult",
    BuiltInFun.Bls12_381_FinalVerify: "bls12_381_finalVerify",
    BuiltInFun.Bls12_381_G1_MultiScalarMul: "bls12_381_G1_multiScalarMul",
    BuiltInFun.Bls12_381_G2_MultiScalarMul: "bls12_381_G2_multiScalarMul",
}


def builtin_name(builtin: BuiltInFun) -> str:
    """The name of the builtin in the textual representation"""
    if builtin in _BUILTIN_NAME_OVERRIDES:
        return _BUILTIN_NAME_OVERRIDES[builtin]
    return builtin.name[0].lower() + builtin.name[1:]


def typechecked(*typs):
    def typecheck_decorator(fun):
        if len(typs) == 1:

            def wrapped_fun(a1):
                for i, (arg, typ) in enumerate(zip([a1], typs)):
                    assert isinstance(
                        arg, typ
                    ), f"Argument {i} has invalid type, expected type {typ} got {type(arg)} ({arg})"
                return fun(a1)

        elif len(typs) == 2:

            def wrapped_fun(a1, a2):
                for i, (arg, typ) in enumerate(zip([a1, a2], typs)):
                    assert isinstance(
                        arg, typ
                    ), f"Argument {i} has invalid type, expected type {typ} got {type(arg)} ({arg})"
                return fun(a1, a2)

        elif len(typs) == 3:

            def wrapped_fun(a1, a2, a3):
                for i, (arg, typ) in enumerate(zip([a1, a2, a3], typs)):
                    assert isinstance(
                        arg, typ
                    ), f"Argument {i} has invalid type, expected type {typ} got {type(arg)} ({arg})"
                return fun(a1, a2, a3)

        elif len(typs) == 4:

            def wrapped_fun(a1, a2, a3, a4):
                for i, (arg, typ) in enumerate(zip([a1, a2, a3, a4], typs)):
                    assert isinstance(
                        arg, typ
                    ), f"Argument {i} has invalid type, expected type {typ} got {type(arg)} ({arg})"
                return fun(a1, a2, a3, a4)

        elif len(typs) == 5:

            def wrapped_fun(a1, a2, a3, a4, a5):
                for i, (arg, typ) in enumerate(zip([a1, a2, a3, a4, a5], typs)):
                    assert isinstance(
                        arg, typ
                    ), f"Argument {i} has invalid type, expected type {typ} got {type(arg)} ({arg})"
                return fun(a1, a2, a3, a4, a5)

        elif len(typs) == 6:

            def wrapped_fun(a1, a2, a3, a4, a5, a6):
                for i, (arg, typ) in enumerate(zip([a1, a2, a3, a4, a5, a6], typs)):
                    assert isinstance(
                        arg, typ
                    ), f"Argument {i} has invalid type, expected type {typ} got {type(arg)} ({arg})"
                return fun(a1, a2, a3, a4, a5, a6)

        else:
            raise NotImplementedError("Too many arguments")
        return wrapped_fun

    return typecheck_decorator


@typechecked(BuiltinBool, AST, AST)
def _IfThenElse(i, t, e):
    return t if i.value else e


@typechecked(PlutusData, AST, AST, AST, AST, AST)
def _ChooseData(d, v, w, x, y, z):
    if isinstance(d, PlutusConstr):
        return v
    if isinstance(d, PlutusMap):
        return w
    if isinstance(d, PlutusList):
        return x
    if isinstance(d, PlutusInteger):
        return y
    if isinstance(d, PlutusByteString):
        return z


@typechecked(BuiltinByteString, BuiltinByteString, BuiltinByteString)
def verify_ed25519(pk: BuiltinByteString, m: BuiltinByteString, s: BuiltinByteString):
    assert len(pk.value) == 32, "Ed25519S PublicKey should be 32 bytes"
    assert len(s.value) == 64, "Ed25519S Signature should be 64 bytes"
    try:
        nacl.bindings.crypto_sign_open(s.value + m.value, pk.value)
        return BuiltinBool(True)
    except nacl.exceptions.BadSignatureError:
        return BuiltinBool(False)


@typechecked(BuiltinByteString, BuiltinByteString, BuiltinByteString)
def verify_ecdsa_secp256k1(
    pk: BuiltinByteString, m: BuiltinByteString, s: BuiltinByteString
):
    # TODO length checks
    if pysecp256k1 is None:
        _LOGGER.error("libsecp256k1 is not installed. ECDSA verification will not work")
        raise RuntimeError("ECDSA not supported")
    pubkey = pysecp256k1.ec_pubkey_parse(pk.value)
    sig = pysecp256k1.ecdsa_signature_parse_compact(s.value)
    res = pysecp256k1.ecdsa_verify(sig, pubkey, m.value)
    return BuiltinBool(res)


@typechecked(BuiltinByteString, BuiltinByteString, BuiltinByteString)
def verify_schnorr_secp256k1(
    pk: BuiltinByteString, m: BuiltinByteString, s: BuiltinByteString
):
    # TODO length checks
    if pysecp256k1 is None:
        _LOGGER.error("libsecp256k1 is not installed. ECDSA verification will not work")
        raise RuntimeError("ECDSA not supported")
    if schnorrsig is None:
        _LOGGER.error(
            "libsecp256k1 is installed without schnorr support. Schnorr verification will not work"
        )
        raise RuntimeError("Schnorr not supported")
    pubkey = pysecp256k1.extrakeys.xonly_pubkey_parse(pk.value)
    res = schnorrsig.schnorrsig_verify(s.value, m.value, pubkey)
    return BuiltinBool(res)


def _quot(a, b):
    return a // b if (a * b > BuiltinInteger(0)).value else (a + (-a % b)) // b


@typechecked(BuiltinList)
def _TailList(xs: BuiltinList):
    if xs.values == []:
        raise RuntimeError("Can not tailList on an empty list")
    return xs[1:]


def _MkCons(x, xs):
    assert isinstance(xs, BuiltinList), "Can only cons onto a list"
    assert isinstance(x, xs.sample_value.__class__) or (
        isinstance(x, PlutusData) and (isinstance(xs.sample_value, PlutusData))
    ), "Can only cons elements of the same type"
    return BuiltinList([x]) + xs


def _MapData(x):
    assert isinstance(x, BuiltinList), "Can only map over a list"
    assert (
        isinstance(x.sample_value, BuiltinPair)
        and isinstance(x.sample_value.l_value, PlutusData)
        and isinstance(x.sample_value.r_value, PlutusData)
    ), "mapData expects a list of pairs of data"
    return PlutusMap([(p.l_value, p.r_value) for p in x.values])


def _data_list(x: BuiltinList) -> List["PlutusData"]:
    """The elements of a list of data (the argument type is [Data])"""
    assert isinstance(x.sample_value, PlutusData), "Expected a list of data"
    return x.values


def _int_to_bytestring_endianness(
    endianness: BuiltinBool, width: BuiltinInteger, integer: BuiltinInteger
):
    width = width.value
    if not 0 <= width <= 8192:
        raise RuntimeError(f"Invalid width {width} (0 <= w < 8192)")
    integer = integer.value
    if not 0 <= integer < 256**8192:
        raise RuntimeError(
            f"Too large value to convert {integer} (0 <= integer < 256**8192)"
        )
    if width == 0:
        width = (integer.bit_length() + 7) // 8
    endianness = "big" if endianness.value else "little"
    return BuiltinByteString(integer.to_bytes(width, byteorder=endianness))


def _bytestring_to_int_endianness(
    endianness: BuiltinBool, bytestring: BuiltinByteString
):
    endianness = "big" if endianness.value else "little"
    return BuiltinInteger(int.from_bytes(bytestring.value, byteorder=endianness))


def _map_bytes_trunc(foo, fill):
    # implements the extending/truncating of and/or/xor
    def ext_trunc_logic(switch, x, y):
        x, y = x.value, y.value
        if switch.value:
            res = bytes(foo(xi, yi) for xi, yi in zip_longest(x, y, fillvalue=fill))
        else:
            # perform operation on bytes individually truncated to shorter sequence
            res = bytes(foo(xi, yi) for xi, yi in zip(x, y))
        return BuiltinByteString(res)

    return ext_trunc_logic


def _check_int64(x: BuiltinInteger):
    """Arguments of type Int in the reference implementation must fit into an Int64"""
    if not -(2**63) <= x.value < 2**63:
        raise ValueError(f"Integer argument {x.value} out of Int64 bounds")


def _shift_bytes(raw_data: BuiltinByteString, shift_amount: BuiltinInteger):
    """Shift left (positive amount) or right (negative), filling with zeros, keeping the length"""
    _check_int64(shift_amount)
    n_bits = 8 * len(raw_data.value)
    k = shift_amount.value
    if abs(k) >= n_bits:
        return BuiltinByteString(bytes(len(raw_data.value)))
    x = int.from_bytes(raw_data.value, "big")
    x = (x << k) & ((1 << n_bits) - 1) if k >= 0 else x >> -k
    return BuiltinByteString(x.to_bytes(len(raw_data.value), "big"))


def _rotate_bytes(raw_data: BuiltinByteString, shift_amount: BuiltinInteger):
    """Rotate left (positive amount) or right (negative), keeping the length"""
    _check_int64(shift_amount)
    n_bits = 8 * len(raw_data.value)
    if n_bits == 0:
        return raw_data
    k = shift_amount.value % n_bits
    x = int.from_bytes(raw_data.value, "big")
    x = ((x << k) | (x >> (n_bits - k))) & ((1 << n_bits) - 1)
    return BuiltinByteString(x.to_bytes(len(raw_data.value), "big"))


def _count_set_bits(bytestring: BuiltinByteString):
    return BuiltinInteger(int.from_bytes(bytestring.value, "big").bit_count())


def _find_first_set_bit(bytestring: BuiltinByteString):
    for byte_index, byte in enumerate(reversed(bytestring.value)):
        # Check each bit in the byte
        for bit_index in range(8):
            if byte & (1 << bit_index):
                # Return the position of the first set bit
                return BuiltinInteger(byte_index * 8 + bit_index)
    # If no set bit is found, return -1
    return BuiltinInteger(-1)


def _read_bit(bytestring: BuiltinByteString, pos: BuiltinInteger):
    bits = bitarray.bitarray()
    bits.frombytes(bytestring.value)
    if not 0 <= pos.value < len(bits):
        raise RuntimeError("Invalid index")
    return BuiltinBool(bool(bits[len(bits) - pos.value - 1]))


def _write_bits(bytestring: BuiltinByteString, poss: BuiltinList, val: BuiltinBool):
    bits = bitarray.bitarray()
    bits.frombytes(bytestring.value)
    for i, pos in enumerate(poss.values):
        assert isinstance(pos, BuiltinInteger), "Invalid type of index"
        if not 0 <= pos.value < len(bits):
            raise RuntimeError(f"{i}th index invalid: {pos.value}")
        bits[len(bits) - pos.value - 1] = val.value
    return BuiltinByteString(bits.tobytes())


def _replicate_bytes(length: BuiltinInteger, val: BuiltinInteger):
    if not 0 <= length.value <= 8192:
        raise RuntimeError(
            "Invalid length of requested bytestring (must be between 0 and 8192)"
        )
    if not 0 <= val.value <= 255:
        raise RuntimeError(
            "Invalid byte value to fill into bytestring (must be between 0 and 255)"
        )
    return BuiltinByteString(bytes([val.value] * length.value))


EXP_MOD_BOUND = 1 << 8191


def _exp_mod_integer(b: BuiltinInteger, e: BuiltinInteger, m: BuiltinInteger):
    # see PlutusCore.Crypto.ExpMod.expMod, checks in the same order
    b, e, m = b.value, e.value, m.value
    if not 0 < m < EXP_MOD_BOUND:
        raise RuntimeError(f"expModInteger: invalid modulus {m}")
    if m == 1:
        return BuiltinInteger(0)
    if b == 0 and e < 0:
        raise RuntimeError(f"expModInteger: 0 is not invertible modulo {m}")
    if not all(-EXP_MOD_BOUND <= x < EXP_MOD_BOUND for x in (b, e)):
        raise RuntimeError("expModInteger: out of bounds")
    # python raises a ValueError if b is not invertible modulo m (for e < 0)
    return BuiltinInteger(pow(b, e, m))


def _drop_list(n: BuiltinInteger, xs: BuiltinList):
    return BuiltinList(xs.values[max(n.value, 0) :], xs.sample_value)


INT64_MIN, INT64_MAX = -(1 << 63), (1 << 63) - 1


def _index_array(arr: BuiltinArray, n: BuiltinInteger):
    # the index is unlifted to an Int (int64), which fails for larger values
    if not INT64_MIN <= n.value <= INT64_MAX:
        raise RuntimeError(f"indexArray: index {n.value} does not fit into Int")
    if not 0 <= n.value < len(arr.values):
        raise RuntimeError(f"Array index out of bounds: {n.value}")
    return arr.values[n.value]


MULTI_INDEX_ARRAY_MAX_INDICES = 1024


def _multi_index_array(arr: BuiltinArray, indices: BuiltinList):
    assert isinstance(
        indices.sample_value, BuiltinInteger
    ), "multiIndexArray expects a list of integers"
    if len(indices.values) > MULTI_INDEX_ARRAY_MAX_INDICES:
        raise RuntimeError(
            f"multiIndexArray: too many indices (maximum is {MULTI_INDEX_ARRAY_MAX_INDICES})"
        )
    res = []
    for i in indices.values:
        if not 0 <= i.value < len(arr.values):
            raise RuntimeError(f"multiIndexArray: array index out of bounds: {i.value}")
        res.append(arr.values[i.value])
    return BuiltinList(res, arr.sample_value)


MSM_SCALAR_BOUND = 1 << (64 * 64 - 1)


def _multi_scalar_mul(element_type, zero):
    def multi_scalar_mul(scalars: BuiltinList, points: BuiltinList):
        assert isinstance(
            scalars.sample_value, BuiltinInteger
        ), "multiScalarMul expects a list of integers as scalars"
        assert isinstance(
            points.sample_value, element_type
        ), f"multiScalarMul expects a list of {element_type.__name__} as points"
        for s in scalars.values:
            if not -MSM_SCALAR_BOUND <= s.value < MSM_SCALAR_BOUND:
                raise RuntimeError("Scalar exceeds 512-byte bound for multiScalarMul")
        res = zero()
        # like zip in Haskell, superfluous scalars or points are ignored
        for s, p in zip(scalars.values, points.values):
            res = res + p.value.scalar_mul(s.value)
        return element_type(res)

    return multi_scalar_mul


def _delete_coin(c: bytes, t: bytes, v: BuiltinValue) -> BuiltinValue:
    d = v.as_dict()
    if t in d.get(c, {}):
        del d[c][t]
    return BuiltinValue.from_dict(d)


def _insert_coin(
    c: BuiltinByteString, t: BuiltinByteString, q: BuiltinInteger, v: BuiltinValue
):
    if q.value == 0:
        # no key validation in this case
        return _delete_coin(c.value, t.value, v)
    _check_value_key(c.value, "insertCoin")
    _check_value_key(t.value, "insertCoin")
    _check_value_quantity(q.value, "insertCoin")
    d = v.as_dict()
    d.setdefault(c.value, {})[t.value] = q.value
    return BuiltinValue.from_dict(d)


def _lookup_coin(c: BuiltinByteString, t: BuiltinByteString, v: BuiltinValue):
    return BuiltinInteger(v.as_dict().get(c.value, {}).get(t.value, 0))


def _union_value(a: BuiltinValue, b: BuiltinValue):
    d = a.as_dict()
    for c, inner in b.value:
        d_inner = d.setdefault(c, {})
        for t, q in inner:
            d_inner[t] = _check_value_quantity(d_inner.get(t, 0) + q, "unionValue")
    return BuiltinValue.from_dict(d)


def _value_contains(a: BuiltinValue, b: BuiltinValue):
    if a.has_negative():
        raise ValueError("valueContains: first value contains negative amounts")
    if b.has_negative():
        raise ValueError("valueContains: second value contains negative amounts")
    d = a.as_dict()
    return BuiltinBool(
        all(q <= d.get(c, {}).get(t, 0) for c, inner in b.value for t, q in inner)
    )


VALUE_DATA_MAX_SIZE = 40_000


def _value_data(v: BuiltinValue):
    if v.total_size() > VALUE_DATA_MAX_SIZE:
        raise ValueError(
            f"valueData: maximum input size ({VALUE_DATA_MAX_SIZE}) exceeded"
        )
    return PlutusMap(
        {
            PlutusByteString(c): PlutusMap(
                {PlutusByteString(t): PlutusInteger(q) for t, q in inner}
            )
            for c, inner in v.value
        }
    )


def _un_value_data(d: PlutusData):
    def un_map(x):
        if not isinstance(x, PlutusMap):
            raise ValueError("unValueData: non-Map constructor")
        return x.value.items()

    def un_b(x):
        if not isinstance(x, PlutusByteString):
            raise ValueError("unValueData: non-B constructor")
        return x.value

    def un_i(x):
        if not isinstance(x, PlutusInteger):
            raise ValueError("unValueData: non-I constructor")
        return x.value

    return build_value(
        [
            (un_b(c), [(un_b(t), un_i(q)) for t, q in un_map(inner)])
            for c, inner in un_map(d)
        ],
        "unValueData",
    )


def _scale_value(s: BuiltinInteger, v: BuiltinValue):
    return BuiltinValue.from_dict(
        {
            c: {t: _check_value_quantity(s.value * q, "scaleValue") for t, q in inner}
            for c, inner in v.value
        }
    )


POLICY_FILTER_MAX_IDS = 256


def _policy_ids(ps: BuiltinList, name: str):
    assert isinstance(
        ps.sample_value, BuiltinByteString
    ), f"{name}: expected a list of bytestrings"
    if len(ps.values) > POLICY_FILTER_MAX_IDS:
        raise ValueError(
            f"{name}: maximum number of policy ids ({POLICY_FILTER_MAX_IDS}) exceeded"
        )
    return {p.value for p in ps.values}


def _keep_policies(ps: BuiltinList, v: BuiltinValue):
    keep = _policy_ids(ps, "keepPolicies")
    return BuiltinValue(tuple((c, inner) for c, inner in v.value if c in keep))


def _drop_policies(ps: BuiltinList, v: BuiltinValue):
    drop = _policy_ids(ps, "dropPolicies")
    return BuiltinValue(tuple((c, inner) for c, inner in v.value if c not in drop))


def data_node_count(d: PlutusData) -> int:
    """upstream DataNodeCount measure: the number of nodes in a Data object"""
    if isinstance(d, PlutusConstr):
        return 1 + sum(data_node_count(f) for f in d.fields)
    if isinstance(d, PlutusList):
        return 1 + sum(data_node_count(f) for f in d.value)
    if isinstance(d, PlutusMap):
        return 1 + sum(
            data_node_count(k) + data_node_count(x) for k, x in d.value.items()
        )
    assert isinstance(d, (PlutusInteger, PlutusByteString)), f"Unexpected data {d}"
    return 1


two_ints = typechecked(BuiltinInteger, BuiltinInteger)
two_bytestrings = typechecked(BuiltinByteString, BuiltinByteString)
two_strings = typechecked(BuiltinString, BuiltinString)
single_bytestring = typechecked(BuiltinByteString)
single_data = typechecked(PlutusData)
single_data_int = typechecked(PlutusInteger)
single_data_bytes = typechecked(PlutusByteString)
single_data_list = typechecked(PlutusList)
single_data_map = typechecked(PlutusMap)
single_data_constr = typechecked(PlutusConstr)

BuiltInFunEvalMap = {
    BuiltInFun.AddInteger: two_ints(lambda x, y: x + y),
    BuiltInFun.SubtractInteger: two_ints(lambda x, y: x - y),
    BuiltInFun.MultiplyInteger: two_ints(lambda x, y: x * y),
    # round towards -inf
    BuiltInFun.DivideInteger: two_ints(lambda x, y: x // y),
    # round towards 0
    BuiltInFun.QuotientInteger: two_ints(_quot),
    # (x `quot` y)*y + (x `rem` y) == x
    BuiltInFun.RemainderInteger: two_ints(lambda x, y: x - _quot(x, y) * y),
    # (x `div` y)*y + (x `mod` y) == x
    BuiltInFun.ModInteger: two_ints(lambda x, y: x % y),
    BuiltInFun.EqualsInteger: two_ints(lambda x, y: x == y),
    BuiltInFun.LessThanInteger: two_ints(lambda x, y: x < y),
    BuiltInFun.LessThanEqualsInteger: two_ints(lambda x, y: x <= y),
    BuiltInFun.AppendByteString: two_bytestrings(lambda x, y: x + y),
    BuiltInFun.ConsByteString: typechecked(BuiltinInteger, BuiltinByteString)(
        lambda x, y: BuiltinByteString(bytes([x.value])) + y
    ),
    BuiltInFun.SliceByteString: typechecked(
        BuiltinInteger, BuiltinInteger, BuiltinByteString
    )(lambda x, y, z: BuiltinByteString(z.value[max(x.value, 0) :][: max(y.value, 0)])),
    BuiltInFun.LengthOfByteString: single_bytestring(
        lambda x: BuiltinInteger(len(x.value))
    ),
    BuiltInFun.IndexByteString: typechecked(BuiltinByteString, BuiltinInteger)(
        lambda x, y: x[y]
    ),
    BuiltInFun.EqualsByteString: two_bytestrings(lambda x, y: x == y),
    BuiltInFun.LessThanByteString: two_bytestrings(lambda x, y: x < y),
    BuiltInFun.LessThanEqualsByteString: two_bytestrings(lambda x, y: x <= y),
    BuiltInFun.Sha2_256: single_bytestring(
        lambda x: BuiltinByteString(hashlib.sha256(x.value).digest())
    ),
    BuiltInFun.Sha3_256: single_bytestring(
        lambda x: BuiltinByteString(hashlib.sha3_256(x.value).digest())
    ),
    BuiltInFun.Blake2b_256: single_bytestring(
        lambda x: BuiltinByteString(hashlib.blake2b(x.value, digest_size=32).digest())
    ),
    # BuiltInFun.VerifySignature: verify_ed25519,
    BuiltInFun.VerifyEd25519Signature: verify_ed25519,
    BuiltInFun.VerifyEcdsaSecp256k1Signature: verify_ecdsa_secp256k1,
    BuiltInFun.VerifySchnorrSecp256k1Signature: verify_schnorr_secp256k1,
    BuiltInFun.AppendString: two_strings(lambda x, y: x + y),
    BuiltInFun.EqualsString: two_strings(lambda x, y: x == y),
    BuiltInFun.EncodeUtf8: typechecked(BuiltinString)(
        lambda x: BuiltinByteString(x.value.encode("utf8"))
    ),
    BuiltInFun.DecodeUtf8: single_bytestring(
        lambda x: BuiltinString(x.value.decode("utf8"))
    ),
    BuiltInFun.IfThenElse: _IfThenElse,
    BuiltInFun.ChooseUnit: typechecked(BuiltinUnit, AST)(lambda x, y: y),
    BuiltInFun.Trace: typechecked(BuiltinString, AST)(lambda x, y: y),
    BuiltInFun.FstPair: typechecked(BuiltinPair)(lambda x: x[0]),
    BuiltInFun.SndPair: typechecked(BuiltinPair)(lambda x: x[1]),
    BuiltInFun.ChooseList: typechecked(BuiltinList, AST, AST)(
        lambda l, x, y: x if BuiltinList([], l.sample_value) == l else y
    ),
    BuiltInFun.MkCons: _MkCons,
    BuiltInFun.HeadList: typechecked(BuiltinList)(lambda l: l[0]),
    BuiltInFun.TailList: _TailList,
    BuiltInFun.NullList: typechecked(BuiltinList)(
        lambda l: BuiltinBool(l.values == [])
    ),
    BuiltInFun.ChooseData: _ChooseData,
    BuiltInFun.ConstrData: typechecked(BuiltinInteger, BuiltinList)(
        lambda x, y: PlutusConstr(x.value, _data_list(y))
    ),
    BuiltInFun.MapData: _MapData,
    BuiltInFun.ListData: typechecked(BuiltinList)(lambda x: PlutusList(_data_list(x))),
    BuiltInFun.IData: typechecked(BuiltinInteger)(lambda x: PlutusInteger(x.value)),
    BuiltInFun.BData: single_bytestring(lambda x: PlutusByteString(x.value)),
    BuiltInFun.UnConstrData: single_data_constr(
        lambda x: BuiltinPair(
            BuiltinInteger(x.constructor), BuiltinList(x.fields, PlutusData())
        )
    ),
    BuiltInFun.UnMapData: single_data_map(
        lambda x: BuiltinList(
            [BuiltinPair(k, v) for k, v in x.value.items()],
            BuiltinPair(PlutusData(), PlutusData()),
        )
    ),
    BuiltInFun.UnListData: single_data_list(
        lambda x: BuiltinList(x.value, PlutusData())
    ),
    BuiltInFun.UnIData: single_data_int(lambda x: BuiltinInteger(x.value)),
    BuiltInFun.UnBData: single_data_bytes(lambda x: BuiltinByteString(x.value)),
    BuiltInFun.EqualsData: typechecked(PlutusData, PlutusData)(
        lambda x, y: BuiltinBool(x == y)
    ),
    BuiltInFun.MkPairData: typechecked(Constant, Constant)(
        lambda x, y: BuiltinPair(x, y)
    ),
    BuiltInFun.MkNilData: lambda _: BuiltinList([], PlutusData()),
    BuiltInFun.MkNilPairData: lambda _: BuiltinList(
        [], BuiltinPair(PlutusData(), PlutusData())
    ),
    BuiltInFun.SerialiseData: single_data(
        lambda x: BuiltinByteString(plutus_cbor_dumps(x))
    ),
    BuiltInFun.Keccak_256: single_bytestring(
        lambda x: BuiltinByteString(
            keccak.new(digest_bits=256).update(x.value).digest()
        )
    ),
    BuiltInFun.Blake2b_224: single_bytestring(
        lambda x: BuiltinByteString(hashlib.blake2b(x.value, digest_size=28).digest())
    ),
    BuiltInFun.IntegerToByteString: typechecked(
        BuiltinBool, BuiltinInteger, BuiltinInteger
    )(_int_to_bytestring_endianness),
    BuiltInFun.ByteStringToInteger: typechecked(BuiltinBool, BuiltinByteString)(
        _bytestring_to_int_endianness
    ),
    BuiltInFun.AndByteString: typechecked(
        BuiltinBool, BuiltinByteString, BuiltinByteString
    )(_map_bytes_trunc(lambda x, y: x & y, 255)),
    BuiltInFun.OrByteString: typechecked(
        BuiltinBool, BuiltinByteString, BuiltinByteString
    )(_map_bytes_trunc(lambda x, y: x | y, 0)),
    BuiltInFun.XorByteString: typechecked(
        BuiltinBool, BuiltinByteString, BuiltinByteString
    )(_map_bytes_trunc(lambda x, y: x ^ y, 0)),
    BuiltInFun.ComplementByteString: typechecked(BuiltinByteString)(
        lambda xs: BuiltinByteString(bytes(~x % 256 for x in xs.value))
    ),
    BuiltInFun.ShiftByteString: typechecked(BuiltinByteString, BuiltinInteger)(
        _shift_bytes
    ),
    BuiltInFun.RotateByteString: typechecked(BuiltinByteString, BuiltinInteger)(
        _rotate_bytes
    ),
    BuiltInFun.CountSetBits: typechecked(BuiltinByteString)(_count_set_bits),
    BuiltInFun.FindFirstSetBit: typechecked(BuiltinByteString)(_find_first_set_bit),
    BuiltInFun.ReadBit: typechecked(BuiltinByteString, BuiltinInteger)(_read_bit),
    BuiltInFun.WriteBits: typechecked(BuiltinByteString, BuiltinList, BuiltinBool)(
        _write_bits
    ),
    BuiltInFun.ReplicateByte: typechecked(BuiltinInteger, BuiltinInteger)(
        _replicate_bytes
    ),
    BuiltInFun.Ripemd_160: typechecked(BuiltinByteString)(
        lambda x: BuiltinByteString(RIPEMD160Hash(x.value).digest())
    ),
    BuiltInFun.Bls12_381_G1_Uncompress: typechecked(BuiltinByteString)(
        lambda x: BuiltinBLS12381G1Element(pyblst().BlstP1Element.uncompress(x.value))
    ),
    BuiltInFun.Bls12_381_G1_Compress: typechecked(BuiltinBLS12381G1Element)(
        lambda x: BuiltinByteString(x.value.compress())
    ),
    BuiltInFun.Bls12_381_G1_Add: typechecked(
        BuiltinBLS12381G1Element, BuiltinBLS12381G1Element
    )(lambda x, y: BuiltinBLS12381G1Element(x.value + y.value)),
    BuiltInFun.Bls12_381_G1_Neg: typechecked(BuiltinBLS12381G1Element)(
        lambda x: BuiltinBLS12381G1Element(-x.value)
    ),
    BuiltInFun.Bls12_381_G1_ScalarMul: typechecked(
        BuiltinInteger, BuiltinBLS12381G1Element
    )(lambda x, y: BuiltinBLS12381G1Element(y.value.scalar_mul(x.value))),
    BuiltInFun.Bls12_381_G1_HashToGroup: typechecked(
        BuiltinByteString, BuiltinByteString
    )(
        lambda x, y: BuiltinBLS12381G1Element(
            pyblst().BlstP1Element.hash_to_group(x.value, y.value)
        )
    ),
    BuiltInFun.Bls12_381_G1_Equal: typechecked(
        BuiltinBLS12381G1Element, BuiltinBLS12381G1Element
    )(
        lambda x, y: BuiltinBool(x.value == y.value),
    ),
    BuiltInFun.Bls12_381_G2_Uncompress: typechecked(BuiltinByteString)(
        lambda x: BuiltinBLS12381G2Element(pyblst().BlstP2Element.uncompress(x.value))
    ),
    BuiltInFun.Bls12_381_G2_Compress: typechecked(BuiltinBLS12381G2Element)(
        lambda x: BuiltinByteString(x.value.compress())
    ),
    BuiltInFun.Bls12_381_G2_Add: typechecked(
        BuiltinBLS12381G2Element, BuiltinBLS12381G2Element
    )(lambda x, y: BuiltinBLS12381G2Element(x.value + y.value)),
    BuiltInFun.Bls12_381_G2_Neg: typechecked(BuiltinBLS12381G2Element)(
        lambda x: BuiltinBLS12381G2Element(-x.value)
    ),
    BuiltInFun.Bls12_381_G2_ScalarMul: typechecked(
        BuiltinInteger, BuiltinBLS12381G2Element
    )(lambda x, y: BuiltinBLS12381G2Element(y.value.scalar_mul(x.value))),
    BuiltInFun.Bls12_381_G2_HashToGroup: typechecked(
        BuiltinByteString, BuiltinByteString
    )(
        lambda x, y: BuiltinBLS12381G2Element(
            pyblst().BlstP2Element.hash_to_group(x.value, y.value)
        )
    ),
    BuiltInFun.Bls12_381_G2_Equal: typechecked(
        BuiltinBLS12381G2Element, BuiltinBLS12381G2Element
    )(
        lambda x, y: BuiltinBool(x.value == y.value),
    ),
    BuiltInFun.Bls12_381_MillerLoop: typechecked(
        BuiltinBLS12381G1Element, BuiltinBLS12381G2Element
    )(lambda x, y: BuiltinBLS12381Mlresult(pyblst().miller_loop(x.value, y.value))),
    BuiltInFun.Bls12_381_MulMlResult: typechecked(
        BuiltinBLS12381Mlresult, BuiltinBLS12381Mlresult
    )(lambda x, y: BuiltinBLS12381Mlresult(x.value * y.value)),
    BuiltInFun.Bls12_381_FinalVerify: typechecked(
        BuiltinBLS12381Mlresult, BuiltinBLS12381Mlresult
    )(lambda x, y: BuiltinBool(pyblst().final_verify(x.value, y.value))),
    BuiltInFun.ExpModInteger: typechecked(
        BuiltinInteger, BuiltinInteger, BuiltinInteger
    )(_exp_mod_integer),
    BuiltInFun.DropList: typechecked(BuiltinInteger, BuiltinList)(_drop_list),
    BuiltInFun.LengthOfArray: typechecked(BuiltinArray)(
        lambda x: BuiltinInteger(len(x.values))
    ),
    BuiltInFun.ListToArray: typechecked(BuiltinList)(
        lambda x: BuiltinArray(x.values, x.sample_value)
    ),
    BuiltInFun.IndexArray: typechecked(BuiltinArray, BuiltinInteger)(_index_array),
    BuiltInFun.MultiIndexArray: typechecked(BuiltinArray, BuiltinList)(
        _multi_index_array
    ),
    BuiltInFun.Bls12_381_G1_MultiScalarMul: typechecked(BuiltinList, BuiltinList)(
        _multi_scalar_mul(BuiltinBLS12381G1Element, lambda: pyblst().BlstP1Element())
    ),
    BuiltInFun.Bls12_381_G2_MultiScalarMul: typechecked(BuiltinList, BuiltinList)(
        _multi_scalar_mul(BuiltinBLS12381G2Element, lambda: pyblst().BlstP2Element())
    ),
    BuiltInFun.InsertCoin: typechecked(
        BuiltinByteString, BuiltinByteString, BuiltinInteger, BuiltinValue
    )(_insert_coin),
    BuiltInFun.LookupCoin: typechecked(
        BuiltinByteString, BuiltinByteString, BuiltinValue
    )(_lookup_coin),
    BuiltInFun.UnionValue: typechecked(BuiltinValue, BuiltinValue)(_union_value),
    BuiltInFun.ValueContains: typechecked(BuiltinValue, BuiltinValue)(_value_contains),
    BuiltInFun.ValueData: typechecked(BuiltinValue)(_value_data),
    BuiltInFun.UnValueData: typechecked(PlutusData)(_un_value_data),
    BuiltInFun.ScaleValue: typechecked(BuiltinInteger, BuiltinValue)(_scale_value),
    BuiltInFun.Policies: typechecked(BuiltinValue)(
        lambda v: BuiltinList(
            [BuiltinByteString(c) for c, _ in v.value], BuiltinByteString(b"")
        )
    ),
    BuiltInFun.AssetCount: typechecked(BuiltinValue)(
        lambda v: BuiltinInteger(v.total_size())
    ),
    BuiltInFun.KeepPolicies: typechecked(BuiltinList, BuiltinValue)(_keep_policies),
    BuiltInFun.DropPolicies: typechecked(BuiltinList, BuiltinValue)(_drop_policies),
}

_VALUE_ARG_SIZES = {
    # ByteString, ByteString, Integer, ValueMaxDepth
    BuiltInFun.InsertCoin: lambda args: [
        args[0].ex_mem(),
        args[1].ex_mem(),
        args[2].ex_mem(),
        args[3].max_depth(),
    ],
    # ByteString, ByteString, ValueMaxDepth
    BuiltInFun.LookupCoin: lambda args: [
        args[0].ex_mem(),
        args[1].ex_mem(),
        args[2].max_depth(),
    ],
    # DataNodeCount
    BuiltInFun.UnValueData: lambda args: [data_node_count(args[0])],
    # ValueOuterSize
    BuiltInFun.Policies: lambda args: [args[0].outer_size()],
    # [ByteString] (list length), ValueOuterDepth
    BuiltInFun.KeepPolicies: lambda args: [
        len(args[0].values),
        args[1].outer_depth(),
    ],
    BuiltInFun.DropPolicies: lambda args: [
        len(args[0].values),
        args[1].outer_depth(),
    ],
}

SAT_INT_MAX = (1 << 63) - 1


def _num_bytes_costed_as_num_words(arg: AST) -> int:
    # NumBytesCostedAsNumWords in ExMemoryUsage.hs
    return (abs(arg.value) - 1) // 8 + 1


# Size measures of builtin arguments that differ from the plain ex_mem() of the arguments
# (see ExMemoryUsage.hs and the argument types of the denotations in Builtins.hs).
# Lists and arrays are measured by their length (memoryUsage of [a] and Vector a).
BuiltInFunArgSizeMap: Dict[BuiltInFun, typing.Callable[[List[AST]], List[int]]] = {
    # NumBytesCostedAsNumWords
    BuiltInFun.IntegerToByteString: lambda args: [
        args[0].ex_mem(),
        _num_bytes_costed_as_num_words(args[1]),
        args[2].ex_mem(),
    ],
    BuiltInFun.ReplicateByte: lambda args: [
        _num_bytes_costed_as_num_words(args[0]),
        args[1].ex_mem(),
    ],
    # IntegerCostedLiterally (abs value, saturated to maxBound::SatInt), list length
    BuiltInFun.DropList: lambda args: [
        min(abs(args[0].value), SAT_INT_MAX),
        len(args[1].values),
    ],
    BuiltInFun.ListToArray: lambda args: [len(args[0].values)],
    # the index is an Int, whose memoryUsage is 1
    BuiltInFun.IndexArray: lambda args: [len(args[0].values), 1],
    BuiltInFun.MultiIndexArray: lambda args: [
        len(args[0].values),
        len(args[1].values),
    ],
    BuiltInFun.Bls12_381_G1_MultiScalarMul: lambda args: [
        len(args[0].values),
        len(args[1].values),
    ],
    BuiltInFun.Bls12_381_G2_MultiScalarMul: lambda args: [
        len(args[0].values),
        len(args[1].values),
    ],
}
BuiltInFunArgSizeMap.update(_VALUE_ARG_SIZES)


BuiltInFunForceMap = defaultdict(int)
BuiltInFunForceMap.update(
    {
        BuiltInFun.IfThenElse: 1,
        BuiltInFun.ChooseUnit: 1,
        BuiltInFun.Trace: 1,
        BuiltInFun.FstPair: 2,
        BuiltInFun.SndPair: 2,
        BuiltInFun.ChooseList: 2,
        BuiltInFun.MkCons: 1,
        BuiltInFun.HeadList: 1,
        BuiltInFun.TailList: 1,
        BuiltInFun.NullList: 1,
        BuiltInFun.ChooseData: 1,
        BuiltInFun.DropList: 1,
        BuiltInFun.LengthOfArray: 1,
        BuiltInFun.ListToArray: 1,
        BuiltInFun.IndexArray: 1,
        BuiltInFun.MultiIndexArray: 1,
    }
)


@dataclass
class Program(AST):
    version: typing.Tuple[int, int, int]
    term: AST
    _fields = ["term"]

    def eval(self, context, state):
        return self.term.eval(context, state)

    def dumps(self, dialect=UPLCDialect.Plutus) -> str:
        return f"(program {'.'.join(str(x) for x in self.version)} {self.term.dumps(dialect=dialect)})"


@dataclass
class Variable(AST):
    name: str

    def dumps(self, dialect=UPLCDialect.Plutus) -> str:
        return self.name


@dataclass
class BoundStateLambda(AST):
    var_name: str
    term: AST
    state: frozendict.frozendict
    _fields = ["term"]

    def dumps(self, dialect=UPLCDialect.Plutus) -> str:
        s = f"(lam {self.var_name} {self.term.dumps(dialect=dialect)})"
        for k, v in reversed(self.state.items()):
            s = f"[(lam {k} {s}) {v.dumps(dialect=dialect)}]"
        return s

    def ex_mem(self) -> int:
        return 1


@dataclass
class Lambda(BoundStateLambda):
    var_name: str
    term: AST
    state: frozendict.frozendict = dataclasses.field(
        default_factory=frozendict.frozendict
    )


@dataclass
class BoundStateDelay(AST):
    term: AST
    state: frozendict.frozendict
    _fields = ["term"]

    def dumps(self, dialect=UPLCDialect.Plutus) -> str:
        s = f"(delay {self.term.dumps(dialect=dialect)})"
        for k, v in reversed(self.state.items()):
            s = f"[(lam {k} {s}) {v.dumps(dialect=dialect)}]"
        return s

    def ex_mem(self) -> int:
        return 1


@dataclass
class Delay(BoundStateDelay):
    term: AST
    state: frozendict.frozendict = dataclasses.field(
        default_factory=frozendict.frozendict
    )


@dataclass
class Force(AST):
    term: AST
    _fields = ["term"]

    def dumps(self, dialect=UPLCDialect.Plutus) -> str:
        return f"(force {self.term.dumps(dialect=dialect)})"


@dataclass
class ForcedBuiltIn(AST):
    builtin: BuiltInFun
    applied_forces: int
    bound_arguments: List[AST]

    def dumps(self, dialect=UPLCDialect.Plutus) -> str:
        if len(self.bound_arguments):
            return Apply(
                ForcedBuiltIn(
                    self.builtin, self.applied_forces, self.bound_arguments[:-1]
                ),
                self.bound_arguments[-1],
            ).dumps(dialect=dialect)
        if self.applied_forces > 0:
            return Force(
                ForcedBuiltIn(
                    self.builtin, self.applied_forces - 1, self.bound_arguments
                )
            ).dumps(dialect=dialect)
        return f"(builtin {builtin_name(self.builtin)})"

    def ex_mem(self) -> int:
        return 1


@dataclass
class BuiltIn(ForcedBuiltIn):
    builtin: BuiltInFun
    applied_forces: int = dataclasses.field(default=0)
    bound_arguments: list = dataclasses.field(default_factory=lambda: [])


@dataclass
class Error(AST):
    def dumps(self, dialect=UPLCDialect.Plutus) -> str:
        return f"(error)"


@dataclass
class Apply(AST):
    f: AST
    x: AST
    _fields = ["f", "x"]

    def dumps(self, dialect=UPLCDialect.Plutus) -> str:
        return f"[{self.f.dumps(dialect=dialect)} {self.x.dumps(dialect=dialect)}]"


@dataclass
class Constr(AST):
    tag: int
    fields: List[AST]

    def dumps(self, dialect=UPLCDialect.Plutus) -> str:
        return f"(constr {self.tag} {' '.join(l.dumps(dialect=dialect) for l in self.fields)})"

    @property
    def _fields(self):
        return [f"fields_{i}" for i in range(len(self.fields))]

    def __getattr__(self, item):
        try:
            if item.startswith("fields_"):
                index = int(item.split("_")[1])
                return self.fields[index]
        except:
            pass
        return object.__getattribute__(self, item)

    def __setattr__(self, key, value):
        try:
            if key.startswith("fields_"):
                index = int(key.split("_")[1])
                newlist = self.fields.copy()
                newlist[index] = value
                self.fields = newlist
        except:
            pass
        return object.__setattr__(self, key, value)


@dataclass
class Case(AST):
    scrutinee: AST
    branches: List[AST]

    def dumps(self, dialect=UPLCDialect.Plutus) -> str:
        return f"(case {self.scrutinee.dumps(dialect=dialect)} {' '.join(l.dumps(dialect=dialect) for l in self.branches)})"

    @property
    def _fields(self):
        return ["scrutinee"] + [f"branches_{i}" for i in range(len(self.branches))]

    def __getattr__(self, item):
        try:
            if item.startswith("branches_"):
                index = int(item.split("_")[1])
                return self.branches[index]
        except:
            pass
        return super().__getattribute__(item)

    def __setattr__(self, key, value):
        try:
            if key.startswith("branches_"):
                index = int(key.split("_")[1])
                newlist = self.branches.copy()
                newlist[index] = value
                self.branches = newlist
        except:
            pass
        return object.__setattr__(self, key, value)
