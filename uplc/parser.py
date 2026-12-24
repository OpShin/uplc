"""
Recursive descent parser for the textual UPLC syntax.

Mirrors the megaparsec parser of the reference implementation
(plutus-core: PlutusCore.Parser.{ParserCommon,Type,Builtin}, UntypedPlutusCore.Parser).
In particular, constants are parsed type-directed.

Deviations (extensions for backwards compatibility with the legacy Aiken dialect
and names produced by this library):
- types `list<t>`, `array<t>` and `pair<t1, t2>`, pair values `[a, b]` and data values given as
  CBOR hex (`#d87980`)
- names may contain unicode word characters, start with digits or `~'` and contain `!#~`
- builtin function names are matched case-insensitively
"""

import dataclasses
import re
import typing

from . import ast
from .ast import (
    PlutusConstr,
    PlutusByteString,
    PlutusInteger,
    PlutusList,
    PlutusMap,
    Constr,
    Case,
)

PLUTUS_V2 = (1, 0, 0)
PLUTUS_V3 = (1, 1, 0)
PLUTUS_CORE_1_2_0 = (1, 2, 0)  # case on data
PLUTUS_VERSIONS = {PLUTUS_V2, PLUTUS_V3, PLUTUS_CORE_1_2_0}

MAX_CONSTR_TAG = 2**64 - 1

# a name, optionally followed by a unique suffix (-N) as printed by the reference implementation
NAME_RE = re.compile(r"[\w~'][\w~'!#]*(-\d+)?")
QUOTED_NAME_RE = re.compile(r"`([!-_a-~]+)`(-\d+)?")
BUILTIN_NAME_RE = re.compile(r"[A-Za-z0-9_']*")
DECIMAL_RE = re.compile(r"\d+")
HEX_RE = re.compile(r"(?:[0-9a-fA-F]{2})*")
WHITESPACE_RE = re.compile(r"\s+")

TERM_KEYWORDS = [
    "builtin",
    "lam",
    "constr",  # must come before "con"
    "con",
    "delay",
    "force",
    "error",
    "case",
]

# builtin type name -> number of type arguments
TYPE_ARITIES = {
    "integer": 0,
    "bytestring": 0,
    "string": 0,
    "unit": 0,
    "bool": 0,
    "list": 1,
    "array": 1,
    "pair": 2,
    "data": 0,
    "bls12_381_G1_element": 0,
    "bls12_381_G2_element": 0,
    "bls12_381_mlresult": 0,
    "value": 0,
}

ASCII_ESCAPES = {
    "NUL": 0,
    "SOH": 1,
    "STX": 2,
    "ETX": 3,
    "EOT": 4,
    "ENQ": 5,
    "ACK": 6,
    "BEL": 7,
    "BS": 8,
    "HT": 9,
    "LF": 10,
    "VT": 11,
    "FF": 12,
    "CR": 13,
    "SO": 14,
    "SI": 15,
    "DLE": 16,
    "DC1": 17,
    "DC2": 18,
    "DC3": 19,
    "DC4": 20,
    "NAK": 21,
    "SYN": 22,
    "ETB": 23,
    "CAN": 24,
    "EM": 25,
    "SUB": 26,
    "ESC": 27,
    "FS": 28,
    "GS": 29,
    "RS": 30,
    "US": 31,
    "SP": 32,
    "DEL": 127,
}
# longest match first (SOH before SO)
ASCII_ESCAPE_NAMES = sorted(ASCII_ESCAPES, key=len, reverse=True)
SINGLE_CHAR_ESCAPES = {
    "a": "\a",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
    "\\": "\\",
    '"': '"',
    "'": "'",
}
NUMERIC_ESCAPES = {
    "x": re.compile(r"[0-9a-fA-F]+"),
    "o": re.compile(r"[0-7]+"),
    "": re.compile(r"\d+"),
}
NUMERIC_BASES = {"x": 16, "o": 8, "": 10}


def read_lit_char(s: str) -> typing.Optional[typing.Tuple[str, int]]:
    """
    Haskell's readLitChar (Text.Read.Lex.lexChar): reads a single, possibly escaped,
    character from the start of s. Returns the character and the number of consumed
    characters, or None if s does not start with a valid character literal.
    """
    if not s:
        return None
    if s[0] != "\\":
        return s[0], 1
    rest = s[1:]
    if not rest:
        return None
    c, n = None, 0
    if rest[0] in SINGLE_CHAR_ESCAPES:
        c, n = SINGLE_CHAR_ESCAPES[rest[0]], 2
    elif rest[0] == "^":
        if len(rest) > 1 and "@" <= rest[1] <= "_":
            c, n = chr(ord(rest[1]) - 64), 3
    elif rest[0] in "xo" or rest[0].isdigit():
        prefix = rest[0] if rest[0] in "xo" else ""
        m = NUMERIC_ESCAPES[prefix].match(rest, len(prefix))
        if m is not None:
            code = int(m.group(), NUMERIC_BASES[prefix])
            if code <= 0x10FFFF:
                c, n = chr(code), 1 + m.end()
    else:
        for name in ASCII_ESCAPE_NAMES:
            if rest.startswith(name):
                c, n = chr(ASCII_ESCAPES[name]), 1 + len(name)
                break
    if c is None:
        return None
    # consume empty escapes "\&" following the character
    while s.startswith("\\&", n):
        n += 2
    return c, n


@dataclasses.dataclass
class Type:
    """A (possibly partially applied) builtin type"""

    name: str
    args: typing.List["Type"]


class ParseError(Exception):
    def __init__(self, message: str, pos: int):
        super().__init__(message)
        self.message = message
        self.pos = pos


class Parser:
    def __init__(self, s: str):
        self.s = s
        self.pos = 0
        self.version = None

    # --- helpers

    def fail(self, msg: str, pos: typing.Optional[int] = None):
        raise ParseError(msg, self.pos if pos is None else pos)

    def whitespace(self):
        """Skips whitespace, line comments (--) and nested block comments ({- -})"""
        while True:
            m = WHITESPACE_RE.match(self.s, self.pos)
            if m is not None:
                self.pos = m.end()
            elif self.s.startswith("--", self.pos):
                end = self.s.find("\n", self.pos)
                self.pos = len(self.s) if end == -1 else end
            elif self.s.startswith("{-", self.pos):
                self.block_comment()
            else:
                return

    def block_comment(self):
        start = self.pos
        depth = 0
        while True:
            if self.s.startswith("{-", self.pos):
                depth += 1
                self.pos += 2
            elif self.s.startswith("-}", self.pos):
                depth -= 1
                self.pos += 2
                if depth == 0:
                    return
            elif self.pos >= len(self.s):
                self.fail("Unterminated block comment", start)
            else:
                self.pos += 1

    def peek(self, t: str) -> bool:
        return self.s.startswith(t, self.pos)

    def try_symbol(self, t: str) -> bool:
        """Consumes t and trailing whitespace if the input starts with t"""
        if not self.peek(t):
            return False
        self.pos += len(t)
        self.whitespace()
        return True

    def char(self, t: str):
        """Consumes t, does not consume trailing whitespace"""
        if not self.peek(t):
            self.fail(f"Expected '{t}'")
        self.pos += len(t)

    def symbol(self, t: str):
        self.char(t)
        self.whitespace()

    def regex(self, r: re.Pattern, what: str) -> re.Match:
        m = r.match(self.s, self.pos)
        if m is None:
            self.fail(f"Expected {what}")
        self.pos = m.end()
        return m

    def decimal(self) -> int:
        return int(self.regex(DECIMAL_RE, "decimal number").group())

    # --- programs and terms

    def program(self) -> ast.Program:
        self.whitespace()
        self.symbol("(")
        self.symbol("program")
        version = self.parse_version()
        if version not in PLUTUS_VERSIONS:
            self.fail(
                f"Invalid plutus version {version} (must be one of {sorted(PLUTUS_VERSIONS)})"
            )
        self.version = version
        term = self.term()
        self.symbol(")")
        if self.pos != len(self.s):
            self.fail("Expected end of input")
        return ast.Program(version, term)

    def parse_version(self) -> typing.Tuple[int, int, int]:
        major = self.decimal()
        self.char(".")
        minor = self.decimal()
        self.char(".")
        patch = self.decimal()
        self.whitespace()
        return major, minor, patch

    def name(self) -> str:
        """Parses a name. Does not consume trailing whitespace"""
        m = QUOTED_NAME_RE.match(self.s, self.pos)
        if m is not None:
            self.pos = m.end()
            return m.group(1) + (m.group(2) or "")
        return self.regex(NAME_RE, "name").group()

    def term(self) -> ast.AST:
        self.whitespace()
        if self.try_symbol("["):
            f = self.term()
            args = [self.term()]
            while not self.peek("]"):
                args.append(self.term())
            self.symbol("]")
            res = f
            for a in args:
                res = ast.Apply(res, a)
            return res
        if self.try_symbol("("):
            for keyword in TERM_KEYWORDS:
                if self.try_symbol(keyword):
                    res = getattr(self, f"{keyword}_term")()
                    self.symbol(")")
                    return res
            self.fail(f"Expected term keyword ({', '.join(TERM_KEYWORDS)})")
        res = ast.Variable(self.name())
        self.whitespace()
        return res

    def many_terms(self) -> typing.List[ast.AST]:
        terms = []
        while not self.peek(")"):
            terms.append(self.term())
        return terms

    def builtin_term(self) -> ast.BuiltIn:
        start = self.pos
        bfn = self.regex(BUILTIN_NAME_RE, "builtin function name").group()
        self.whitespace()
        for e in ast.BuiltInFun:
            if e.name.lower() == bfn.lower():
                return ast.BuiltIn(e)
        self.fail(f"Unknown builtin function {bfn}", start)

    def lam_term(self) -> ast.Lambda:
        name = self.name()
        self.whitespace()
        return ast.Lambda(name, self.term())

    def require_version(self, keyword: str):
        if self.version < PLUTUS_V3:
            self.fail(f"'{keyword}' is not allowed before version 1.1.0")

    def constr_term(self) -> Constr:
        self.require_version("constr")
        start = self.pos
        tag = self.decimal()
        if tag > MAX_CONSTR_TAG:
            self.fail("constr tag too large: must be a legal Word64 value", start)
        self.whitespace()
        return Constr(tag, self.many_terms())

    def case_term(self) -> Case:
        self.require_version("case")
        scrutinee = self.term()
        return Case(scrutinee, self.many_terms())

    def con_term(self) -> ast.Constant:
        start = self.pos
        typ = self.type()
        if typ.name == "bls12_381_mlresult":
            self.fail("Constants of type bls12_381_mlresult are not supported", start)
        return self.constant_of(typ, expect_parens=True)

    def delay_term(self) -> ast.Delay:
        return ast.Delay(self.term())

    def force_term(self) -> ast.Force:
        return ast.Force(self.term())

    def error_term(self) -> ast.Error:
        return ast.Error()

    # --- types

    def type(self) -> Type:
        """Parses a builtin type of kind *"""
        start = self.pos
        typ = self.type_application_part()
        if len(typ.args) != TYPE_ARITIES[typ.name]:
            self.fail(f"Expected a type of kind * but found {typ.name}", start)
        return typ

    def type_application_part(self) -> Type:
        start = self.pos
        if self.try_symbol("("):
            f = self.type_application_part()
            while not self.peek(")"):
                arg = self.type()
                if len(f.args) >= TYPE_ARITIES[f.name]:
                    self.fail(f"Too many type arguments for {f.name}", start)
                f = Type(f.name, f.args + [arg])
            self.symbol(")")
            return f
        for name in TYPE_ARITIES:
            if self.try_symbol(name):
                if TYPE_ARITIES[name] > 0 and self.try_symbol("<"):
                    # legacy Aiken dialect: list<t>, pair<t1, t2>
                    args = [self.type()]
                    while self.try_symbol(","):
                        args.append(self.type())
                    self.symbol(">")
                    if len(args) != TYPE_ARITIES[name]:
                        self.fail(f"Wrong number of type arguments for {name}", start)
                    return Type(name, args)
                return Type(name, [])
        self.fail(f"Unknown builtin type")

    # --- constants

    def constant_of(self, typ: Type, expect_parens: bool) -> ast.Constant:
        name = typ.name
        if name == "integer":
            return ast.BuiltinInteger(self.con_integer())
        if name == "bytestring":
            return ast.BuiltinByteString(self.con_bytestring())
        if name == "string":
            return ast.BuiltinString(self.con_string())
        if name == "unit":
            self.symbol("(")
            self.symbol(")")
            return ast.BuiltinUnit()
        if name == "bool":
            if self.try_symbol("True"):
                return ast.BuiltinBool(True)
            if self.try_symbol("False"):
                return ast.BuiltinBool(False)
            self.fail("Expected True or False")
        if name == "list":
            elem_typ = typ.args[0]
            values = self.con_list(lambda: self.constant_of(elem_typ, False))
            return ast.BuiltinList(values, self.sample_value(elem_typ))
        if name == "array":
            elem_typ = typ.args[0]
            values = self.con_list(lambda: self.constant_of(elem_typ, False))
            return ast.BuiltinArray(values, self.sample_value(elem_typ))
        if name == "pair":
            if self.peek("["):
                # legacy Aiken dialect
                values = self.con_list(lambda: None, typ.args)
                return ast.BuiltinPair(*values)
            self.symbol("(")
            left = self.constant_of(typ.args[0], False)
            self.symbol(",")
            right = self.constant_of(typ.args[1], False)
            self.symbol(")")
            return ast.BuiltinPair(left, right)
        if name == "data":
            if self.peek("#"):
                # legacy Aiken dialect: CBOR encoded data
                start = self.pos
                cbor = self.con_bytestring()
                try:
                    return ast.data_from_cbor(cbor)
                except Exception as e:
                    self.fail(f"Invalid CBOR encoded data: {e}", start)
            if expect_parens:
                self.symbol("(")
                res = self.con_data()
                self.symbol(")")
                return res
            return self.con_data()
        if name == "bls12_381_G1_element":
            return ast.BuiltinBLS12381G1Element(
                self.con_bls(ast.pyblst().BlstP1Element, name)
            )
        if name == "bls12_381_G2_element":
            return ast.BuiltinBLS12381G2Element(
                self.con_bls(ast.pyblst().BlstP2Element, name)
            )
        if name == "value":
            return self.con_value()
        self.fail(f"Constants of type {name} are not supported")

    def sample_value(self, typ: Type) -> ast.Constant:
        """A representative value of the given type (needed for empty lists)"""
        name = typ.name
        if name == "list":
            return ast.BuiltinList([], self.sample_value(typ.args[0]))
        if name == "array":
            return ast.BuiltinArray([], self.sample_value(typ.args[0]))
        if name == "pair":
            return ast.BuiltinPair(*map(self.sample_value, typ.args))
        return {
            "integer": lambda: ast.BuiltinInteger(0),
            "bytestring": lambda: ast.BuiltinByteString(b""),
            "string": lambda: ast.BuiltinString(""),
            "unit": lambda: ast.BuiltinUnit(),
            "bool": lambda: ast.BuiltinBool(False),
            "data": lambda: ast.PlutusData(),
            "value": lambda: ast.BuiltinValue(),
            "bls12_381_G1_element": lambda: ast.BuiltinBLS12381G1Element(
                ast.BlstP1Element()
            ),
            "bls12_381_G2_element": lambda: ast.BuiltinBLS12381G2Element(
                ast.BlstP2Element()
            ),
            "bls12_381_mlresult": lambda: ast.BuiltinBLS12381Mlresult(
                ast.BlstFP12Element()
            ),
        }[name]()

    def con_list(self, parse_elem, elem_types=None) -> list:
        """
        Parses [e1, e2, ...]. If elem_types is given, parses exactly one element of each type
        """
        self.symbol("[")
        values = []
        if elem_types is not None:
            for i, t in enumerate(elem_types):
                if i > 0:
                    self.symbol(",")
                values.append(self.constant_of(t, False))
        elif not self.peek("]"):
            values.append(parse_elem())
            while self.try_symbol(","):
                values.append(parse_elem())
        self.symbol("]")
        return values

    def con_integer(self) -> int:
        sign = 1
        if self.try_symbol("-"):
            sign = -1
        elif self.try_symbol("+"):
            pass
        res = sign * self.decimal()
        self.whitespace()
        return res

    def con_bytestring(self) -> bytes:
        self.char("#")
        res = bytes.fromhex(self.regex(HEX_RE, "hex digits").group())
        self.whitespace()
        return res

    def con_string(self) -> str:
        self.char('"')
        chars = []
        while not self.peek('"'):
            # megaparsec's charLiteral looks ahead at most 10 characters
            res = read_lit_char(self.s[self.pos : self.pos + 10])
            if res is None:
                self.fail("Invalid character literal in string")
            c, n = res
            # Data.Text.pack replaces surrogate code points by U+FFFD
            if 0xD800 <= ord(c) <= 0xDFFF:
                c = "�"
            chars.append(c)
            self.pos += n
        self.symbol('"')
        return "".join(chars)

    def con_data(self) -> ast.PlutusData:
        if self.try_symbol("Constr"):
            tag = self.con_integer()
            return PlutusConstr(tag, self.con_list(self.con_data))
        if self.try_symbol("Map"):
            return PlutusMap(self.con_list(self.con_data_pair))
        if self.try_symbol("List"):
            return PlutusList(self.con_list(self.con_data))
        if self.try_symbol("I"):
            return PlutusInteger(self.con_integer())
        if self.try_symbol("B"):
            return PlutusByteString(self.con_bytestring())
        self.fail("Expected data (Constr, Map, List, I or B)")

    def con_data_pair(self):
        self.symbol("(")
        k = self.con_data()
        self.symbol(",")
        v = self.con_data()
        self.symbol(")")
        return k, v

    def con_value(self) -> ast.BuiltinValue:
        """
        Parses [(#currency, [(#token, quantity), ...]), ...]; the value must be in canonical
        form (see ast.build_value), as in the reference implementation
        """
        start = self.pos

        def pair(parse_snd):
            self.symbol("(")
            key = self.con_bytestring()
            self.symbol(",")
            snd = parse_snd()
            self.symbol(")")
            return key, snd

        entries = self.con_list(
            lambda: pair(lambda: self.con_list(lambda: pair(self.con_integer)))
        )
        try:
            return ast.build_value(entries, "Invalid literal value")
        except ValueError as e:
            self.fail(str(e), start)

    def con_bls(self, cls, name):
        start = self.pos
        self.char("0x")
        bs = bytes.fromhex(self.regex(HEX_RE, "hex digits").group())
        self.whitespace()
        try:
            return cls.uncompress(bs)
        except Exception as e:
            self.fail(f"Failed to decode value of type {name}: {e}", start)


def parse_program(s: str) -> ast.Program:
    return Parser(s).program()
