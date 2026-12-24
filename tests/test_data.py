import unittest

from uplc import parse, eval
from uplc.ast import *

I = PlutusInteger
DUP = PlutusMap([(I(1), I(1)), (I(1), I(2))])


def run(src: str):
    return eval(parse(f"(program 1.0.0 {src})")).result


class PlutusDataTest(unittest.TestCase):
    """Data maps are lists of pairs (may contain duplicate keys, order matters)"""

    def assertEqual(self, first, second, msg=None):
        # == on builtin constants returns a (always truthy) BuiltinBool, compare type and value instead
        if isinstance(first, AST) or isinstance(second, AST):
            return super().assertEqual(repr(first), repr(second), msg)
        return super().assertEqual(first, second, msg)

    def test_map_keeps_duplicates_and_order(self):
        self.assertEqual(DUP.value.items(), ((I(1), I(1)), (I(1), I(2))))
        self.assertNotEqual(
            PlutusMap([(I(1), I(1)), (I(2), I(2))]),
            PlutusMap([(I(2), I(2)), (I(1), I(1))]),
        )
        # dict interface: lookup returns the first match
        self.assertEqual(DUP.value[I(1)], I(1))
        self.assertIn(I(1), DUP.value)
        self.assertEqual(len(DUP.value), 2)
        self.assertEqual(PlutusMap({I(1): I(2)}), PlutusMap([(I(1), I(2))]))

    def test_parse_duplicates(self):
        self.assertEqual(run("(con data (Map [(I 1, I 1), (I 1, I 2)]))"), DUP)

    def test_equals_data_order_sensitive(self):
        res = run(
            "[[(builtin equalsData) (con data (Map [(I 1, I 1), (I 2, I 2)]))]"
            " (con data (Map [(I 2, I 2), (I 1, I 1)]))]"
        )
        self.assertEqual(res, BuiltinBool(False))

    def test_map_data_keeps_duplicates(self):
        res = run(
            "[(builtin unMapData) [(builtin mapData)"
            " (con (list (pair data data)) [(I 1, I 1), (I 1, I 2)])]]"
        )
        self.assertEqual(
            [(p.l_value, p.r_value) for p in res.values], [(I(1), I(1)), (I(1), I(2))]
        )

    def test_serialise_duplicates(self):
        res = run("[(builtin serialiseData) (con data (Map [(I 1, I 1), (I 1, I 2)]))]")
        self.assertEqual(res, BuiltinByteString(bytes.fromhex("a201010102")))

    def test_cbor_roundtrip_duplicates(self):
        self.assertEqual(data_from_cbor(bytes.fromhex("a201010102")), DUP)
        self.assertEqual(data_from_cbor(plutus_cbor_dumps(DUP)), DUP)

    def test_cbor_encoding_boundaries(self):
        # encodeData in PlutusCore/Data.hs: integers in the Word64 range (and their negation)
        # are plain CBOR integers, bytestrings of at most 64 bytes are plain bytestrings
        self.assertEqual(
            plutus_cbor_dumps(I(2**64 - 1)), bytes.fromhex("1b" + "ff" * 8)
        )
        self.assertEqual(plutus_cbor_dumps(I(-(2**64))), bytes.fromhex("3b" + "ff" * 8))
        self.assertEqual(plutus_cbor_dumps(I(2**64))[:1], bytes.fromhex("c2"))
        b64 = PlutusByteString(bytes(64))
        self.assertEqual(plutus_cbor_dumps(b64), bytes.fromhex("5840") + bytes(64))
        b65 = PlutusByteString(bytes(65))
        enc = plutus_cbor_dumps(b65)
        self.assertEqual(enc[:3], bytes.fromhex("5f5840"))
        for d in (b64, b65, I(2**64 - 1), I(-(2**64)), I(2**600), I(-(2**600))):
            self.assertEqual(data_from_cbor(plutus_cbor_dumps(d)), d)

    def test_cbor_decoding_limits(self):
        long_chunk = bytes.fromhex("5841") + bytes(65)
        # strict (as decodeData, used for data in scripts): no chunks over 64 bytes, no booleans
        with self.assertRaises(ValueError):
            data_from_cbor(long_chunk, strict=True)
        with self.assertRaises(ValueError):
            data_from_cbor(bytes.fromhex("f4"), strict=True)
        # lenient (default)
        self.assertEqual(data_from_cbor(long_chunk), PlutusByteString(bytes(65)))
        self.assertEqual(data_from_cbor(bytes.fromhex("f4")), I(0))
        self.assertEqual(data_from_cbor(bytes.fromhex("f5")), I(1))
        # trailing bytes are always rejected
        for strict in (False, True):
            with self.assertRaises(ValueError):
                data_from_cbor(bytes.fromhex("01ff"), strict=strict)

    def test_flat_data_constant_decoded_strictly(self):
        from uplc.tools import flatten, unflatten

        import cbor2

        flat = cbor2.loads(flatten(parse("(program 1.0.0 (con data (B #00)))")))
        # the data constant is the flat bytestring chunk 02 4100 (cbor of B #00), terminated by 00
        self.assertEqual(flat.count(bytes.fromhex("02410000")), 1, flat.hex())
        long_cbor = bytes.fromhex("5841") + bytes(65)
        patched = flat.replace(
            bytes.fromhex("02410000"), bytes([len(long_cbor)]) + long_cbor + b"\x00"
        )
        # well-formed apart from the 64 byte limit, which upstream enforces when decoding scripts
        self.assertEqual(data_from_cbor(long_cbor), PlutusByteString(bytes(65)))
        with self.assertRaises(ValueError):
            unflatten(cbor2.dumps(patched))
        self.assertEqual(unflatten(cbor2.dumps(flat)).term, PlutusByteString(b"\x00"))

    def test_data_builtins_reject_non_data_lists(self):
        # the argument types are [(Data, Data)] / [Data], other element types fail when unlifting
        for src in (
            "[(builtin mapData) (con (list (pair unit unit)) [((), ())])]",
            "[(builtin listData) (con (list unit) [()])]",
            "[(builtin listData) (con (list unit) [])]",
            "[[(builtin constrData) (con integer 0)] (con (list integer) [1])]",
        ):
            self.assertIsInstance(run(src), Exception, src)
