"""
Computes the size of flat encodings without building them.

`bound_flat_length(term)` is equal to `len(flatten(bind_variables(term)))`, but only counts bits:
no copies of the term are made, de Bruijn indices are computed on the fly and the encoders of
constants and builtins write into a counter. A substitution `term[name := value]` can be applied
virtually, i.e. without constructing the substituted term.
"""

import typing

from .ast import (
    AST,
    Apply,
    BuiltIn,
    Case,
    Constant,
    Constr,
    Delay,
    Error,
    ForcedBuiltIn,
    Force,
    Lambda,
    Variable,
)
from .flat_encoder import BitWriter, FlatEncodingVisitor, zigzag


class UnsupportedTerm(ValueError):
    """The term contains nodes for which the size computation is not implemented"""


def _int_bits(i: int, signed: bool) -> int:
    """Number of bits of BitWriter.write_int"""
    zigzagged = zigzag(int(i), signed)
    n_bits = max(zigzagged.bit_length(), 1)
    return 8 * ((n_bits + 6) // 7)


class BitCounter(BitWriter):
    """A BitWriter that only counts the bits written"""

    def write(self, bit_chars):
        self._n += len(bit_chars)

    def write_fixed_width_int(self, i: int, width: int):
        self._n += max(max(i.bit_length(), 1), width)

    def write_bytes(self, byts: bytes):
        self.pad_to_byte_boundary(True)
        n = len(byts)
        self._n += 8 * ((n + 254) // 255) + 8 * n + 8

    def write_int(self, i: int, signed: bool):
        assert signed or i >= 0, f"Tried to encode unsigned int {i} but is negative"
        self._n += _int_bits(i, signed)

    def pad_to_byte_boundary(self, force=False):
        if self._n % 8 != 0:
            self._n += 8 - self._n % 8
        elif force:
            self._n += 8

    def finalize(self, force=True):
        raise NotImplementedError("A BitCounter can not produce bytes")


def _cbor_bytes_length(n: int) -> int:
    """Length of the CBOR encoding of a bytestring of length n"""
    if n < 24:
        return n + 1
    if n < 2**8:
        return n + 2
    if n < 2**16:
        return n + 3
    if n < 2**32:
        return n + 5
    return n + 9


# nodes without subterms, encoded by the FlatEncodingVisitor
_LEAVES = (Constant, ForcedBuiltIn, Error)


class _VirtualTerm:
    """
    Traversals of `term[name := value]` (if name is given) in the order of the generic visitors
    """

    def __init__(
        self, term: AST, name: typing.Optional[str], value: typing.Optional[AST]
    ):
        self.term = term
        self.name = name
        self.value = value

    def unbound_variables(self) -> set:
        """The set computed by UnboundVariableVisitor (same insertion order, hence same iteration order)"""
        scope = []
        unbound = set()

        def visit(node: AST, subst: bool):
            node_type = type(node)
            if node_type is Variable:
                if subst and self.name is not None and node.name == self.name:
                    visit(self.value, False)
                elif node.name not in scope:
                    unbound.add(node.name)
            elif node_type is Lambda:
                scope.append(node.var_name)
                visit(node.term, subst)
                scope.pop()
            elif node_type is Apply:
                visit(node.f, subst)
                visit(node.x, subst)
            elif node_type is Delay or node_type is Force:
                visit(node.term, subst)
            elif node_type is Constr:
                for f in node.fields:
                    visit(f, subst)
            elif node_type is Case:
                visit(node.scrutinee, subst)
                for b in node.branches:
                    visit(b, subst)
            elif isinstance(node, _LEAVES):
                pass
            else:
                raise UnsupportedTerm(node_type.__name__)

        visit(self.term, True)
        return unbound

    def bits(self, wrappers: typing.List[str], leaf_cache: dict) -> int:
        """
        Number of bits of the flat encoding of the term wrapped in lambdas binding the wrappers
        (the first wrapper is the innermost lambda, as in bind_variables)
        """
        counter = BitCounter()
        counter.write("0010" * len(wrappers))
        leaf_encoder = FlatEncodingVisitor(counter)

        def visit_leaf(node: AST):
            if type(node) is BuiltIn:
                counter._n += 4 + max(node.builtin.value.bit_length(), 7)
                return
            # the size of a leaf only depends on the offset modulo 8 (byte-aligned bytestrings)
            offset = counter._n % 8
            key = (id(node), offset)
            cached = leaf_cache.get(key)
            if cached is None or cached[0] is not node:
                start = counter._n
                leaf_encoder.visit(node)
                # keep a reference to the node such that its id is not reused
                leaf_cache[key] = (node, counter._n - start)
            else:
                counter._n += cached[1]

        # name -> binder depths (innermost last), the wrappers have depths 0, -1, -2, ...
        binders = {}
        for i, w in enumerate(wrappers):
            binders.setdefault(w, []).insert(0, -i)
        depth = 0

        def visit(node: AST, subst: bool):
            nonlocal depth
            node_type = type(node)
            if node_type is Variable:
                if subst and self.name is not None and node.name == self.name:
                    visit(self.value, False)
                    return
                counter._n += 4 + _int_bits(depth - binders[node.name][-1] + 1, False)
            elif node_type is Lambda:
                counter._n += 4
                depth += 1
                binders.setdefault(node.var_name, []).append(depth)
                visit(node.term, subst)
                binders[node.var_name].pop()
                depth -= 1
            elif node_type is Apply:
                counter._n += 4
                visit(node.f, subst)
                visit(node.x, subst)
            elif node_type is Delay or node_type is Force:
                counter._n += 4
                visit(node.term, subst)
            elif node_type is Constr:
                counter._n += 4
                counter.write_int(node.tag, False)
                for f in node.fields:
                    counter._n += 1
                    visit(f, subst)
                counter._n += 1
            elif node_type is Case:
                counter._n += 4
                visit(node.scrutinee, subst)
                for b in node.branches:
                    counter._n += 1
                    visit(b, subst)
                counter._n += 1
            elif isinstance(node, _LEAVES):
                visit_leaf(node)
            else:
                raise UnsupportedTerm(node_type.__name__)

        visit(self.term, True)
        return counter.length


def bound_flat_length(
    term: AST,
    name: typing.Optional[str] = None,
    value: typing.Optional[AST] = None,
    leaf_cache: typing.Optional[dict] = None,
) -> int:
    """
    len(flatten(bind_variables(term[name := value]))), where the substitution replaces
    every variable called name (like pre_apply_args.Substitute).
    The leaf cache can be shared between calls to avoid re-encoding constants.
    """
    virtual = _VirtualTerm(term, name, value)
    wrappers = list(virtual.unbound_variables())
    bits = virtual.bits(wrappers, {} if leaf_cache is None else leaf_cache)
    # finalize pads to the byte boundary (adding a full byte if aligned)
    return _cbor_bytes_length(bits // 8 + 1)


class _Summary:
    """Facts about a subterm that do not depend on its context"""

    __slots__ = (
        "node",
        "mask",
        "free",
        "max_free_depth",
        "valid",
        "bits_offset",
        "bits",
        "more_bits",
    )

    def __init__(self, node, mask, free, max_free_depth, valid):
        # the node, keeps its id from being reused while the summary exists
        self.node = node
        # bit mask of the (hashes of the) names of all variables in the subterm
        self.mask = mask
        # names of the free variables of the subterm in the order of their first occurrence
        # (as visited by the generic visitors)
        self.free: typing.Tuple[str, ...] = free
        # maximum number of lambdas in the subterm above a free variable (-1 if there are none)
        self.max_free_depth = max_free_depth
        # whether all variables bound in the subterm have de Bruijn indices < 128
        self.valid = valid
        # bits of the encoding at an offset modulo 8 (if all free variables have indices < 128),
        # the first computed offset is stored in slots, further ones in a dict
        self.bits_offset = -1
        self.bits = 0
        self.more_bits = None

    def get_bits(self, offset: int) -> typing.Optional[int]:
        if self.bits_offset == offset:
            return self.bits
        if self.more_bits is not None:
            return self.more_bits.get(offset)
        return None

    def set_bits(self, offset: int, bits: int):
        if self.bits_offset == -1:
            self.bits_offset, self.bits = offset, bits
        else:
            if self.more_bits is None:
                self.more_bits = {}
            self.more_bits[offset] = bits


# de Bruijn indices below this bound are encoded in 8 bits
_SHORT_INDEX_BOUND = 128


def _name_bit(name: str) -> int:
    return 1 << (hash(name) & 63)


def _merge_free(a: typing.Tuple[str, ...], b: typing.Tuple[str, ...]):
    if not b or a == b:
        return a
    if not a:
        return b
    seen = set(a)
    return a + tuple(n for n in b if n not in seen)


class FlatSizer:
    """
    Computes bound_flat_length with summaries of subterms that are shared between calls,
    such that mostly only the parts of a term that contain the substituted variable are traversed.
    The terms must not be mutated while the sizer is in use.
    """

    def __init__(self):
        self.summaries: typing.Dict[int, _Summary] = {}

    def _store(self, node: AST, mask, free, max_free_depth, valid) -> _Summary:
        s = _Summary(node, mask, free, max_free_depth, valid)
        self.summaries[id(node)] = s
        return s

    def summary(self, node: AST) -> _Summary:
        s = self.summaries.get(id(node))
        if s is not None and s.node is node:
            return s
        node_type = type(node)
        if node_type is Variable:
            return self._store(node, _name_bit(node.name), (node.name,), 0, True)
        if node_type is Lambda:
            c = self.summary(node.term)
            var = node.var_name
            free = tuple(n for n in c.free if n != var) if var in c.free else c.free
            valid = c.valid and (
                var not in c.free or c.max_free_depth + 1 < _SHORT_INDEX_BOUND
            )
            return self._store(
                node,
                c.mask,
                free,
                c.max_free_depth + 1 if free else -1,
                valid,
            )
        if node_type is Delay or node_type is Force:
            c = self.summary(node.term)
            return self._store(node, c.mask, c.free, c.max_free_depth, c.valid)
        if node_type in (Apply, Constr, Case):
            if node_type is Apply:
                children = (node.f, node.x)
            elif node_type is Constr:
                children = node.fields
            else:
                children = [node.scrutinee, *node.branches]
            mask, free, max_free_depth, valid = 0, (), -1, True
            for child in children:
                c = self.summary(child)
                mask |= c.mask
                free = _merge_free(free, c.free)
                if c.max_free_depth > max_free_depth:
                    max_free_depth = c.max_free_depth
                valid = valid and c.valid
            return self._store(node, mask, free, max_free_depth, valid)
        if isinstance(node, _LEAVES):
            return self._store(node, 0, (), -1, True)
        raise UnsupportedTerm(node_type.__name__)

    def summary_bits(self, node: AST, offset: int) -> int:
        """Bits of the encoding starting at the offset (mod 8), if all free variables have indices < 128"""
        s = self.summary(node)
        bits = s.get_bits(offset)
        if bits is not None:
            return bits
        node_type = type(node)
        if node_type is Variable:
            bits = 12
        elif node_type is Lambda or node_type is Delay or node_type is Force:
            bits = 4 + self.summary_bits(node.term, (offset + 4) % 8)
        elif node_type is Apply:
            bits = 4
            bits += self.summary_bits(node.f, (offset + bits) % 8)
            bits += self.summary_bits(node.x, (offset + bits) % 8)
        elif node_type is Constr:
            bits = 4 + _int_bits(node.tag, False)
            for f in node.fields:
                bits += 1
                bits += self.summary_bits(f, (offset + bits) % 8)
            bits += 1
        elif node_type is Case:
            bits = 4
            bits += self.summary_bits(node.scrutinee, (offset + bits) % 8)
            for b in node.branches:
                bits += 1
                bits += self.summary_bits(b, (offset + bits) % 8)
            bits += 1
        elif node_type is BuiltIn:
            bits = 4 + max(node.builtin.value.bit_length(), 7)
        else:
            # the size of a leaf only depends on the offset modulo 8 (byte-aligned bytestrings)
            counter = BitCounter()
            counter._n = offset
            FlatEncodingVisitor(counter).visit(node)
            bits = counter._n - offset
        s.set_bits(offset, bits)
        return bits

    def bound_flat_length(
        self,
        term: AST,
        name: typing.Optional[str] = None,
        value: typing.Optional[AST] = None,
    ) -> int:
        """Equal to bound_flat_length(term, name, value)"""
        name_bit = _name_bit(name) if name is not None else 0

        def unaffected(node: AST, subst: bool) -> bool:
            # the subterm does not contain the substituted variable
            return not subst or not (self.summary(node).mask & name_bit)

        # pass 1: the free variables of term[name := value], inserted into the set in the same order
        # as by UnboundVariableVisitor (hence the set has the same iteration order)
        unbound = set()
        scope = {}

        def visit_free(node: AST, subst: bool):
            node_type = type(node)
            if node_type is Variable:
                if subst and node.name == name:
                    visit_free(value, False)
                elif not scope.get(node.name):
                    unbound.add(node.name)
                return
            if unaffected(node, subst):
                for n in self.summary(node).free:
                    if not scope.get(n):
                        unbound.add(n)
                return
            if node_type is Lambda:
                scope[node.var_name] = scope.get(node.var_name, 0) + 1
                visit_free(node.term, subst)
                scope[node.var_name] -= 1
            elif node_type is Apply:
                visit_free(node.f, subst)
                visit_free(node.x, subst)
            elif node_type is Delay or node_type is Force:
                visit_free(node.term, subst)
            elif node_type is Constr:
                for f in node.fields:
                    visit_free(f, subst)
            elif node_type is Case:
                visit_free(node.scrutinee, subst)
                for b in node.branches:
                    visit_free(b, subst)
            # leaves never contain the variable, they are unaffected

        visit_free(term, True)
        wrappers = list(unbound)

        # pass 2: the bits, wrapped in lambdas binding the free variables (the first is the innermost)
        bits = 4 * len(wrappers)
        # name -> binder depths (innermost last), the wrappers have depths 0, -1, -2, ...
        binders = {w: [-i] for i, w in enumerate(wrappers)}
        depth = 0

        def short_indices(s: _Summary) -> bool:
            # all variables of the subterm have indices < 128 at the current depth
            if not s.valid:
                return False
            if not s.free:
                return True
            # index of a free variable = lambdas above it in the subterm + distance to its binder
            max_distance = depth + 1 - min(binders[v][-1] for v in s.free)
            return s.max_free_depth + max_distance < _SHORT_INDEX_BOUND

        def visit_bits(node: AST, subst: bool):
            nonlocal bits, depth
            node_type = type(node)
            if node_type is Variable:
                if subst and node.name == name:
                    visit_bits(value, False)
                    return
                bits += 4 + _int_bits(depth - binders[node.name][-1] + 1, False)
                return
            if unaffected(node, subst):
                s = self.summary(node)
                if short_indices(s):
                    bits += self.summary_bits(node, bits % 8)
                    return
            if node_type is Lambda:
                bits += 4
                depth += 1
                binders.setdefault(node.var_name, []).append(depth)
                visit_bits(node.term, subst)
                binders[node.var_name].pop()
                depth -= 1
            elif node_type is Apply:
                bits += 4
                visit_bits(node.f, subst)
                visit_bits(node.x, subst)
            elif node_type is Delay or node_type is Force:
                bits += 4
                visit_bits(node.term, subst)
            elif node_type is Constr:
                bits += 4 + _int_bits(node.tag, False)
                for f in node.fields:
                    bits += 1
                    visit_bits(f, subst)
                bits += 1
            elif node_type is Case:
                bits += 4
                visit_bits(node.scrutinee, subst)
                for b in node.branches:
                    bits += 1
                    visit_bits(b, subst)
                bits += 1
            else:
                bits += self.summary_bits(node, bits % 8)

        visit_bits(term, True)
        return _cbor_bytes_length(bits // 8 + 1)
