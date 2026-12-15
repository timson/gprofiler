#
# Copyright (C) 2022 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""
Lightweight, zero-dependency Rust symbol demangler (v0 RFC 2603 and legacy `_ZN...E`).

Used as a fallback in `collapse_stack` when `perf` is linked against an older `libiberty`
that does not demangle Rust v0 (`_R...`) or legacy Rust (`_ZN...17h<16hex>E`) symbols.
"""

import functools
import re
from typing import Dict, List, Optional, Tuple

_RUST_LEGACY_HASH_RE = re.compile(r"^h[0-9a-f]{16}$")
_RUST_LEGACY_ESCAPES: Dict[str, str] = {
    "$SP$": "@",
    "$BP$": "*",
    "$RF$": "&",
    "$LT$": "<",
    "$GT$": ">",
    "$LP$": "(",
    "$RP$": ")",
    "$C$": ",",
}
_RUST_LEGACY_UNICODE_RE = re.compile(r"\$u([0-9a-fA-F]+)\$")
_RUST_LEGACY_ESCAPE_RE = re.compile(r"\$(?:SP|BP|RF|LT|GT|LP|RP|C)\$")

_V0_BASIC_TYPES: Dict[str, str] = {
    "a": "i8",
    "b": "bool",
    "c": "char",
    "d": "f64",
    "e": "str",
    "f": "f32",
    "h": "u8",
    "i": "isize",
    "j": "usize",
    "l": "i32",
    "m": "u32",
    "n": "i128",
    "o": "u128",
    "p": "_",
    "s": "i16",
    "t": "u16",
    "u": "()",
    "v": "...",
    "x": "i64",
    "y": "u64",
    "z": "!",
}

_MAX_DEMANGLE_DEPTH = 64


def _decode_rust_legacy_component(comp: str) -> str:
    if comp.startswith("_$"):
        comp = comp[1:]
    comp = _RUST_LEGACY_ESCAPE_RE.sub(lambda m: _RUST_LEGACY_ESCAPES[m.group(0)], comp)
    comp = _RUST_LEGACY_UNICODE_RE.sub(lambda m: chr(int(m.group(1), 16)), comp)
    comp = comp.replace("..", "::")
    return comp


def _demangle_rust_legacy(sym: str) -> Optional[str]:
    """Demangle legacy Rust symbols of the form `_ZN<len><part>...17h<16hex>E`."""
    if not (sym.startswith("_ZN") and sym.endswith("E")):
        return None

    idx = 3
    end = len(sym) - 1
    parts: List[str] = []
    while idx < end:
        num_start = idx
        while idx < end and sym[idx].isdigit():
            idx += 1
        if idx == num_start:
            return None
        length = int(sym[num_start:idx])
        if idx + length > end:
            return None
        parts.append(sym[idx : idx + length])
        idx += length

    if not parts:
        return None

    # Only demangle as legacy Rust if it ends with a Rust disambiguator hash (`17h<16hex>`),
    # so C++ `_ZN...E` symbols that perf intentionally left mangled are untouched.
    if not _RUST_LEGACY_HASH_RE.match(parts[-1]):
        return None

    # Strip the trailing hash for cleaner flamegraph grouping (like rustc-demangle `{:#}`).
    decoded = [_decode_rust_legacy_component(p) for p in parts[:-1]]
    return "::".join(decoded) if decoded else None


class _V0Parser:
    """Minimal RFC 2603 Rust v0 symbol demangler."""

    def __init__(self, data: str) -> None:
        self.data = data
        self.pos = 0
        self.end = len(data)

    def _peek(self) -> str:
        return self.data[self.pos] if self.pos < self.end else ""

    def _eat(self, ch: str) -> bool:
        if self.pos < self.end and self.data[self.pos] == ch:
            self.pos += 1
            return True
        return False

    def _next(self) -> str:
        if self.pos >= self.end:
            raise ValueError("unexpected end of symbol")
        ch = self.data[self.pos]
        self.pos += 1
        return ch

    def _parse_decimal(self) -> int:
        if self.pos >= self.end or not self.data[self.pos].isdigit():
            raise ValueError("expected decimal")
        if self.data[self.pos] == "0":
            self.pos += 1
            return 0
        start = self.pos
        while self.pos < self.end and self.data[self.pos].isdigit():
            self.pos += 1
        return int(self.data[start : self.pos])

    def _parse_base62(self) -> int:
        if self._eat("_"):
            return 0
        val = 0
        while self.pos < self.end:
            ch = self._next()
            if ch == "_":
                return val + 1
            if "0" <= ch <= "9":
                digit = ord(ch) - ord("0")
            elif "a" <= ch <= "z":
                digit = 10 + ord(ch) - ord("a")
            elif "A" <= ch <= "Z":
                digit = 36 + ord(ch) - ord("A")
            else:
                raise ValueError(f"invalid base62 char: {ch}")
            val = val * 62 + digit
        raise ValueError("unterminated base62")

    def _parse_opt_disambiguator(self) -> int:
        if self._eat("s"):
            return self._parse_base62()
        return 0

    def _parse_ident(self) -> Tuple[int, str]:
        is_punycode = self._eat("u")
        length = self._parse_decimal()
        self._eat("_")
        if self.pos + length > self.end:
            raise ValueError("identifier length out of bounds")
        raw = self.data[self.pos : self.pos + length]
        self.pos += length
        if is_punycode:
            try:
                # RFC 2603 uses `_` as the punycode delimiter instead of `-`.
                puny = raw.replace("_", "-")
                ident = puny.encode("ascii").decode("punycode")
            except Exception:
                ident = raw
        else:
            ident = raw
        return (1 if is_punycode else 0), ident

    def _parse_backref(self, depth: int, parser_fn_name: str) -> str:
        target = self._parse_base62()
        if target >= self.pos:
            raise ValueError("invalid forward backreference")
        saved = self.pos
        self.pos = target
        try:
            if parser_fn_name == "path":
                return self.parse_path(depth + 1)
            if parser_fn_name == "type":
                return self.parse_type(depth + 1)
            return self.parse_const(depth + 1)
        finally:
            self.pos = saved

    def parse_path(self, depth: int = 0) -> str:
        if depth > _MAX_DEMANGLE_DEPTH:
            raise ValueError("max demangle depth exceeded")
        tag = self._next()
        if tag == "C":
            self._parse_opt_disambiguator()
            _, ident = self._parse_ident()
            return ident
        if tag == "M":
            self._parse_opt_disambiguator()
            self.parse_path(depth + 1)  # impl-path (ignored in display)
            ty = self.parse_type(depth + 1)
            return f"<{ty}>"
        if tag == "X":
            self._parse_opt_disambiguator()
            self.parse_path(depth + 1)
            ty = self.parse_type(depth + 1)
            trait = self.parse_path(depth + 1)
            return f"<{ty} as {trait}>"
        if tag == "Y":
            ty = self.parse_type(depth + 1)
            trait = self.parse_path(depth + 1)
            return f"<{ty} as {trait}>"
        if tag == "N":
            ns = self._next()
            parent = self.parse_path(depth + 1)
            disamb = self._parse_opt_disambiguator()
            _, ident = self._parse_ident()
            if ns == "C":
                suffix = f"{{closure#{disamb}}}" if not ident else f"{{closure:{ident}#{disamb}}}"
                return f"{parent}::{suffix}"
            if ns == "S":
                return f"{parent}::{{shim:{ident}#{disamb}}}"
            if not ident:
                return parent
            return f"{parent}::{ident}"
        if tag == "I":
            base = self.parse_path(depth + 1)
            args: List[str] = []
            while not self._eat("E"):
                args.append(self.parse_generic_arg(depth + 1))
            if args:
                return f"{base}<{', '.join(args)}>"
            return base
        if tag == "B":
            return self._parse_backref(depth, "path")
        raise ValueError(f"unknown path tag: {tag}")

    def parse_generic_arg(self, depth: int) -> str:
        if self._eat("L"):
            self._parse_base62()
            return "'_"
        if self._eat("K"):
            return self.parse_const(depth + 1)
        return self.parse_type(depth + 1)

    def parse_type(self, depth: int = 0) -> str:
        if depth > _MAX_DEMANGLE_DEPTH:
            raise ValueError("max demangle depth exceeded")
        ch = self._peek()
        if ch in _V0_BASIC_TYPES:
            self._next()
            return _V0_BASIC_TYPES[ch]
        tag = self._next()
        if tag == "A":
            elem = self.parse_type(depth + 1)
            length = self.parse_const(depth + 1)
            return f"[{elem}; {length}]"
        if tag == "S":
            elem = self.parse_type(depth + 1)
            return f"[{elem}]"
        if tag == "T":
            elems: List[str] = []
            while not self._eat("E"):
                elems.append(self.parse_type(depth + 1))
            if len(elems) == 1:
                return f"({elems[0]},)"
            return f"({', '.join(elems)})"
        if tag == "R":
            if self._eat("L"):
                self._parse_base62()
            return f"&{self.parse_type(depth + 1)}"
        if tag == "Q":
            if self._eat("L"):
                self._parse_base62()
            return f"&mut {self.parse_type(depth + 1)}"
        if tag == "P":
            return f"*const {self.parse_type(depth + 1)}"
        if tag == "O":
            return f"*mut {self.parse_type(depth + 1)}"
        if tag == "F":
            if self._eat("G"):
                self._parse_base62()
            unsafe_prefix = "unsafe " if self._eat("U") else ""
            abi_prefix = ""
            if self._eat("K"):
                if self._eat("C"):
                    abi_prefix = 'extern "C" '
                else:
                    _, abi = self._parse_ident()
                    abi_prefix = f'extern "{abi.replace("_", "-")}" '
            params: List[str] = []
            while not self._eat("E"):
                params.append(self.parse_type(depth + 1))
            ret = self.parse_type(depth + 1)
            ret_str = "" if ret == "()" else f" -> {ret}"
            return f"{unsafe_prefix}{abi_prefix}fn({', '.join(params)}){ret_str}"
        if tag == "D":
            traits: List[str] = []
            if self._eat("G"):
                self._parse_base62()
            while not self._eat("E"):
                trait = self.parse_path(depth + 1)
                bindings: List[str] = []
                while self._eat("p"):
                    _, bname = self._parse_ident()
                    bty = self.parse_type(depth + 1)
                    bindings.append(f"{bname} = {bty}")
                if bindings:
                    traits.append(f"{trait}<{', '.join(bindings)}>")
                else:
                    traits.append(trait)
            if self._eat("L"):
                self._parse_base62()
            return f"dyn {' + '.join(traits)}"
        if tag == "B":
            return self._parse_backref(depth, "type")
        # Otherwise it's a named type (path)
        self.pos -= 1
        return self.parse_path(depth + 1)

    def parse_const(self, depth: int = 0) -> str:
        if depth > _MAX_DEMANGLE_DEPTH:
            raise ValueError("max demangle depth exceeded")
        tag = self._next()
        if tag == "p":
            return "_"
        if tag == "B":
            return self._parse_backref(depth, "const")
        # Basic typed const literal: <basic-type><hex>_
        if tag in _V0_BASIC_TYPES:
            neg = self._eat("n")
            start = self.pos
            while self.pos < self.end and self.data[self.pos] != "_":
                self.pos += 1
            hex_str = self.data[start : self.pos]
            if not self._eat("_"):
                raise ValueError("unterminated const")
            val = int(hex_str, 16) if hex_str else 0
            return f"-{val}" if neg else str(val)
        raise ValueError(f"unknown const tag: {tag}")


def _demangle_rust_v0(sym: str) -> Optional[str]:
    if not sym.startswith("_R"):
        return None
    # Strip optional compiler suffix (e.g., `.llvm.123456`)
    dot_idx = sym.find(".")
    core = sym[2:dot_idx] if dot_idx != -1 else sym[2:]
    if not core:
        return None
    try:
        parser = _V0Parser(core)
        result = parser.parse_path(0)
        # Optional instantiating crate path may follow; ignore if present
        if parser.pos < parser.end:
            parser.parse_path(0)
        if parser.pos != parser.end:
            return None
        return result
    except Exception:
        return None


@functools.lru_cache(maxsize=8192)
def demangle_symbol(sym: str) -> str:
    """
    Demangle Rust v0 (`_R...`) and legacy Rust (`_ZN...17h<16hex>E`) symbols.
    Returns the original symbol unchanged if it is not a mangled Rust symbol or cannot be parsed.
    """
    if sym.startswith("_R"):
        demangled = _demangle_rust_v0(sym)
        if demangled:
            return demangled
    elif sym.startswith("_ZN") and sym.endswith("E"):
        demangled = _demangle_rust_legacy(sym)
        if demangled:
            return demangled
    return sym
