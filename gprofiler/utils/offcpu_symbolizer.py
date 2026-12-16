#
# Copyright (C) 2026 gProfiler Contributors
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
Symbolizer and parser for raw eBPF off-CPU profiler dumps.

Resolves:
- Kernel IPs via `/proc/kallsyms` (`<symbol>_[k]`)
- User IPs via `/proc/<pid>/maps` + ELF64 `.symtab`/`.dynsym` (with automatic
  fallback to Go `.gopclntab` for stripped Go binaries and `/tmp/perf-<pid>.map`
  for JIT runtimes) + Rust v0/legacy symbol demangling.
"""

import array
import bisect
import functools
import os
import struct
import threading
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from granulate_utils.linux.ns import get_process_nspid

from gprofiler.gprofiler_types import ProcessToStackSampleCounters, StackToSampleCount
from gprofiler.log import get_logger_adapter
from gprofiler.utils.demangle import demangle_symbol
from gprofiler.utils.go_symbols import (
    GoPclntabIndex,
    _read_cstring_at,
    parse_gopclntab,
    parse_gopclntab_header,
    resolve_gopclntab_from_file,
)

logger = get_logger_adapter(__name__)

_ELF_MAGIC = b"\x7fELF"
_ELFCLASS64 = 2
_ELFDATA2LSB = 1
_ELFDATA2MSB = 2
_ET_EXEC = 2
_ET_DYN = 3
_PT_LOAD = 1
_PF_X = 1
_SHT_SYMTAB = 2
_SHT_DYNSYM = 11
_STT_FUNC = 2
_STT_GNU_IFUNC = 10
_MAX_SYMTAB_BYTES = 256 * 1024 * 1024
_SYMTAB_STREAM_CHUNK_BYTES = 1024 * 1024
_ELF_VADDR_CACHE_MAX_ENTRIES = 65_536


@dataclass(frozen=True)
class ElfBinaryIndex:
    """Compact ELF64 section metadata (~200 bytes) for streaming/seek symbol resolution."""

    endian: str
    is_pie: bool
    exec_vaddr_minus_offset: int
    # Ordered with .symtab before .dynsym:
    # (sh_offset, sh_size, sh_entsize, str_off, str_size, is_symtab)
    sym_sections: Tuple[Tuple[int, int, int, int, int, bool], ...]
    gopclntab: Optional[GoPclntabIndex]


@dataclass(frozen=True)
class AddressMapEntry:
    start: int
    end: int
    file_offset: int
    path: str


@dataclass(frozen=True)
class ElfSymbolTable:
    starts: Tuple[int, ...]
    ends: Tuple[int, ...]
    names: Tuple[str, ...]
    is_pie: bool
    exec_vaddr_minus_offset: int

    def lookup(self, elf_vaddr: int) -> Optional[str]:
        idx = bisect.bisect_right(self.starts, elf_vaddr) - 1
        if idx < 0:
            return None
        end = self.ends[idx]
        if end == 0:
            # Symbol with unknown size: accept if within a reasonable 64 KiB bound before next symbol.
            next_start = self.starts[idx + 1] if idx + 1 < len(self.starts) else self.starts[idx] + 65536
            if elf_vaddr < next_start:
                return self.names[idx]
            return None
        if elf_vaddr < end:
            return self.names[idx]
        return None


def _parse_kallsyms_lines_compact(lines: Iterable[str]) -> Tuple["array.array[int]", "array.array[int]", bytes]:
    """
    Stream-parse `/proc/kallsyms` lines into compact native arrays:
    - `addrs`: `array('Q')` (8 bytes per symbol)
    - `offsets`: `array('I')` (4 bytes per symbol, length = len(addrs) + 1)
    - `names_blob`: single packed UTF-8 `bytes` buffer

    Uses ~4 MiB total for ~150k kernel symbols instead of ~35 MiB of Python tuples/strings.
    """
    entries: List[Tuple[int, bytes]] = []
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        sym_type = parts[1]
        if sym_type not in ("t", "T", "w", "W"):
            continue
        try:
            addr = int(parts[0], 16)
        except ValueError:
            continue
        if addr == 0:
            continue
        entries.append((addr, parts[2].encode("utf-8", errors="replace")))

    if not entries:
        return array.array("Q"), array.array("I", [0]), b""

    entries.sort(key=lambda item: item[0])
    addrs = array.array("Q")
    offsets = array.array("I", [0])
    blob = bytearray()
    for addr, name_bytes in entries:
        addrs.append(addr)
        blob.extend(name_bytes)
        offsets.append(len(blob))
    return addrs, offsets, bytes(blob)


def parse_kallsyms_text(text: str) -> Tuple[Tuple[int, ...], Tuple[str, ...]]:
    """Parse `/proc/kallsyms` text into sorted `(addresses, names)` tuples."""
    addrs, offsets, blob = _parse_kallsyms_lines_compact(text.splitlines())
    if not addrs:
        return (), ()
    names = tuple(blob[offsets[i] : offsets[i + 1]].decode("utf-8", errors="replace") for i in range(len(addrs)))
    return tuple(addrs), names


class KernelSymbolizer:
    """Resolves kernel instruction pointers using compact `/proc/kallsyms` arrays."""

    def __init__(
        self,
        addrs: Union[Sequence[int], "array.array[int]"] = (),
        names: Sequence[str] = (),
        *,
        _offsets: Optional["array.array[int]"] = None,
        _names_blob: Optional[bytes] = None,
    ) -> None:
        if _offsets is not None and _names_blob is not None:
            self._addrs: "array.array[int]" = addrs if isinstance(addrs, array.array) else array.array("Q", addrs)
            self._offsets = _offsets
            self._names_blob = _names_blob
        else:
            self._addrs = array.array("Q", addrs)
            offsets = array.array("I", [0])
            blob = bytearray()
            for name in names:
                blob.extend(name.encode("utf-8", errors="replace"))
                offsets.append(len(blob))
            self._offsets = offsets
            self._names_blob = bytes(blob)

    @classmethod
    def from_proc(cls, kallsyms_path: str = "/proc/kallsyms") -> "KernelSymbolizer":
        try:
            with open(kallsyms_path, "r", encoding="utf-8", errors="replace") as f:
                addrs, offsets, blob = _parse_kallsyms_lines_compact(f)
            return cls(addrs, _offsets=offsets, _names_blob=blob)
        except OSError:
            logger.debug(f"Could not read {kallsyms_path} for kernel symbolization", exc_info=True)
            return cls()

    def resolve(self, ip: int) -> str:
        if not self._addrs:
            return "[unknown]_[k]"
        idx = bisect.bisect_right(self._addrs, ip) - 1
        if idx < 0:
            return "[unknown]_[k]"
        # Guard against wildly out-of-range addresses past the last kernel symbol.
        if idx == len(self._addrs) - 1 and ip - self._addrs[idx] > 0x100000:
            return "[unknown]_[k]"
        sym_name = self._names_blob[self._offsets[idx] : self._offsets[idx + 1]].decode("utf-8", errors="replace")
        return f"{sym_name}_[k]"


def parse_elf64_symbols(file_path: str) -> Optional[ElfSymbolTable]:
    """
    Parse function symbols from an ELF64 binary or shared library (`.symtab`, `.dynsym`,
    and `.gopclntab` fallback for stripped Go binaries).
    """
    try:
        with open(file_path, "rb") as f:
            ehdr = f.read(64)
            if len(ehdr) < 64 or ehdr[:4] != _ELF_MAGIC:
                return None
            if ehdr[4] != _ELFCLASS64 or ehdr[5] not in (_ELFDATA2LSB, _ELFDATA2MSB):
                return None

            endian = "<" if ehdr[5] == _ELFDATA2LSB else ">"
            e_type = struct.unpack_from(f"{endian}H", ehdr, 16)[0]
            if e_type not in (_ET_EXEC, _ET_DYN):
                return None

            e_phoff, e_shoff = struct.unpack_from(f"{endian}QQ", ehdr, 32)
            e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(f"{endian}HHHHH", ehdr, 54)

            # Determine virtual-to-file offset delta for the executable PT_LOAD segment.
            exec_vaddr_minus_offset = 0
            if e_phoff > 0 and e_phnum > 0 and e_phentsize >= 56:
                f.seek(e_phoff)
                ph_table = f.read(e_phentsize * e_phnum)
                for i in range(e_phnum):
                    base = i * e_phentsize
                    if base + 56 > len(ph_table):
                        break
                    p_type, p_flags, p_offset, p_vaddr = struct.unpack_from(f"{endian}IIQQ", ph_table, base)
                    if p_type == _PT_LOAD and (p_flags & _PF_X):
                        exec_vaddr_minus_offset = p_vaddr - p_offset
                        break

            if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64 or e_shstrndx >= e_shnum:
                return None

            f.seek(e_shoff)
            sh_table = f.read(e_shentsize * e_shnum)
            if len(sh_table) < e_shentsize * e_shnum:
                return None

            shstr_base = e_shstrndx * e_shentsize
            shstr_off, shstr_size = struct.unpack_from(f"{endian}QQ", sh_table, shstr_base + 24)
            if shstr_size > 16 * 1024 * 1024:
                return None
            f.seek(shstr_off)
            shstrtab = f.read(shstr_size)

            sym_sections: List[Tuple[int, int, int, int]] = []  # (sh_offset, sh_size, sh_entsize, sh_link)
            text_vaddr = 0
            text_file_offset = 0
            pcln_off = 0
            pcln_size = 0

            for i in range(e_shnum):
                base = i * e_shentsize
                sh_name, sh_type = struct.unpack_from(f"{endian}II", sh_table, base)
                sh_addr, sh_offset, sh_size = struct.unpack_from(f"{endian}QQQ", sh_table, base + 16)
                sh_link = struct.unpack_from(f"{endian}I", sh_table, base + 40)[0]
                sh_entsize = struct.unpack_from(f"{endian}Q", sh_table, base + 56)[0]

                if sh_type in (_SHT_SYMTAB, _SHT_DYNSYM) and sh_entsize >= 24 and 0 < sh_size <= _MAX_SYMTAB_BYTES:
                    sym_sections.append((sh_offset, sh_size, sh_entsize, sh_link))

                if sh_name < len(shstrtab):
                    nul = shstrtab.find(b"\x00", sh_name)
                    sec_name = shstrtab[sh_name:nul] if nul != -1 else shstrtab[sh_name:]
                    if sec_name == b".text":
                        text_vaddr = sh_addr
                        text_file_offset = sh_offset
                    elif sec_name == b".gopclntab":
                        pcln_off = sh_offset
                        pcln_size = sh_size

            # Prefer .symtab/.dynsym first; collect all function symbols.
            entries: Dict[int, Tuple[int, str]] = {}
            for sh_offset, sh_size, sh_entsize, sh_link in sym_sections:
                if sh_link >= e_shnum:
                    continue
                str_base = sh_link * e_shentsize
                str_off, str_size = struct.unpack_from(f"{endian}QQ", sh_table, str_base + 24)
                if str_size == 0 or str_size > _MAX_SYMTAB_BYTES:
                    continue
                f.seek(str_off)
                strtab = f.read(str_size)
                f.seek(sh_offset)
                symdata = f.read(sh_size)
                num_syms = len(symdata) // sh_entsize
                for j in range(num_syms):
                    off = j * sh_entsize
                    st_name, st_info, _st_other, _st_shndx, st_value, st_size = struct.unpack_from(
                        f"{endian}IBBHQQ", symdata, off
                    )
                    if st_value == 0:
                        continue
                    sym_type = st_info & 0x0F
                    if sym_type not in (_STT_FUNC, _STT_GNU_IFUNC):
                        continue
                    if st_name >= len(strtab):
                        continue
                    nul = strtab.find(b"\x00", st_name)
                    raw_name = strtab[st_name:nul] if nul != -1 else strtab[st_name:]
                    if not raw_name:
                        continue
                    name = raw_name.decode("utf-8", errors="replace")
                    end = st_value + st_size if st_size > 0 else 0
                    if st_value not in entries or (entries[st_value][0] == 0 and end > 0):
                        entries[st_value] = (end, name)

            # Fallback to `.gopclntab` for stripped Go binaries (or when .symtab was stripped).
            if pcln_size > 0 and pcln_size <= _MAX_SYMTAB_BYTES and len(entries) < 16:
                f.seek(pcln_off)
                pcln_data = f.read(pcln_size)
                go_symtab = parse_gopclntab(
                    pcln_data,
                    is_pie=(e_type == _ET_DYN),
                    text_vaddr=text_vaddr,
                    text_file_offset=text_file_offset,
                )
                if go_symtab is not None:
                    return ElfSymbolTable(
                        starts=go_symtab.starts,
                        ends=go_symtab.ends,
                        names=go_symtab.names,
                        is_pie=(e_type == _ET_DYN),
                        exec_vaddr_minus_offset=exec_vaddr_minus_offset,
                    )

            if not entries:
                return None

            sorted_starts = sorted(entries.keys())
            starts_tuple = tuple(sorted_starts)
            ends_tuple = tuple(entries[s][0] for s in sorted_starts)
            names_tuple = tuple(entries[s][1] for s in sorted_starts)
            return ElfSymbolTable(
                starts=starts_tuple,
                ends=ends_tuple,
                names=names_tuple,
                is_pie=(e_type == _ET_DYN),
                exec_vaddr_minus_offset=exec_vaddr_minus_offset,
            )
    except OSError:
        return None


_ELF_VADDR_CACHE_LOCK = threading.Lock()
_ELF_VADDR_CACHE: "OrderedDict[Tuple[int, int, int, int], Optional[str]]" = OrderedDict()


def _elf_vaddr_cache_get(key: Tuple[int, int, int, int]) -> Tuple[bool, Optional[str]]:
    with _ELF_VADDR_CACHE_LOCK:
        if key in _ELF_VADDR_CACHE:
            _ELF_VADDR_CACHE.move_to_end(key)
            return True, _ELF_VADDR_CACHE[key]
    return False, None


def _elf_vaddr_cache_set(key: Tuple[int, int, int, int], value: Optional[str]) -> None:
    with _ELF_VADDR_CACHE_LOCK:
        _ELF_VADDR_CACHE[key] = value
        _ELF_VADDR_CACHE.move_to_end(key)
        while len(_ELF_VADDR_CACHE) > _ELF_VADDR_CACHE_MAX_ENTRIES:
            _ELF_VADDR_CACHE.popitem(last=False)


def parse_elf64_index(file_path: str) -> Optional[ElfBinaryIndex]:
    """
    Parse ONLY the ELF64 header, program headers, section headers, and optional `.gopclntab`
    header (~few KB) into a tiny `ElfBinaryIndex` without loading `.symtab`/`.strtab`/`.gopclntab`.
    """
    try:
        with open(file_path, "rb") as f:
            ehdr = f.read(64)
            if len(ehdr) < 64 or ehdr[:4] != _ELF_MAGIC:
                return None
            if ehdr[4] != _ELFCLASS64 or ehdr[5] not in (_ELFDATA2LSB, _ELFDATA2MSB):
                return None

            endian = "<" if ehdr[5] == _ELFDATA2LSB else ">"
            e_type = struct.unpack_from(f"{endian}H", ehdr, 16)[0]
            if e_type not in (_ET_EXEC, _ET_DYN):
                return None

            e_phoff, e_shoff = struct.unpack_from(f"{endian}QQ", ehdr, 32)
            e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(f"{endian}HHHHH", ehdr, 54)

            exec_vaddr_minus_offset = 0
            if e_phoff > 0 and e_phnum > 0 and e_phentsize >= 56:
                f.seek(e_phoff)
                ph_table = f.read(e_phentsize * e_phnum)
                for i in range(e_phnum):
                    base = i * e_phentsize
                    if base + 56 > len(ph_table):
                        break
                    p_type, p_flags, p_offset, p_vaddr = struct.unpack_from(f"{endian}IIQQ", ph_table, base)
                    if p_type == _PT_LOAD and (p_flags & _PF_X):
                        exec_vaddr_minus_offset = p_vaddr - p_offset
                        break

            if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64 or e_shstrndx >= e_shnum:
                return None

            f.seek(e_shoff)
            sh_table = f.read(e_shentsize * e_shnum)
            if len(sh_table) < e_shentsize * e_shnum:
                return None

            shstr_base = e_shstrndx * e_shentsize
            shstr_off, shstr_size = struct.unpack_from(f"{endian}QQ", sh_table, shstr_base + 24)
            if shstr_size > 16 * 1024 * 1024:
                return None
            f.seek(shstr_off)
            shstrtab = f.read(shstr_size)

            symtab_secs: List[Tuple[int, int, int, int, int, bool]] = []
            dynsym_secs: List[Tuple[int, int, int, int, int, bool]] = []
            text_vaddr = 0
            text_file_offset = 0
            pcln_off = 0
            pcln_size = 0

            for i in range(e_shnum):
                base = i * e_shentsize
                sh_name, sh_type = struct.unpack_from(f"{endian}II", sh_table, base)
                sh_addr, sh_offset, sh_size = struct.unpack_from(f"{endian}QQQ", sh_table, base + 16)
                sh_link = struct.unpack_from(f"{endian}I", sh_table, base + 40)[0]
                sh_entsize = struct.unpack_from(f"{endian}Q", sh_table, base + 56)[0]

                if sh_type in (_SHT_SYMTAB, _SHT_DYNSYM) and sh_entsize >= 24 and 0 < sh_size <= _MAX_SYMTAB_BYTES:
                    if sh_link < e_shnum:
                        str_base = sh_link * e_shentsize
                        str_off, str_size = struct.unpack_from(f"{endian}QQ", sh_table, str_base + 24)
                        if str_size > 0:
                            is_symtab = sh_type == _SHT_SYMTAB
                            sec = (sh_offset, sh_size, sh_entsize, str_off, str_size, is_symtab)
                            if is_symtab:
                                symtab_secs.append(sec)
                            else:
                                dynsym_secs.append(sec)

                if sh_name < len(shstrtab):
                    nul = shstrtab.find(b"\x00", sh_name)
                    sec_name = shstrtab[sh_name:nul] if nul != -1 else shstrtab[sh_name:]
                    if sec_name == b".text":
                        text_vaddr = sh_addr
                        text_file_offset = sh_offset
                    elif sec_name == b".gopclntab":
                        pcln_off = sh_offset
                        pcln_size = sh_size

            gopclntab: Optional[GoPclntabIndex] = None
            if pcln_size >= 64:
                f.seek(pcln_off)
                header = f.read(min(128, pcln_size))
                gopclntab = parse_gopclntab_header(
                    header,
                    pcln_off,
                    pcln_size,
                    is_pie=(e_type == _ET_DYN),
                    text_vaddr=text_vaddr,
                    text_file_offset=text_file_offset,
                )

            ordered_secs = tuple(symtab_secs + dynsym_secs)
            if not ordered_secs and gopclntab is None:
                return None

            return ElfBinaryIndex(
                endian=endian,
                is_pie=(e_type == _ET_DYN),
                exec_vaddr_minus_offset=exec_vaddr_minus_offset,
                sym_sections=ordered_secs,
                gopclntab=gopclntab,
            )
    except OSError:
        return None


def batch_resolve_elf64_symbols(
    file_path: str,
    index: ElfBinaryIndex,
    targets: Sequence[int],
) -> Dict[int, Optional[str]]:
    """
    Resolve a batch of ELF virtual addresses in a single low-memory streaming pass (~1 MiB peak RAM):
    - Streams `.symtab` / `.dynsym` in 1 MiB chunks without loading `.strtab` into RAM
    - Reads only the individual NUL-terminated strings for matched addresses
    - Falls back to O(log N) seek-based binary search in `.gopclntab` for any remaining unresolved targets
    """
    sorted_targets = sorted(set(targets))
    results: Dict[int, Optional[str]] = {t: None for t in sorted_targets}
    if not sorted_targets:
        return results

    n_targets = len(sorted_targets)
    min_t = sorted_targets[0]
    max_t = sorted_targets[-1]

    # Per-target best exact match: (priority: 1=.symtab 0=.dynsym, size, str_off, str_size, st_name)
    exact_matches: List[Optional[Tuple[int, int, int, int, int]]] = [None] * n_targets
    # Per-target best unsized match: (priority, st_value, str_off, str_size, st_name)
    unsized_matches: List[Optional[Tuple[int, int, int, int, int]]] = [None] * n_targets
    sym_fmt = f"{index.endian}IBBHQQ"
    exact_symtab_count = 0

    try:
        with open(file_path, "rb") as f:
            for sh_offset, sh_size, sh_entsize, str_off, str_size, is_symtab in index.sym_sections:
                if not is_symtab and exact_symtab_count == n_targets:
                    break
                priority = 1 if is_symtab else 0
                chunk_bytes = max(sh_entsize, (_SYMTAB_STREAM_CHUNK_BYTES // sh_entsize) * sh_entsize)
                remaining = sh_size
                f.seek(sh_offset)

                while remaining >= sh_entsize:
                    to_read = min(chunk_bytes, remaining)
                    to_read -= to_read % sh_entsize
                    chunk = f.read(to_read)
                    if len(chunk) < sh_entsize:
                        break
                    usable = len(chunk) - (len(chunk) % sh_entsize)
                    remaining -= len(chunk)

                    if sh_entsize == 24:
                        sym_iter = struct.iter_unpack(sym_fmt, chunk[:usable])
                    else:
                        sym_iter = (struct.unpack_from(sym_fmt, chunk, off) for off in range(0, usable, sh_entsize))

                    for st_name, st_info, _st_other, _st_shndx, st_value, st_size in sym_iter:
                        if st_value == 0 or st_value > max_t:
                            continue
                        sym_type = st_info & 0x0F
                        if sym_type != _STT_FUNC and sym_type != _STT_GNU_IFUNC:
                            continue
                        if st_name >= str_size:
                            continue

                        if st_size > 0:
                            end = st_value + st_size
                            if end <= min_t:
                                continue
                            pos = bisect.bisect_left(sorted_targets, st_value)
                            while pos < n_targets and sorted_targets[pos] < end:
                                cur = exact_matches[pos]
                                if cur is None or priority > cur[0] or (priority == cur[0] and st_size < cur[1]):
                                    if is_symtab and (cur is None or cur[0] == 0):
                                        exact_symtab_count += 1
                                    exact_matches[pos] = (priority, st_size, str_off, str_size, st_name)
                                pos += 1
                        else:
                            if st_value + 65536 <= min_t:
                                continue
                            pos = bisect.bisect_left(sorted_targets, st_value)
                            while pos < n_targets and sorted_targets[pos] - st_value < 65536:
                                cur_u = unsized_matches[pos]
                                if (
                                    cur_u is None
                                    or priority > cur_u[0]
                                    or (priority == cur_u[0] and st_value > cur_u[1])
                                ):
                                    unsized_matches[pos] = (priority, st_value, str_off, str_size, st_name)
                                pos += 1

            # Read only the matched symbol strings from `.strtab` / `.dynstr`.
            unresolved: List[int] = []
            for pos, target in enumerate(sorted_targets):
                match = exact_matches[pos] or unsized_matches[pos]
                if match is not None:
                    _, _, str_off, str_size, st_name = match
                    name = _read_cstring_at(f, str_off + st_name, str_off + str_size)
                    if name is not None:
                        results[target] = name
                        continue
                unresolved.append(target)

            if unresolved and index.gopclntab is not None:
                go_resolved = resolve_gopclntab_from_file(f, index.gopclntab, unresolved)
                for target, name in go_resolved.items():
                    if name is not None:
                        results[target] = name
    except OSError:
        pass

    return results


@functools.lru_cache(maxsize=256)
def _load_elf_index_cached(dev: int, ino: int, mtime_ns: int, host_path: str) -> Optional[ElfBinaryIndex]:
    return parse_elf64_index(host_path)


def parse_proc_maps_text(text: str) -> List[AddressMapEntry]:
    """Parse `/proc/<pid>/maps` executable mappings sorted by start address."""
    entries: List[AddressMapEntry] = []
    for line in text.splitlines():
        parts = line.split(None, 5)
        if len(parts) < 5:
            continue
        addr_range, perms, offset_hex = parts[0], parts[1], parts[2]
        if "x" not in perms:
            continue
        pathname = parts[5].strip() if len(parts) == 6 else ""
        try:
            start_hex, end_hex = addr_range.split("-", 1)
            entries.append(
                AddressMapEntry(
                    start=int(start_hex, 16),
                    end=int(end_hex, 16),
                    file_offset=int(offset_hex, 16),
                    path=pathname,
                )
            )
        except ValueError:
            continue
    entries.sort(key=lambda e: e.start)
    return entries


def parse_perf_map_text(text: str) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[str, ...]]:
    """Parse `/tmp/perf-<pid>.map` lines (`<start_hex> <size_hex> <symbol>`)."""
    entries: List[Tuple[int, int, str]] = []
    for line in text.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        try:
            start = int(parts[0], 16)
            size = int(parts[1], 16)
        except ValueError:
            continue
        if size > 0:
            entries.append((start, start + size, parts[2]))
    if not entries:
        return (), (), ()
    entries.sort(key=lambda item: item[0])
    starts, ends, names = zip(*entries)
    return tuple(starts), tuple(ends), tuple(names)


class OffCpuSymbolizer:
    """Per-snapshot low-memory symbolizer for off-CPU kernel and user stacks."""

    def __init__(self, kernel_symbolizer: Optional[KernelSymbolizer] = None) -> None:
        self._kernel = kernel_symbolizer if kernel_symbolizer is not None else KernelSymbolizer.from_proc()
        self._pid_maps: Dict[int, Tuple[List[int], List[AddressMapEntry]]] = {}
        self._pid_perf_maps: Dict[int, Optional[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[str, ...]]]] = {}
        # Optional pre-populated in-memory symbol tables (used by unit tests).
        self._dso_symtabs: Dict[Tuple[int, str], Optional[ElfSymbolTable]] = {}
        # On-demand compact binary indices: (pid, dso_path) -> (dev, ino, mtime_ns, host_path, ElfBinaryIndex)
        self._dso_indices: Dict[Tuple[int, str], Optional[Tuple[int, int, int, str, ElfBinaryIndex]]] = {}

    def _get_proc_maps(self, pid: int) -> Tuple[List[int], List[AddressMapEntry]]:
        if pid in self._pid_maps:
            return self._pid_maps[pid]
        try:
            with open(f"/proc/{pid}/maps", "r", encoding="utf-8", errors="replace") as f:
                entries = parse_proc_maps_text(f.read())
        except OSError:
            entries = []
        starts = [e.start for e in entries]
        result = (starts, entries)
        self._pid_maps[pid] = result
        return result

    def _lookup_perf_map(self, pid: int, ip: int) -> Optional[str]:
        if pid not in self._pid_perf_maps:
            parsed: Optional[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[str, ...]]] = None
            candidates: List[str] = []
            try:
                nspid = get_process_nspid(pid)
                candidates.append(f"/proc/{pid}/root/tmp/perf-{nspid}.map")
            except Exception:
                pass
            for fallback in (f"/proc/{pid}/root/tmp/perf-{pid}.map", f"/tmp/perf-{pid}.map"):
                if fallback not in candidates:
                    candidates.append(fallback)
            for candidate in candidates:
                try:
                    with open(candidate, "r", encoding="utf-8", errors="replace") as f:
                        starts, ends, names = parse_perf_map_text(f.read())
                    if starts:
                        parsed = (starts, ends, names)
                        break
                except OSError:
                    continue
            self._pid_perf_maps[pid] = parsed

        perf_map = self._pid_perf_maps[pid]
        if perf_map is None:
            return None
        starts, ends, names = perf_map
        idx = bisect.bisect_right(starts, ip) - 1
        if idx >= 0 and ip < ends[idx]:
            sym = names[idx]
            if sym.startswith("py::") and not sym.endswith("_[p]"):
                return f"{sym}_[p]"
            return sym
        return None

    def _get_dso_index(self, pid: int, dso_path: str) -> Optional[Tuple[int, int, int, str, ElfBinaryIndex]]:
        cache_key = (pid, dso_path)
        if cache_key in self._dso_indices:
            return self._dso_indices[cache_key]

        resolved: Optional[Tuple[int, int, int, str, ElfBinaryIndex]] = None
        clean_path = dso_path[: -len(" (deleted)")] if dso_path.endswith(" (deleted)") else dso_path
        if clean_path.startswith("/"):
            candidates = [f"/proc/{pid}/root{clean_path}", clean_path]
            try:
                exe_target = os.readlink(f"/proc/{pid}/exe")
                if exe_target.endswith(" (deleted)"):
                    exe_target = exe_target[: -len(" (deleted)")]
                if exe_target == clean_path:
                    candidates.insert(0, f"/proc/{pid}/exe")
            except OSError:
                pass

            for host_path in candidates:
                try:
                    st = os.stat(host_path)
                    index = _load_elf_index_cached(st.st_dev, st.st_ino, st.st_mtime_ns, host_path)
                    if index is not None:
                        resolved = (st.st_dev, st.st_ino, st.st_mtime_ns, host_path, index)
                    break
                except OSError:
                    continue

        self._dso_indices[cache_key] = resolved
        return resolved

    @staticmethod
    def _compute_elf_vaddr(ip: int, mapping: AddressMapEntry, is_pie: bool, exec_vaddr_minus_offset: int) -> int:
        if is_pie:
            return (ip - mapping.start) + mapping.file_offset + exec_vaddr_minus_offset
        return ip

    def prefetch_user_ips(self, pid_ips: Iterable[Tuple[int, int]]) -> None:
        """
        Batch-resolve all cache-missing `(pid, ip)` pairs per DSO in a single streaming pass per binary,
        avoiding redundant scans and keeping peak memory around ~1 MiB per binary.
        """
        pending: Dict[Tuple[int, int, int, str, ElfBinaryIndex], Set[int]] = defaultdict(set)
        for pid, ip in pid_ips:
            starts, entries = self._get_proc_maps(pid)
            idx = bisect.bisect_right(starts, ip) - 1
            if idx < 0 or ip >= entries[idx].end:
                continue
            mapping = entries[idx]
            dso = mapping.path
            if not dso or (dso.startswith("[") and dso.endswith("]")):
                continue
            if (pid, dso) in self._dso_symtabs:
                continue
            dso_info = self._get_dso_index(pid, dso)
            if dso_info is None:
                continue
            dev, ino, mtime_ns, _host_path, index = dso_info
            elf_vaddr = self._compute_elf_vaddr(ip, mapping, index.is_pie, index.exec_vaddr_minus_offset)
            hit, _ = _elf_vaddr_cache_get((dev, ino, mtime_ns, elf_vaddr))
            if not hit:
                pending[dso_info].add(elf_vaddr)

        for (dev, ino, mtime_ns, host_path, index), vaddrs in pending.items():
            resolved = batch_resolve_elf64_symbols(host_path, index, sorted(vaddrs))
            for elf_vaddr, name in resolved.items():
                _elf_vaddr_cache_set((dev, ino, mtime_ns, elf_vaddr), name)

    def resolve_user_ip(self, pid: int, ip: int, insert_dso_name: bool = False) -> str:
        starts, entries = self._get_proc_maps(pid)
        idx = bisect.bisect_right(starts, ip) - 1
        if idx < 0 or ip >= entries[idx].end:
            jit_sym = self._lookup_perf_map(pid, ip)
            if jit_sym is not None:
                return jit_sym
            return "[unknown]"

        mapping = entries[idx]
        dso = mapping.path
        if not dso:
            jit_sym = self._lookup_perf_map(pid, ip)
            if jit_sym is not None:
                return jit_sym
            return "[unknown]"

        if dso.startswith("[") and dso.endswith("]"):
            return f"({dso[1:-1]})"

        sym: Optional[str] = None
        if (pid, dso) in self._dso_symtabs:
            symtab = self._dso_symtabs[(pid, dso)]
            if symtab is not None:
                elf_vaddr = self._compute_elf_vaddr(ip, mapping, symtab.is_pie, symtab.exec_vaddr_minus_offset)
                sym = symtab.lookup(elf_vaddr)
        else:
            dso_info = self._get_dso_index(pid, dso)
            if dso_info is not None:
                dev, ino, mtime_ns, host_path, index = dso_info
                elf_vaddr = self._compute_elf_vaddr(ip, mapping, index.is_pie, index.exec_vaddr_minus_offset)
                cache_key = (dev, ino, mtime_ns, elf_vaddr)
                hit, cached_sym = _elf_vaddr_cache_get(cache_key)
                if hit:
                    sym = cached_sym
                else:
                    sym = batch_resolve_elf64_symbols(host_path, index, (elf_vaddr,)).get(elf_vaddr)
                    _elf_vaddr_cache_set(cache_key, sym)

        if sym is None:
            return f"({dso})"

        if sym.startswith(("_R", "_ZN")):
            sym = demangle_symbol(sym)
        if insert_dso_name:
            return f"{sym} ({dso})"
        return sym

    def resolve_kernel_ip(self, ip: int) -> str:
        return self._kernel.resolve(ip)


_DISK_IO_PREFIXES = (
    "io_schedule",
    "blk_mq_",
    "submit_bio",
    "blk_queue_",
    "nvme_",
    "scsi_",
    "ext4_",
    "xfs_",
    "btrfs_",
    "zfs_",
    "zpl_",
    "zio_",
    "nfs_",
    "fuse_",
    "folio_wait_",
    "wait_on_page_",
    "filemap_",
    "vfs_fsync",
    "do_fsync",
    "ksys_sync",
    "__x64_sys_fsync",
    "__x64_sys_fdatasync",
    "__arm64_sys_fsync",
    "__arm64_sys_fdatasync",
    "iomap_",
    "dio_",
    "direct_io",
    "bdev_",
    "jbd2_",
)

_NET_IO_PREFIXES = (
    "tcp_recvmsg",
    "tcp_sendmsg",
    "tcp_connect",
    "tcp_poll",
    "tcp_cleanup_rbuf",
    "sk_wait_data",
    "sk_stream_wait_memory",
    "inet_csk_accept",
    "inet_stream_connect",
    "sock_recvmsg",
    "sock_sendmsg",
    "__sys_recvfrom",
    "__sys_sendto",
    "__sys_recvmsg",
    "__sys_sendmsg",
    "__sys_accept",
    "__sys_connect",
    "unix_stream_read_generic",
    "unix_dgram_recvmsg",
    "udp_recvmsg",
    "skb_wait_for_more_packets",
    "netlink_",
)

_PIPE_IO_PREFIXES = (
    "pipe_read",
    "pipe_write",
    "pipe_wait",
)

_LOCK_WAIT_PREFIXES = (
    "futex_wait",
    "__futex_wait",
    "futex_lock_pi",
    "do_futex",
    "rwsem_down_",
    "mutex_lock",
    "__mutex_lock",
    "osq_lock",
    "semtimedop",
    "flock",
)

_EPOLL_IDLE_PREFIXES = (
    "do_epoll_wait",
    "ep_poll",
    "do_sys_poll",
    "do_poll",
    "core_sys_select",
    "do_select",
    "do_pselect",
    "eventfd_read",
    "inotify_read",
    "signalfd_read",
    "timerfd_read",
)

_SLEEP_IDLE_PREFIXES = (
    "hrtimer_nanosleep",
    "do_nanosleep",
    "common_nsleep",
    "schedule_hrtimeout",
    "clock_nanosleep",
    "do_wait",
    "kernel_wait4",
    "sigsuspend",
    "rt_sigtimedwait",
    "pause",
)

_VFS_IO_PREFIXES = (
    "vfs_read",
    "vfs_write",
    "ksys_read",
    "ksys_write",
    "ksys_pread64",
    "ksys_pwrite64",
    "do_readv",
    "do_writev",
    "io_uring_",
    "io_cqring_wait",
)

_PREEMPT_PREFIXES = (
    "__cond_resched",
    "preempt_schedule",
    "irqentry_exit_to_user_mode",
    "exit_to_user_mode_loop",
)

_BPF_REASON_TAGS: Dict[str, Tuple[str, str]] = {
    "@go_net_read": ("[io:go_net_read]", "io"),
    "@go_net_write": ("[io:go_net_write]", "io"),
}


def classify_offcpu_stack(
    kernel_frames: Sequence[str],
    bpf_reason_tag: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Classify an off-CPU stack into `(category_frame_label, group)`.

    Groups: `"io"`, `"lock"`, `"idle"`, `"preempt"`, `"other"`.
    """
    if bpf_reason_tag is not None:
        mapped = _BPF_REASON_TAGS.get(bpf_reason_tag)
        if mapped is not None:
            return mapped
        return (f"[wait:{bpf_reason_tag.lstrip('@')}]", "other")

    stripped_frames = [f[:-4] if f.endswith("_[k]") else f for f in kernel_frames]

    # Check most specific categories first so e.g. vfs_read -> pipe_read or ext4/tcp classifies accurately.
    for frame in stripped_frames:
        if frame.startswith(_DISK_IO_PREFIXES):
            return ("[io:disk]", "io")
    for frame in stripped_frames:
        if frame.startswith(_NET_IO_PREFIXES):
            return ("[io:network]", "io")
    for frame in stripped_frames:
        if frame.startswith(_PIPE_IO_PREFIXES):
            return ("[io:pipe]", "io")
    for frame in stripped_frames:
        if frame.startswith(_LOCK_WAIT_PREFIXES):
            return ("[wait:lock]", "lock")
    for frame in stripped_frames:
        if frame.startswith(_EPOLL_IDLE_PREFIXES):
            return ("[wait:epoll]", "idle")
    for frame in stripped_frames:
        if frame.startswith(_SLEEP_IDLE_PREFIXES):
            return ("[wait:sleep]", "idle")
    for frame in stripped_frames:
        if frame.startswith(_VFS_IO_PREFIXES):
            return ("[io:vfs]", "io")
    for frame in stripped_frames:
        if frame.startswith(_PREEMPT_PREFIXES):
            return ("[wait:preempt]", "preempt")
    return ("[wait:other]", "other")


def should_keep_offcpu_category(label: str, group: str, filter_spec: str) -> bool:
    """
    Evaluate whether an off-CPU stack with `(label, group)` matches `--offcpu-filter`.

    Supported tokens (comma-separated): `all`, `no-idle`, `io`, `disk`, `network`/`net`,
    `go`, `vfs`, `pipe`, `lock`, `idle`, `epoll`, `sleep`, `preempt`, `other`.
    """
    spec = filter_spec.strip().lower()
    if not spec or spec == "all":
        return True

    for tok in (t.strip() for t in spec.split(",") if t.strip()):
        if tok == "all":
            return True
        if tok == "no-idle" and group != "idle":
            return True
        if tok == "io" and group == "io":
            return True
        if tok == "disk" and label in ("[io:disk]", "[io:py_disk]", "[io:py_async_disk]"):
            return True
        if tok in ("network", "net") and label in (
            "[io:network]",
            "[io:go_net_read]",
            "[io:go_net_write]",
            "[io:py_network]",
            "[io:py_async_network]",
        ):
            return True
        if tok == "go" and label in ("[io:go_net_read]", "[io:go_net_write]"):
            return True
        if tok in ("python", "py") and (label.startswith("[io:py_") or label.startswith("[wait:py_")):
            return True
        if tok in ("async", "asyncio") and (label.startswith("[io:py_async_") or label.startswith("[wait:py_async_")):
            return True
        if tok == "vfs" and label == "[io:vfs]":
            return True
        if tok == "pipe" and label == "[io:pipe]":
            return True
        if tok == "lock" and group == "lock":
            return True
        if tok == "idle" and group == "idle":
            return True
        if tok == "epoll" and label == "[wait:epoll]":
            return True
        if tok == "sleep" and label == "[wait:sleep]":
            return True
        if tok == "preempt" and group == "preempt":
            return True
        if tok == "other" and group == "other":
            return True
    return False


def parse_offcpu_dump(
    text: str,
    symbolizer: Optional[OffCpuSymbolizer] = None,
    insert_dso_name: bool = False,
    categorize: bool = False,
    filter_spec: str = "all",
) -> ProcessToStackSampleCounters:
    """
    Parse raw off-CPU dump lines (`<pid> <comm> <total_us> <user_ips_csv> <kernel_ips_csv_or_tag>`)
    into collapsed stacks weighted by microseconds off-CPU.
    """
    sym = symbolizer if symbolizer is not None else OffCpuSymbolizer()
    pid_to_stacks: ProcessToStackSampleCounters = defaultdict(Counter)

    rows: List[Tuple[int, str, int, Tuple[int, ...], Tuple[int, ...], Optional[str]]] = []
    unique_pid_user_ips: Set[Tuple[int, int]] = set()

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) != 5:
            logger.debug(f"Skipping malformed offcpu line: {line!r}")
            continue
        try:
            pid = int(parts[0])
            comm = parts[1]
            total_us = int(parts[2])
        except ValueError:
            continue
        if total_us <= 0:
            continue

        user_ips_str, kernel_ips_str = parts[3], parts[4]
        user_ips: Tuple[int, ...] = ()
        if user_ips_str != "-":
            try:
                user_ips = tuple(int(ip_hex, 16) for ip_hex in reversed(user_ips_str.split(",")) if ip_hex)
            except ValueError:
                continue
            for ip in user_ips:
                unique_pid_user_ips.add((pid, ip))

        kernel_ips: Tuple[int, ...] = ()
        bpf_reason_tag: Optional[str] = None
        if kernel_ips_str.startswith("@"):
            bpf_reason_tag = kernel_ips_str
        elif kernel_ips_str != "-":
            try:
                kernel_ips = tuple(int(ip_hex, 16) for ip_hex in reversed(kernel_ips_str.split(",")) if ip_hex)
            except ValueError:
                continue

        rows.append((pid, comm, total_us, user_ips, kernel_ips, bpf_reason_tag))

    if unique_pid_user_ips:
        sym.prefetch_user_ips(unique_pid_user_ips)

    apply_filter = filter_spec.strip().lower() not in ("", "all")

    for pid, comm, total_us, user_ips, kernel_ips, bpf_reason_tag in rows:
        user_frames = [sym.resolve_user_ip(pid, ip, insert_dso_name=insert_dso_name) for ip in user_ips]
        kernel_frames = [sym.resolve_kernel_ip(ip) for ip in kernel_ips]

        label, group = classify_offcpu_stack(kernel_frames, bpf_reason_tag=bpf_reason_tag)
        if apply_filter and not should_keep_offcpu_category(label, group, filter_spec):
            continue

        frames: List[str] = [comm]
        if categorize:
            frames.append(label)
        frames.extend(user_frames)
        frames.extend(kernel_frames)
        if not categorize and bpf_reason_tag is not None:
            frames.append(label)

        if len(frames) > 1:
            pid_to_stacks[pid][";".join(frames)] += total_us

    return pid_to_stacks


_PY_IDLE_LEAF_SUBSTRINGS = (
    "selectors.py:",
    "asyncio/base_events.py:",
    "asyncio/runners.py:",
    "time.sleep",
)

_PY_NETWORK_IO_SUBSTRINGS = (
    "socket.py:",
    "ssl.py:",
    "http/client.py:",
    "urllib",
    "requests/",
    "httpx/",
    "aiohttp/",
    "httpcore/",
    "anyio/",
    "h11/",
    "h2/",
    "websockets/",
    "pymysql",
    "mysqldb",
    "mysql/",
    "psycopg",
    "asyncpg/",
    "aiomysql/",
    "sqlite3",
    "aiosqlite",
    "sqlalchemy/",
    "redis/",
    "pymongo/",
    "motor/",
    "grpc/",
    "paramiko/",
    "clickhouse_",
    "pika/",
    "kafka/",
    "boto3/",
    "botocore/",
    "dns/",
    "pycares/",
    "zeroconf/",
    "pychromecast/",
    "uvicorn/",
    "starlette/",
    "fastapi/",
    "asyncio/streams.py:",
    "asyncio/selector_events.py:",
    "asyncio/sslproto.py:",
)

_PY_DISK_IO_SUBSTRINGS = (
    "subprocess.py:",
    "shutil.py:",
    "pathlib.py:",
    "gzip.py:",
    "tarfile.py:",
    "zipfile.py:",
    "shelve.py:",
    "dbm/",
    "pickle.py:",
    "aiofiles/",
    "_io.",
    "/io.py:",
    "(io.py:",
    "os.py:",
)

_PY_LOCK_SUBSTRINGS = (
    "threading.py:",
    "queue.py:",
    "multiprocessing/synchronize.py:",
    "multiprocessing/connection.py:",
    "logging/handlers.py:",
    "concurrent/futures/_base.py:",
    "asyncio/locks.py:",
    "asyncio/queues.py:",
    "asyncio/futures.py:",
)


def classify_python_offcpu_stack(frames: Sequence[str], *, is_async: bool = False) -> Tuple[str, str]:
    """
    Classify a Python off-CPU stack (from `py-spy --offcpu` or `asyncio` coroutine sampler)
    into `(category_frame_label, group)`.
    """
    if not frames:
        return ("[wait:py_async_other]" if is_async else "[wait:py_other]", "other")

    leaf_lower = frames[-1].lower()
    # Idle event loops, idle thread pool workers sitting at `_worker`, and explicit `sleep(...)`.
    if (
        any(sub in leaf_lower for sub in _PY_IDLE_LEAF_SUBSTRINGS)
        or ("concurrent/futures/thread.py:" in leaf_lower and "_worker" in leaf_lower)
        or ("asyncio/tasks.py:" in leaf_lower and "sleep" in leaf_lower)
    ):
        return ("[wait:py_async_sleep]" if is_async else "[wait:py_idle]", "idle")

    # Inspect leaf-to-root for I/O or lock frames.
    lowered = [f.lower() for f in reversed(frames)]
    for frame in lowered:
        if any(sub in frame for sub in _PY_NETWORK_IO_SUBSTRINGS):
            return ("[io:py_async_network]" if is_async else "[io:py_network]", "io")
    for frame in lowered:
        if any(sub in frame for sub in _PY_DISK_IO_SUBSTRINGS):
            return ("[io:py_async_disk]" if is_async else "[io:py_disk]", "io")
    for frame in lowered:
        if any(sub in frame for sub in _PY_LOCK_SUBSTRINGS):
            return ("[wait:py_async_lock]" if is_async else "[wait:py_lock]", "lock")

    return ("[wait:py_async_other]" if is_async else "[wait:py_other]", "other")


def _annotate_python_frame(frame: str) -> str:
    if frame.endswith(("_[p]", "_[pn]", "_[k]")):
        return frame
    return f"{frame}_[p]"


def parse_pyspy_offcpu_text(
    text: str,
    comm: str,
    sample_rate_hz: int,
    *,
    categorize: bool = True,
    filter_spec: str = "all",
) -> StackToSampleCount:
    """
    Parse `py-spy record --offcpu --format raw` output into microsecond-weighted collapsed stacks.
    """
    us_per_sample = max(1, 1_000_000 // max(1, sample_rate_hz))
    apply_filter = filter_spec.strip().lower() not in ("", "all")
    result: StackToSampleCount = Counter()

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        sep = stripped.rfind(" ")
        if sep <= 0:
            continue
        stack_part = stripped[:sep].strip()
        count_part = stripped[sep + 1 :].strip()
        if not stack_part:
            continue
        try:
            count = int(count_part)
        except ValueError:
            continue
        if count <= 0:
            continue

        raw_frames = [f for f in stack_part.split(";") if f]
        if not raw_frames:
            continue

        label, group = classify_python_offcpu_stack(raw_frames, is_async=False)
        if apply_filter and not should_keep_offcpu_category(label, group, filter_spec):
            continue

        out_frames = [comm]
        if categorize:
            out_frames.append(label)
        out_frames.extend(_annotate_python_frame(f) for f in raw_frames)
        result[";".join(out_frames)] += count * us_per_sample

    return result


def parse_asyncio_offcpu_text(
    text: str,
    comm: str,
    *,
    categorize: bool = True,
    filter_spec: str = "all",
) -> StackToSampleCount:
    """
    Parse microsecond-weighted collapsed lines from `/tmp/gprofiler-asyncio-offcpu-<nspid>.*.col`.
    """
    apply_filter = filter_spec.strip().lower() not in ("", "all")
    result: StackToSampleCount = Counter()

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        sep = stripped.rfind(" ")
        if sep <= 0:
            continue
        stack_part = stripped[:sep].strip()
        us_part = stripped[sep + 1 :].strip()
        if not stack_part:
            continue
        try:
            total_us = int(us_part)
        except ValueError:
            continue
        if total_us <= 0:
            continue

        raw_frames = [f for f in stack_part.split(";") if f]
        if not raw_frames:
            continue

        label, group = classify_python_offcpu_stack(raw_frames, is_async=True)
        if apply_filter and not should_keep_offcpu_category(label, group, filter_spec):
            continue

        out_frames = [comm]
        if categorize:
            out_frames.append(label)
        out_frames.extend(_annotate_python_frame(f) for f in raw_frames)
        result[";".join(out_frames)] += total_us

    return result
