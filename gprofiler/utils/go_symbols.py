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
Pure-Python Go `.gopclntab` symbolizer for stripped Go ELF binaries.

Go binaries built with `-ldflags="-s -w"` strip their ELF `.symtab` section,
causing `perf script` to report `[unknown]` frames even though `.gopclntab`
still contains full function names and address ranges. This module parses
`.gopclntab` directly from `/proc/<pid>/exe` (supporting Go 1.2 through 1.25+,
both non-PIE `ET_EXEC` and PIE `ET_DYN` ELF64 binaries) and resolves raw PCs
back to Go function names.
"""

import bisect
import functools
import os
import struct
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import BinaryIO, Dict, List, Optional, Sequence, Set, Tuple, Union

from gprofiler.log import get_logger_adapter

logger = get_logger_adapter(__name__)

_ELF_MAGIC = b"\x7fELF"
_ELFCLASS64 = 2
_ELFDATA2LSB = 1
_ELFDATA2MSB = 2
_ET_EXEC = 2
_ET_DYN = 3

_GO12_MAGIC = 0xFFFFFFFB
_GO116_MAGIC = 0xFFFFFFFA
_GO118_MAGIC = 0xFFFFFFF0
_GO120_MAGIC = 0xFFFFFFF1

# Guard against malformed/huge binaries consuming excessive memory.
_MAX_PCLNTAB_BYTES = 256 * 1024 * 1024
_MAX_FUNCS = 2_000_000
_MAX_SYMBOL_NAME_BYTES = 4096
_GO_PC_CACHE_MAX_ENTRIES = 32_768
_PT_LOAD = 1
_PF_X = 1
_STREAM_CHUNK_BYTES = 1024 * 1024

GO_NETPOLL_REQUIRED_SYMBOLS = (
    "runtime.netpollblock",
    "runtime.netpollblockcommit",
    "runtime.netpollready",
)
GO_NETPOLL_OPTIONAL_SYMBOLS = (
    "runtime.netpolldeadlineimpl",
    "internal/poll.runtime_pollUnblock",
)
GO_NETPOLL_ALL_SYMBOLS = GO_NETPOLL_REQUIRED_SYMBOLS + GO_NETPOLL_OPTIONAL_SYMBOLS


@dataclass(frozen=True)
class GoPclntabIndex:
    """Compact metadata for on-demand O(log N) seek-based `.gopclntab` symbol lookup."""

    pcln_off: int
    pcln_size: int
    endian: str
    ver_118_plus: bool
    fieldsize: int
    nfunctab: int
    text_start: int
    funcname_off: int
    funcdata_off: int
    functab_off: int
    is_pie: bool
    text_vaddr: int
    text_file_offset: int


@dataclass(frozen=True)
class GoSymbolTable:
    starts: Tuple[int, ...]
    ends: Tuple[int, ...]
    names: Tuple[str, ...]
    is_pie: bool
    text_vaddr: int
    text_file_offset: int

    def lookup(self, elf_pc: int) -> Optional[str]:
        idx = bisect.bisect_right(self.starts, elf_pc) - 1
        if idx < 0:
            return None
        if elf_pc < self.ends[idx]:
            return self.names[idx]
        return None


def _read_cstring_at(f: BinaryIO, offset: int, limit_end: int, max_len: int = _MAX_SYMBOL_NAME_BYTES) -> Optional[str]:
    """Read a NUL-terminated UTF-8 string from `f` at `offset` without loading the entire string table."""
    if offset < 0 or offset >= limit_end:
        return None
    remaining = min(limit_end - offset, max_len)
    if remaining <= 0:
        return None
    f.seek(offset)
    chunks: List[bytes] = []
    read_so_far = 0
    step = 256
    while read_so_far < remaining:
        to_read = min(step, remaining - read_so_far)
        chunk = f.read(to_read)
        if not chunk:
            break
        nul = chunk.find(b"\x00")
        if nul != -1:
            chunks.append(chunk[:nul])
            break
        chunks.append(chunk)
        read_so_far += len(chunk)
        step = min(step * 2, 1024)
    raw = b"".join(chunks)
    if not raw:
        return None
    return raw.decode("utf-8", errors="replace")


def parse_gopclntab_header(
    header: bytes,
    pcln_off: int,
    pcln_size: int,
    *,
    is_pie: bool = False,
    text_vaddr: int = 0,
    text_file_offset: int = 0,
) -> Optional[GoPclntabIndex]:
    """Parse only the `.gopclntab` header (~128 bytes) into a tiny `GoPclntabIndex`."""
    if len(header) < 64 or pcln_size < 64 or pcln_size > _MAX_PCLNTAB_BYTES:
        return None

    le_magic = struct.unpack_from("<I", header, 0)[0]
    be_magic = struct.unpack_from(">I", header, 0)[0]

    if le_magic in (_GO12_MAGIC, _GO116_MAGIC, _GO118_MAGIC, _GO120_MAGIC):
        endian = "<"
        magic = le_magic
    elif be_magic in (_GO12_MAGIC, _GO116_MAGIC, _GO118_MAGIC, _GO120_MAGIC):
        endian = ">"
        magic = be_magic
    else:
        return None

    ptrsize = header[7]
    if ptrsize not in (4, 8):
        return None
    ptr_fmt = f"{endian}{'Q' if ptrsize == 8 else 'I'}"

    def read_header_word(word_idx: int) -> int:
        off = 8 + word_idx * ptrsize
        if off + ptrsize > len(header):
            raise ValueError("header word out of bounds")
        return int(struct.unpack_from(ptr_fmt, header, off)[0])

    try:
        if magic in (_GO118_MAGIC, _GO120_MAGIC):
            ver_118_plus = True
            fieldsize = 4
            nfunctab = read_header_word(0)
            hdr_text_start = read_header_word(2)
            text_start = text_vaddr if text_vaddr != 0 else hdr_text_start
            funcname_off = read_header_word(3)
            funcdata_off = read_header_word(7)
            functab_off = funcdata_off
        elif magic == _GO116_MAGIC:
            ver_118_plus = False
            fieldsize = ptrsize
            nfunctab = read_header_word(0)
            text_start = 0
            funcname_off = read_header_word(2)
            funcdata_off = read_header_word(6)
            functab_off = funcdata_off
        else:  # _GO12_MAGIC
            ver_118_plus = False
            fieldsize = ptrsize
            nfunctab = read_header_word(0)
            text_start = 0
            funcname_off = 0
            funcdata_off = 0
            functab_off = 8 + ptrsize
    except ValueError:
        return None

    if nfunctab == 0 or nfunctab > _MAX_FUNCS:
        return None

    functab_size = (nfunctab * 2 + 1) * fieldsize
    if functab_off + functab_size > pcln_size or funcname_off > pcln_size or funcdata_off > pcln_size:
        return None

    return GoPclntabIndex(
        pcln_off=pcln_off,
        pcln_size=pcln_size,
        endian=endian,
        ver_118_plus=ver_118_plus,
        fieldsize=fieldsize,
        nfunctab=nfunctab,
        text_start=text_start,
        funcname_off=funcname_off,
        funcdata_off=funcdata_off,
        functab_off=functab_off,
        is_pie=is_pie,
        text_vaddr=text_vaddr,
        text_file_offset=text_file_offset,
    )


def resolve_gopclntab_from_file(
    f: BinaryIO,
    index: GoPclntabIndex,
    targets: Sequence[int],
) -> Dict[int, Optional[str]]:
    """
    Resolve specific ELF PCs via O(log N) seek-based binary search directly on the open ELF file,
    avoiding loading the full `.gopclntab` section or symbol names into memory.
    """
    results: Dict[int, Optional[str]] = {}
    if not targets:
        return results

    fieldsize = index.fieldsize
    field_fmt = f"{index.endian}{'I' if fieldsize == 4 else 'Q'}"
    triple_fmt = f"{index.endian}{'III' if fieldsize == 4 else 'QQQ'}"
    u32_fmt = f"{index.endian}I"
    functab_abs = index.pcln_off + index.functab_off
    funcdata_abs = index.pcln_off + index.funcdata_off
    funcname_abs = index.pcln_off + index.funcname_off
    pcln_end = index.pcln_off + index.pcln_size

    for target in targets:
        if index.ver_118_plus:
            if target < index.text_start:
                results[target] = None
                continue
            rel_target = target - index.text_start
        else:
            rel_target = target

        lo = 0
        hi = index.nfunctab - 1
        best = -1
        while lo <= hi:
            mid = (lo + hi) // 2
            f.seek(functab_abs + (2 * mid) * fieldsize)
            raw_entry = f.read(fieldsize)
            if len(raw_entry) < fieldsize:
                best = -1
                break
            entry_mid = struct.unpack(field_fmt, raw_entry)[0]
            if entry_mid <= rel_target:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1

        if best < 0:
            results[target] = None
            continue

        f.seek(functab_abs + (2 * best) * fieldsize)
        raw_triple = f.read(3 * fieldsize)
        if len(raw_triple) < 3 * fieldsize:
            results[target] = None
            continue
        entry_raw, func_off, end_raw = struct.unpack(triple_fmt, raw_triple)
        if rel_target < entry_raw or rel_target >= end_raw:
            results[target] = None
            continue

        name_off_pos = funcdata_abs + func_off + fieldsize
        if name_off_pos + 4 > pcln_end:
            results[target] = None
            continue
        f.seek(name_off_pos)
        raw_name_off = f.read(4)
        if len(raw_name_off) < 4:
            results[target] = None
            continue
        name_off = struct.unpack(u32_fmt, raw_name_off)[0]
        results[target] = _read_cstring_at(f, funcname_abs + name_off, pcln_end)

    return results


def _parse_elf64_gopclntab_index(fp_path: str) -> Optional[GoPclntabIndex]:
    """Read ELF64 section headers + `.gopclntab` header (~few KB) without loading the full table."""
    try:
        with open(fp_path, "rb") as f:
            ehdr = f.read(64)
            if len(ehdr) < 64 or ehdr[:4] != _ELF_MAGIC:
                return None
            ei_class = ehdr[4]
            ei_data = ehdr[5]
            if ei_class != _ELFCLASS64 or ei_data not in (_ELFDATA2LSB, _ELFDATA2MSB):
                return None

            endian = "<" if ei_data == _ELFDATA2LSB else ">"
            e_type = struct.unpack_from(f"{endian}H", ehdr, 16)[0]
            if e_type not in (_ET_EXEC, _ET_DYN):
                return None
            e_shoff = struct.unpack_from(f"{endian}Q", ehdr, 40)[0]
            e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(f"{endian}HHH", ehdr, 58)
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

            text_vaddr = 0
            text_file_offset = 0
            pcln_off = 0
            pcln_size = 0

            for i in range(e_shnum):
                base = i * e_shentsize
                sh_name = struct.unpack_from(f"{endian}I", sh_table, base)[0]
                if sh_name >= len(shstrtab):
                    continue
                nul = shstrtab.find(b"\x00", sh_name)
                name = shstrtab[sh_name:nul] if nul != -1 else shstrtab[sh_name:]
                if name == b".text":
                    text_vaddr, text_file_offset = struct.unpack_from(f"{endian}QQ", sh_table, base + 16)
                elif name == b".gopclntab":
                    pcln_off, pcln_size = struct.unpack_from(f"{endian}QQ", sh_table, base + 24)

            if pcln_size < 64 or pcln_size > _MAX_PCLNTAB_BYTES:
                return None

            f.seek(pcln_off)
            header = f.read(min(128, pcln_size))
            return parse_gopclntab_header(
                header,
                pcln_off,
                pcln_size,
                is_pie=(e_type == _ET_DYN),
                text_vaddr=text_vaddr,
                text_file_offset=text_file_offset,
            )
    except OSError:
        return None


def _parse_elf64_sections(
    fp_path: str,
) -> Optional[Tuple[bool, int, int, bytes]]:
    """
    Read `.text` metadata and `.gopclntab` bytes from a 64-bit ELF binary.
    Returns `(is_pie, text_vaddr, text_file_offset, pclntab_bytes)` or `None`.
    """
    try:
        with open(fp_path, "rb") as f:
            ehdr = f.read(64)
            if len(ehdr) < 64 or ehdr[:4] != _ELF_MAGIC:
                return None
            ei_class = ehdr[4]
            ei_data = ehdr[5]
            if ei_class != _ELFCLASS64 or ei_data not in (_ELFDATA2LSB, _ELFDATA2MSB):
                return None

            endian = "<" if ei_data == _ELFDATA2LSB else ">"
            e_type = struct.unpack_from(f"{endian}H", ehdr, 16)[0]
            if e_type not in (_ET_EXEC, _ET_DYN):
                return None
            e_shoff = struct.unpack_from(f"{endian}Q", ehdr, 40)[0]
            e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(f"{endian}HHH", ehdr, 58)
            if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64 or e_shstrndx >= e_shnum:
                return None

            # Read section header table
            f.seek(e_shoff)
            sh_table = f.read(e_shentsize * e_shnum)
            if len(sh_table) < e_shentsize * e_shnum:
                return None

            # Read section name string table
            shstr_base = e_shstrndx * e_shentsize
            shstr_off, shstr_size = struct.unpack_from(f"{endian}QQ", sh_table, shstr_base + 24)
            if shstr_size > 16 * 1024 * 1024:
                return None
            f.seek(shstr_off)
            shstrtab = f.read(shstr_size)

            text_vaddr = 0
            text_file_offset = 0
            pcln_off = 0
            pcln_size = 0

            for i in range(e_shnum):
                base = i * e_shentsize
                sh_name = struct.unpack_from(f"{endian}I", sh_table, base)[0]
                if sh_name >= len(shstrtab):
                    continue
                nul = shstrtab.find(b"\x00", sh_name)
                name = shstrtab[sh_name:nul] if nul != -1 else shstrtab[sh_name:]
                if name == b".text":
                    text_vaddr, text_file_offset = struct.unpack_from(f"{endian}QQ", sh_table, base + 16)
                elif name == b".gopclntab":
                    pcln_off, pcln_size = struct.unpack_from(f"{endian}QQ", sh_table, base + 24)

            if pcln_size == 0 or pcln_size > _MAX_PCLNTAB_BYTES:
                return None

            f.seek(pcln_off)
            pcln_data = f.read(pcln_size)
            if len(pcln_data) < 64:
                return None

            return (e_type == _ET_DYN, text_vaddr, text_file_offset, pcln_data)
    except OSError:
        return None


def parse_gopclntab(
    data: bytes,
    *,
    is_pie: bool = False,
    text_vaddr: int = 0,
    text_file_offset: int = 0,
) -> Optional[GoSymbolTable]:
    """Parse raw `.gopclntab` section bytes into a `GoSymbolTable`."""
    if len(data) < 64:
        return None

    le_magic = struct.unpack_from("<I", data, 0)[0]
    be_magic = struct.unpack_from(">I", data, 0)[0]

    if le_magic in (_GO12_MAGIC, _GO116_MAGIC, _GO118_MAGIC, _GO120_MAGIC):
        endian = "<"
        magic = le_magic
    elif be_magic in (_GO12_MAGIC, _GO116_MAGIC, _GO118_MAGIC, _GO120_MAGIC):
        endian = ">"
        magic = be_magic
    else:
        return None

    ptrsize = data[7]
    if ptrsize not in (4, 8):
        return None
    ptr_fmt = f"{endian}{'Q' if ptrsize == 8 else 'I'}"

    def read_header_word(word_idx: int) -> int:
        off = 8 + word_idx * ptrsize
        if off + ptrsize > len(data):
            raise ValueError("header word out of bounds")
        return int(struct.unpack_from(ptr_fmt, data, off)[0])

    try:
        if magic in (_GO118_MAGIC, _GO120_MAGIC):
            ver_118_plus = True
            fieldsize = 4
            nfunctab = read_header_word(0)
            hdr_text_start = read_header_word(2)
            text_start = text_vaddr if text_vaddr != 0 else hdr_text_start
            funcname_off = read_header_word(3)
            funcdata_off = read_header_word(7)
            functab_off = funcdata_off
        elif magic == _GO116_MAGIC:
            ver_118_plus = False
            fieldsize = ptrsize
            nfunctab = read_header_word(0)
            text_start = 0
            funcname_off = read_header_word(2)
            funcdata_off = read_header_word(6)
            functab_off = funcdata_off
        else:  # _GO12_MAGIC
            ver_118_plus = False
            fieldsize = ptrsize
            nfunctab = read_header_word(0)
            text_start = 0
            funcname_off = 0
            funcdata_off = 0
            functab_off = 8 + ptrsize
    except ValueError:
        return None

    if nfunctab == 0 or nfunctab > _MAX_FUNCS:
        return None

    functab_size = (nfunctab * 2 + 1) * fieldsize
    if functab_off + functab_size > len(data) or funcname_off > len(data) or funcdata_off > len(data):
        return None

    field_fmt = f"{endian}{'I' if fieldsize == 4 else 'Q'}"
    u32_fmt = f"{endian}I"

    starts: List[int] = []
    ends: List[int] = []
    names: List[str] = []

    for i in range(nfunctab):
        entry_raw = struct.unpack_from(field_fmt, data, functab_off + (2 * i) * fieldsize)[0]
        func_off = struct.unpack_from(field_fmt, data, functab_off + (2 * i + 1) * fieldsize)[0]
        end_raw = struct.unpack_from(field_fmt, data, functab_off + (2 * (i + 1)) * fieldsize)[0]

        entry = entry_raw + text_start if ver_118_plus else entry_raw
        end = end_raw + text_start if ver_118_plus else end_raw

        # In `_func`, field 0 is entry/entryoff (size `fieldsize`), field 1 is int32 `nameOff`.
        name_off_pos = funcdata_off + func_off + fieldsize
        if name_off_pos + 4 > len(data):
            continue
        name_off = struct.unpack_from(u32_fmt, data, name_off_pos)[0]
        abs_name_pos = funcname_off + name_off
        if abs_name_pos >= len(data):
            continue
        nul = data.find(b"\x00", abs_name_pos)
        raw_name = data[abs_name_pos:nul] if nul != -1 else data[abs_name_pos:]
        name = raw_name.decode("utf-8", errors="replace")

        starts.append(entry)
        ends.append(end)
        names.append(name)

    if not starts:
        return None

    return GoSymbolTable(
        starts=tuple(starts),
        ends=tuple(ends),
        names=tuple(names),
        is_pie=is_pie,
        text_vaddr=text_vaddr,
        text_file_offset=text_file_offset,
    )


_GO_PC_CACHE_LOCK = threading.Lock()
_GO_PC_CACHE: "OrderedDict[Tuple[int, int, int, int], Optional[str]]" = OrderedDict()


def _go_pc_cache_get(key: Tuple[int, int, int, int]) -> Tuple[bool, Optional[str]]:
    with _GO_PC_CACHE_LOCK:
        if key in _GO_PC_CACHE:
            _GO_PC_CACHE.move_to_end(key)
            return True, _GO_PC_CACHE[key]
    return False, None


def _go_pc_cache_set(key: Tuple[int, int, int, int], value: Optional[str]) -> None:
    with _GO_PC_CACHE_LOCK:
        _GO_PC_CACHE[key] = value
        _GO_PC_CACHE.move_to_end(key)
        while len(_GO_PC_CACHE) > _GO_PC_CACHE_MAX_ENTRIES:
            _GO_PC_CACHE.popitem(last=False)


@functools.lru_cache(maxsize=128)
def _load_go_index_cached(dev: int, ino: int, mtime_ns: int, exe_path: str) -> Optional[GoPclntabIndex]:
    return _parse_elf64_gopclntab_index(exe_path)


def _get_pie_load_bias(pid: int, exe_realpath: str, symtab: Union[GoSymbolTable, GoPclntabIndex]) -> Optional[int]:
    """
    For a PIE (`ET_DYN`) Go binary, compute the load bias (`runtime_addr - elf_vaddr`)
    from `/proc/<pid>/maps` using its executable (`r-xp`) mapping.
    """
    try:
        with open(f"/proc/{pid}/maps", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.split(None, 5)
                if len(parts) < 6:
                    continue
                addr_range, perms, offset_hex, _dev, _inode, pathname = parts
                if "x" not in perms:
                    continue
                mapped_path = pathname.strip()
                if mapped_path.endswith(" (deleted)"):
                    mapped_path = mapped_path[: -len(" (deleted)")]
                if mapped_path != exe_realpath:
                    continue
                map_start = int(addr_range.split("-", 1)[0], 16)
                map_offset = int(offset_hex, 16)
                # runtime_addr = map_start + (file_off - map_offset)
                # elf_vaddr for .text is symtab.text_vaddr at symtab.text_file_offset
                return (map_start - map_offset) - (symtab.text_vaddr - symtab.text_file_offset)
    except (OSError, ValueError):
        return None
    return None


@dataclass(frozen=True)
class _OnDemandGoLookup:
    dev: int
    ino: int
    mtime_ns: int
    exe_link: str
    index: GoPclntabIndex

    def lookup(self, elf_pc: int) -> Optional[str]:
        cache_key = (self.dev, self.ino, self.mtime_ns, elf_pc)
        hit, cached = _go_pc_cache_get(cache_key)
        if hit:
            return cached
        resolved: Optional[str] = None
        try:
            with open(self.exe_link, "rb") as f:
                resolved = resolve_gopclntab_from_file(f, self.index, (elf_pc,)).get(elf_pc)
        except OSError:
            return None
        _go_pc_cache_set(cache_key, resolved)
        return resolved


class GoSymbolizer:
    """
    Per-snapshot Go `.gopclntab` symbolizer.

    Caches per-PID metadata for the lifetime of one snapshot (avoiding stale PID reuse issues)
    while sharing compact `GoPclntabIndex` headers (~200 bytes/binary) and a bounded resolved-PC
    LRU cache globally across snapshots/containers via `(st_dev, st_ino, st_mtime_ns)`.
    """

    def __init__(self) -> None:
        # pid -> Optional[(exe_realpath, load_bias, GoSymbolTable | _OnDemandGoLookup)]
        self._pid_cache: Dict[int, Optional[Tuple[str, int, Union[GoSymbolTable, _OnDemandGoLookup]]]] = {}

    def _get_pid_entry(self, pid: int) -> Optional[Tuple[str, int, Union[GoSymbolTable, _OnDemandGoLookup]]]:
        if pid in self._pid_cache:
            return self._pid_cache[pid]

        entry: Optional[Tuple[str, int, Union[GoSymbolTable, _OnDemandGoLookup]]] = None
        exe_link = f"/proc/{pid}/exe"
        try:
            st = os.stat(exe_link)
            exe_realpath = os.readlink(exe_link)
            if exe_realpath.endswith(" (deleted)"):
                exe_realpath = exe_realpath[: -len(" (deleted)")]
            index = _load_go_index_cached(st.st_dev, st.st_ino, st.st_mtime_ns, exe_link)
            if index is not None:
                lookup_obj = _OnDemandGoLookup(st.st_dev, st.st_ino, st.st_mtime_ns, exe_link, index)
                if index.is_pie:
                    bias = _get_pie_load_bias(pid, exe_realpath, index)
                    if bias is not None:
                        entry = (exe_realpath, bias, lookup_obj)
                else:
                    entry = (exe_realpath, 0, lookup_obj)
        except OSError:
            pass
        except Exception:
            logger.debug(f"Failed to load Go symbol index for pid {pid}", exc_info=True)

        self._pid_cache[pid] = entry
        return entry

    def resolve(self, pid: int, dso: str, pc: int) -> Optional[str]:
        if pid <= 0:
            return None
        entry = self._get_pid_entry(pid)
        if entry is None:
            return None
        exe_realpath, load_bias, symtab = entry
        dso_clean = dso[: -len(" (deleted)")] if dso.endswith(" (deleted)") else dso
        if dso_clean != exe_realpath:
            return None
        return symtab.lookup(pc - load_bias)


def _find_cstring_offsets_in_region(
    f: BinaryIO,
    region_start: int,
    region_size: int,
    targets: Sequence[str],
) -> Dict[int, str]:
    """
    Stream a NUL-terminated string table region in 1 MiB chunks and return `{relative_offset: name}`
    for exact string matches in `targets`.
    """
    if region_size <= 0 or not targets:
        return {}
    needles = [(t, t.encode("utf-8") + b"\x00") for t in targets]
    max_needle = max(len(n) for _, n in needles)
    overlap = max(256, max_needle + 1)

    found: Dict[int, str] = {}
    remaining_names: Set[str] = set(targets)

    f.seek(region_start)
    offset = 0
    tail = b""
    while offset < region_size and remaining_names:
        to_read = min(_STREAM_CHUNK_BYTES, region_size - offset)
        chunk = f.read(to_read)
        if not chunk:
            break
        buf = tail + chunk
        buf_base = offset - len(tail)
        for name, needle in needles:
            if name not in remaining_names:
                continue
            search_from = 0
            while True:
                idx = buf.find(needle, search_from)
                if idx == -1:
                    break
                abs_rel = buf_base + idx
                if abs_rel == 0 or (idx > 0 and buf[idx - 1] == 0):
                    found[abs_rel] = name
                    remaining_names.discard(name)
                    break
                search_from = idx + 1

        offset += len(chunk)
        tail = buf[-overlap:] if len(buf) > overlap else buf

    return found


def find_go_symbol_file_offsets(
    file_path: str,
    symbol_names: Sequence[str] = GO_NETPOLL_ALL_SYMBOLS,
) -> Optional[Dict[str, int]]:
    """
    Locate ELF file offsets (suitable for `bpf_program__attach_uprobe`) for specific Go runtime
    functions inside a Go 1.18+ ELF64 binary (stripped or unstripped) using streaming reads (~1 MiB peak).

    Returns `None` if `file_path` is not a Go 1.18+ register-ABI ELF64 binary.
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
            if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64 or e_shstrndx >= e_shnum:
                return None

            exec_segments: List[Tuple[int, int, int]] = []  # (p_vaddr, p_vaddr + p_filesz, p_offset)
            if e_phoff > 0 and e_phnum > 0 and e_phentsize >= 56:
                f.seek(e_phoff)
                ph_table = f.read(e_phentsize * e_phnum)
                for i in range(e_phnum):
                    base = i * e_phentsize
                    if base + 56 > len(ph_table):
                        break
                    p_type, p_flags, p_offset, p_vaddr, _p_paddr, p_filesz = struct.unpack_from(
                        f"{endian}IIQQQQ", ph_table, base
                    )
                    if p_type == _PT_LOAD and (p_flags & _PF_X) and p_filesz > 0:
                        exec_segments.append((p_vaddr, p_vaddr + p_filesz, p_offset))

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

            text_vaddr = 0
            text_file_offset = 0
            pcln_off = 0
            pcln_size = 0

            for i in range(e_shnum):
                base = i * e_shentsize
                sh_name = struct.unpack_from(f"{endian}I", sh_table, base)[0]
                if sh_name >= len(shstrtab):
                    continue
                nul = shstrtab.find(b"\x00", sh_name)
                sec_name = shstrtab[sh_name:nul] if nul != -1 else shstrtab[sh_name:]
                if sec_name == b".text":
                    text_vaddr, text_file_offset = struct.unpack_from(f"{endian}QQ", sh_table, base + 16)
                elif sec_name == b".gopclntab":
                    pcln_off, pcln_size = struct.unpack_from(f"{endian}QQ", sh_table, base + 24)

            if pcln_size < 64 or pcln_size > _MAX_PCLNTAB_BYTES:
                return None

            f.seek(pcln_off)
            header = f.read(min(128, pcln_size))
            index = parse_gopclntab_header(
                header,
                pcln_off,
                pcln_size,
                is_pie=(e_type == _ET_DYN),
                text_vaddr=text_vaddr,
                text_file_offset=text_file_offset,
            )
            # Only attach register-ABI uprobes to Go 1.18+ binaries (ver_118_plus guarantees register ABI).
            if index is None or not index.ver_118_plus:
                return None

            # 1) Find exact nameOff values inside `.gopclntab` funcname region (streaming, 1 MiB chunks).
            funcname_abs = index.pcln_off + index.funcname_off
            funcname_end_rel = index.funcdata_off if index.funcdata_off > index.funcname_off else index.pcln_size
            name_offs = _find_cstring_offsets_in_region(
                f, funcname_abs, funcname_end_rel - index.funcname_off, symbol_names
            )
            if not name_offs:
                return {}

            def vaddr_to_file_offset(vaddr: int) -> Optional[int]:
                for seg_start, seg_end, seg_off in exec_segments:
                    if seg_start <= vaddr < seg_end:
                        return vaddr - seg_start + seg_off
                if index.text_vaddr != 0 and vaddr >= index.text_vaddr:
                    return vaddr - (index.text_vaddr - index.text_file_offset)
                return None

            # 2) Stream functab in batches of 4,096 entries and batch-read their `_func.nameOff` fields.
            functab_abs = index.pcln_off + index.functab_off
            funcdata_abs = index.pcln_off + index.funcdata_off
            pcln_end = index.pcln_off + index.pcln_size
            pair_fmt = f"{index.endian}II"
            u32_fmt = f"{index.endian}I"

            found_offsets: Dict[str, int] = {}
            target_count = len(name_offs)
            batch_entries = 4096

            for batch_start in range(0, index.nfunctab, batch_entries):
                if len(found_offsets) >= target_count:
                    break
                count = min(batch_entries, index.nfunctab - batch_start)
                f.seek(functab_abs + (2 * batch_start) * 4)
                ft_chunk = f.read(count * 8)
                if len(ft_chunk) < 8:
                    break
                pairs = list(struct.iter_unpack(pair_fmt, ft_chunk[: (len(ft_chunk) // 8) * 8]))
                if not pairs:
                    break

                # Check if `_func` offsets in this batch are contiguous enough to read in one slice (<= 2 MiB).
                min_fo = min(fo for _, fo in pairs)
                max_fo = max(fo for _, fo in pairs)
                span = (max_fo + 8) - min_fo
                if span <= 2 * 1024 * 1024 and funcdata_abs + min_fo + span <= pcln_end:
                    f.seek(funcdata_abs + min_fo)
                    fd_chunk = f.read(span)
                    for entry_off, func_off in pairs:
                        rel_pos = (func_off - min_fo) + 4
                        if rel_pos + 4 > len(fd_chunk):
                            continue
                        n_off = struct.unpack_from(u32_fmt, fd_chunk, rel_pos)[0]
                        sym_name = name_offs.get(n_off)
                        if sym_name is not None and sym_name not in found_offsets:
                            file_off = vaddr_to_file_offset(index.text_start + entry_off)
                            if file_off is not None and file_off > 0:
                                found_offsets[sym_name] = file_off
                                if len(found_offsets) >= target_count:
                                    break
                else:
                    for entry_off, func_off in pairs:
                        pos = funcdata_abs + func_off + 4
                        if pos + 4 > pcln_end:
                            continue
                        f.seek(pos)
                        raw_noff = f.read(4)
                        if len(raw_noff) < 4:
                            continue
                        n_off = struct.unpack(u32_fmt, raw_noff)[0]
                        sym_name = name_offs.get(n_off)
                        if sym_name is not None and sym_name not in found_offsets:
                            file_off = vaddr_to_file_offset(index.text_start + entry_off)
                            if file_off is not None and file_off > 0:
                                found_offsets[sym_name] = file_off
                                if len(found_offsets) >= target_count:
                                    break

            return found_offsets
    except OSError:
        return None


@functools.lru_cache(maxsize=256)
def find_go_netpoll_file_offsets_cached(
    dev: int, ino: int, mtime_ns: int, file_path: str
) -> Optional[Tuple[int, int, int, int, int]]:
    """
    Cached lookup of `(netpollblock, netpollblockcommit, netpollready, netpolldeadlineimpl, runtime_pollUnblock)`
    ELF file offsets for a Go 1.18+ binary. Returns `None` if not a compatible Go binary or required symbols missing.
    """
    offsets = find_go_symbol_file_offsets(file_path, GO_NETPOLL_ALL_SYMBOLS)
    if not offsets:
        return None
    for req in GO_NETPOLL_REQUIRED_SYMBOLS:
        if req not in offsets:
            return None
    return (
        offsets["runtime.netpollblock"],
        offsets["runtime.netpollblockcommit"],
        offsets["runtime.netpollready"],
        offsets.get("runtime.netpolldeadlineimpl", 0),
        offsets.get("internal/poll.runtime_pollUnblock", 0),
    )
