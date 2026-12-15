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
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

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
_MAX_PCLNTAB_BYTES = 128 * 1024 * 1024
_MAX_FUNCS = 2_000_000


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


@functools.lru_cache(maxsize=64)
def _load_go_symtab_cached(dev: int, ino: int, mtime_ns: int, exe_path: str) -> Optional[GoSymbolTable]:
    parsed = _parse_elf64_sections(exe_path)
    if parsed is None:
        return None
    is_pie, text_vaddr, text_file_offset, pcln_data = parsed
    return parse_gopclntab(
        pcln_data,
        is_pie=is_pie,
        text_vaddr=text_vaddr,
        text_file_offset=text_file_offset,
    )


def _get_pie_load_bias(pid: int, exe_realpath: str, symtab: GoSymbolTable) -> Optional[int]:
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


class GoSymbolizer:
    """
    Per-snapshot Go `.gopclntab` symbolizer.

    Caches per-PID metadata for the lifetime of one snapshot (avoiding stale PID reuse issues)
    while sharing parsed `GoSymbolTable` objects globally across snapshots/containers via
    `(st_dev, st_ino, st_mtime_ns)`.
    """

    def __init__(self) -> None:
        # pid -> Optional[(exe_realpath, load_bias, GoSymbolTable)]
        self._pid_cache: Dict[int, Optional[Tuple[str, int, GoSymbolTable]]] = {}

    def _get_pid_entry(self, pid: int) -> Optional[Tuple[str, int, GoSymbolTable]]:
        if pid in self._pid_cache:
            return self._pid_cache[pid]

        entry: Optional[Tuple[str, int, GoSymbolTable]] = None
        exe_link = f"/proc/{pid}/exe"
        try:
            st = os.stat(exe_link)
            exe_realpath = os.readlink(exe_link)
            if exe_realpath.endswith(" (deleted)"):
                exe_realpath = exe_realpath[: -len(" (deleted)")]
            symtab = _load_go_symtab_cached(st.st_dev, st.st_ino, st.st_mtime_ns, exe_link)
            if symtab is not None:
                if symtab.is_pie:
                    bias = _get_pie_load_bias(pid, exe_realpath, symtab)
                    if bias is not None:
                        entry = (exe_realpath, bias, symtab)
                else:
                    entry = (exe_realpath, 0, symtab)
        except OSError:
            pass
        except Exception:
            logger.debug(f"Failed to load Go symbol table for pid {pid}", exc_info=True)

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
