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

import bisect
import functools
import os
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from granulate_utils.linux.ns import get_process_nspid

from gprofiler.gprofiler_types import ProcessToStackSampleCounters
from gprofiler.log import get_logger_adapter
from gprofiler.utils.demangle import demangle_symbol
from gprofiler.utils.go_symbols import parse_gopclntab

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
_MAX_SYMTAB_BYTES = 128 * 1024 * 1024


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


def parse_kallsyms_text(text: str) -> Tuple[Tuple[int, ...], Tuple[str, ...]]:
    """Parse `/proc/kallsyms` text into sorted `(addresses, names)` tuples."""
    entries: List[Tuple[int, str]] = []
    for line in text.splitlines():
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
        entries.append((addr, parts[2]))

    if not entries:
        return (), ()

    entries.sort(key=lambda item: item[0])
    addrs, names = zip(*entries)
    return tuple(addrs), tuple(names)


class KernelSymbolizer:
    """Resolves kernel instruction pointers using `/proc/kallsyms`."""

    def __init__(self, addrs: Tuple[int, ...] = (), names: Tuple[str, ...] = ()) -> None:
        self._addrs = addrs
        self._names = names

    @classmethod
    def from_proc(cls, kallsyms_path: str = "/proc/kallsyms") -> "KernelSymbolizer":
        try:
            with open(kallsyms_path, "r", encoding="utf-8", errors="replace") as f:
                addrs, names = parse_kallsyms_text(f.read())
            return cls(addrs, names)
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
        return f"{self._names[idx]}_[k]"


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


@functools.lru_cache(maxsize=256)
def _load_elf_symbols_cached(dev: int, ino: int, mtime_ns: int, host_path: str) -> Optional[ElfSymbolTable]:
    return parse_elf64_symbols(host_path)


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
    """Per-snapshot symbolizer for off-CPU kernel and user stacks."""

    def __init__(self, kernel_symbolizer: Optional[KernelSymbolizer] = None) -> None:
        self._kernel = kernel_symbolizer if kernel_symbolizer is not None else KernelSymbolizer.from_proc()
        self._pid_maps: Dict[int, Tuple[List[int], List[AddressMapEntry]]] = {}
        self._pid_perf_maps: Dict[int, Optional[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[str, ...]]]] = {}
        self._dso_symtabs: Dict[Tuple[int, str], Optional[ElfSymbolTable]] = {}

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

    def _get_dso_symtab(self, pid: int, dso_path: str) -> Optional[ElfSymbolTable]:
        cache_key = (pid, dso_path)
        if cache_key in self._dso_symtabs:
            return self._dso_symtabs[cache_key]

        symtab: Optional[ElfSymbolTable] = None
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
                    symtab = _load_elf_symbols_cached(st.st_dev, st.st_ino, st.st_mtime_ns, host_path)
                    break
                except OSError:
                    continue

        self._dso_symtabs[cache_key] = symtab
        return symtab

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

        symtab = self._get_dso_symtab(pid, dso)
        sym: Optional[str] = None
        if symtab is not None:
            if symtab.is_pie:
                # file_offset_of_ip = (ip - mapping.start) + mapping.file_offset
                elf_vaddr = (ip - mapping.start) + mapping.file_offset + symtab.exec_vaddr_minus_offset
            else:
                elf_vaddr = ip
            sym = symtab.lookup(elf_vaddr)

        if sym is None:
            return f"({dso})"

        if sym.startswith(("_R", "_ZN")):
            sym = demangle_symbol(sym)
        if insert_dso_name:
            return f"{sym} ({dso})"
        return sym

    def resolve_kernel_ip(self, ip: int) -> str:
        return self._kernel.resolve(ip)


def parse_offcpu_dump(
    text: str,
    symbolizer: Optional[OffCpuSymbolizer] = None,
    insert_dso_name: bool = False,
) -> ProcessToStackSampleCounters:
    """
    Parse raw off-CPU dump lines (`<pid> <comm> <total_us> <user_ips_csv> <kernel_ips_csv>`)
    into collapsed stacks weighted by microseconds off-CPU.
    """
    sym = symbolizer if symbolizer is not None else OffCpuSymbolizer()
    pid_to_stacks: ProcessToStackSampleCounters = defaultdict(Counter)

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
        frames: List[str] = [comm]

        # BPF stack traces are ordered leaf-first; reverse for bottom-up flamegraphs.
        if user_ips_str != "-":
            for ip_hex in reversed(user_ips_str.split(",")):
                if not ip_hex:
                    continue
                frames.append(sym.resolve_user_ip(pid, int(ip_hex, 16), insert_dso_name=insert_dso_name))

        if kernel_ips_str != "-":
            for ip_hex in reversed(kernel_ips_str.split(",")):
                if not ip_hex:
                    continue
                frames.append(sym.resolve_kernel_ip(int(ip_hex, 16)))

        if len(frames) > 1:
            pid_to_stacks[pid][";".join(frames)] += total_us

    return pid_to_stacks
