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
import struct
from collections import Counter, defaultdict
from pathlib import Path
from threading import Event
from typing import Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import pytest
from psutil import NoSuchProcess

from gprofiler.gprofiler_types import ProcessToStackSampleCounters, StackToSampleCount
from gprofiler.metadata.py_module_version import _PY_VERSION_STRING_PATTERN
from gprofiler.profiler_state import ProfilerState
from gprofiler.profilers.perf import (
    DEFAULT_PERF_DWARF_STACK_SIZE,
    SystemProfiler,
    add_highest_avg_depth_stacks_per_process,
    get_average_frame_count,
)
from gprofiler.profilers.python import (
    PySpyProfiler,
    PythonProfiler,
    _add_versions_to_process_stacks,
    _add_versions_to_stacks,
    _annotate_pyspy_stacks,
)
from gprofiler.utils.demangle import demangle_symbol
from gprofiler.utils.go_symbols import (
    _GO12_MAGIC,
    _GO116_MAGIC,
    _GO120_MAGIC,
    GoSymbolizer,
    GoSymbolTable,
    _parse_elf64_sections,
    parse_gopclntab,
)
from gprofiler.utils.perf import SupportedPerfEvent, collapse_stack
from gprofiler.utils.perf_process import PerfProcess


def _make_profiler_state(tmp_path: Path) -> ProfilerState:
    return ProfilerState(
        stop_event=Event(),
        storage_dir=str(tmp_path),
        profile_spawned_processes=False,
        insert_dso_name=False,
        profiling_mode="cpu",
        container_names_client=None,
        processes_to_profile=None,
        max_processes_per_profiler=0,
        max_system_processes_for_system_profilers=0,
    )


def test_smart_mode_does_not_mutate_fp_extra_args(tmp_path: Path) -> None:
    state = _make_profiler_state(tmp_path)
    with patch(
        "gprofiler.profilers.perf.discover_appropriate_perf_event",
        return_value=SupportedPerfEvent.PERF_DEFAULT,
    ):
        profiler = SystemProfiler(
            frequency=11,
            duration=10,
            profiler_state=state,
            perf_mode="smart",
            perf_dwarf_stack_size=DEFAULT_PERF_DWARF_STACK_SIZE,
            perf_inject=False,
            perf_node_attach=False,
            perf_memory_restart=True,
        )

    assert profiler._perf_fp is not None
    assert profiler._perf_dwarf is not None
    fp_cmd = profiler._perf_fp._get_perf_cmd()
    dwarf_cmd = profiler._perf_dwarf._get_perf_cmd()
    assert "--call-graph" not in fp_cmd
    assert "--call-graph" in dwarf_cmd
    assert f"dwarf,{DEFAULT_PERF_DWARF_STACK_SIZE}" in dwarf_cmd


def test_lbr_mode_and_inline_flag(tmp_path: Path) -> None:
    state = _make_profiler_state(tmp_path)
    with patch(
        "gprofiler.profilers.perf.discover_appropriate_perf_event",
        return_value=SupportedPerfEvent.PERF_DEFAULT,
    ):
        profiler = SystemProfiler(
            frequency=11,
            duration=10,
            profiler_state=state,
            perf_mode="lbr",
            perf_dwarf_stack_size=DEFAULT_PERF_DWARF_STACK_SIZE,
            perf_inject=False,
            perf_node_attach=False,
            perf_memory_restart=True,
            perf_inline=True,
        )

    assert profiler._perf_fp is not None
    assert profiler._perf_dwarf is None
    lbr_cmd = profiler._perf_fp._get_perf_cmd()
    assert "--call-graph" in lbr_cmd
    assert "lbr" in lbr_cmd
    assert profiler._perf_fp._inline is True
    assert profiler._perf_fp._log_name == "perf (lbr mode)"


def test_perf_process_start_sets_private_start_time(tmp_path: Path) -> None:
    out_file = tmp_path / "perf.fp"
    out_file.touch()
    perf_proc = PerfProcess(
        frequency=11,
        stop_event=Event(),
        output_path=str(out_file),
        is_dwarf=False,
        inject_jit=False,
        extra_args=[],
        processes_to_profile=None,
        switch_timeout_s=30,
    )
    mock_popen = MagicMock()
    mock_popen.stdout.fileno.return_value = 1
    mock_popen.stderr.fileno.return_value = 2
    mock_popen.pid = 12345

    with patch("gprofiler.utils.perf_process.start_process", return_value=mock_popen), patch(
        "gprofiler.utils.perf_process.wait_event"
    ), patch("gprofiler.utils.perf_process.os.set_blocking"):
        perf_proc.start()

    assert perf_proc._start_time > 0.0
    # Immediately after start(), RSS check must NOT restart even if RSS is high.
    mock_psutil_proc = MagicMock()
    mock_psutil_proc.memory_info.return_value.rss = PerfProcess._PERF_MEMORY_USAGE_THRESHOLD * 2
    with patch("gprofiler.utils.perf_process.Process", return_value=mock_psutil_proc), patch.object(
        perf_proc, "restart"
    ) as mock_restart:
        perf_proc.restart_if_rss_exceeded()
        mock_restart.assert_not_called()


@pytest.mark.parametrize(
    "line,insert_dso,expected_frame",
    [
        ("\t 7f80 Foo::operator++0x10 (/app/bin)", False, "Foo::operator+"),
        ("\t 7f80 Foo::operator+=+0x4 (/app/bin)", False, "Foo::operator+="),
        ("\t 7f80 Foo::operator++(int)+0x12 (/app/bin)", True, "Foo::operator++(int) (/app/bin)"),
        ("\t 7f80 Foo::operator+ (/app/bin)", False, "Foo::operator+"),
    ],
)
def test_collapse_stack_preserves_cpp_plus_operators(line: str, insert_dso: bool, expected_frame: str) -> None:
    assert collapse_stack("prog", line, insert_dso_name=insert_dso) == f"prog;{expected_frame}"


def test_collapse_stack_inlined_frames_inherit_dso() -> None:
    # Raw perf script --inline output is leaf-first: inlined callees appear above their enclosing frame.
    stack = (
        "\tffffffff81082227 inner_kernel_inline (inlined)\n"
        "\tffffffff81082227 outer_kernel_fn+0x57 ([kernel.kallsyms])\n"
        "\t7f801234 std::vector<int>::push_back (inlined)\n"
        "\t7f801234 MyApp::run+0x42 (/usr/bin/myapp)\n"
    )
    assert (
        collapse_stack("myapp", stack, insert_dso_name=True)
        == "myapp;MyApp::run (/usr/bin/myapp);std::vector<int>::push_back (/usr/bin/myapp);"
        "outer_kernel_fn_[k];inner_kernel_inline_[k]"
    )
    assert (
        collapse_stack("myapp", stack, insert_dso_name=False)
        == "myapp;MyApp::run;std::vector<int>::push_back;outer_kernel_fn_[k];inner_kernel_inline_[k]"
    )


@pytest.mark.parametrize(
    "mangled,expected",
    [
        # Rust v0: simple crate::mod::fn
        ("_RNvNtCs1234_7mycrate3mod4func", "mycrate::mod::func"),
        # Rust v0: generic function with basic types
        ("_RINvCs1234_4core3fooimE", "core::foo<isize, u32>"),
        # Rust v0: closure
        ("_RNCNvCs1234_3app4main0", "app::main::{closure#0}"),
        # Rust v0: inherent impl + slice/ref
        ("_RNvMs_Cs1234_4coreRSNtCs1234_4core3foo3bar", "<&[core::foo]>::bar"),
        # Rust v0: LLVM suffix stripped
        ("_RNvCs1234_4main3run.llvm.987654321", "main::run"),
        # Rust legacy with hash + escapes
        (
            "_ZN4core3ptr42drop_in_place$LT$alloc..string..String$GT$17h0123456789abcdefE",
            "core::ptr::drop_in_place<alloc::string::String>",
        ),
        # Non-Rust C++ symbol must NOT be touched by legacy Rust demangler
        ("_ZN3Foo3barEv", "_ZN3Foo3barEv"),
        # Malformed v0 symbol must safely return original string
        ("_RNvINVALID", "_RNvINVALID"),
    ],
)
def test_demangle_rust_symbols(mangled: str, expected: str) -> None:
    assert demangle_symbol(mangled) == expected


def test_collapse_stack_demangles_rust_v0() -> None:
    stack = "\t 5501 _RNvNtCs1234_7mycrate3mod4func+0x2a (/app/rust_svc)"
    assert collapse_stack("rust_svc", stack) == "rust_svc;mycrate::mod::func"


def test_smart_mode_weighted_average_and_union_of_pids() -> None:
    # Weighted average: 100 samples of depth 5 vs 1 sample of depth 1 -> ~4.96 (not 3.0)
    weighted = get_average_frame_count(Counter({"a;b;c;d;e": 100, "a": 1}))
    assert weighted > 4.9

    fp_perf: ProcessToStackSampleCounters = defaultdict(Counter)
    fp_perf[100] = Counter({"app;a;b;c;d": 50, "app;x": 1})

    dwarf_perf: ProcessToStackSampleCounters = defaultdict(Counter)
    dwarf_perf[100] = Counter({"app;a;b": 10})
    dwarf_perf[200] = Counter({"cpp;main;work;inner": 20})  # PID only in DWARF!

    merged: ProcessToStackSampleCounters = defaultdict(Counter)
    add_highest_avg_depth_stacks_per_process(dwarf_perf, fp_perf, 1.0, merged)

    # PID 100 picks deeper FP stacks; PID 200 (DWARF-only) is preserved instead of dropped.
    assert merged[100] == fp_perf[100]
    assert merged[200] == dwarf_perf[200]


def _build_synthetic_gopclntab_v120(text_start: int, funcs: List[Tuple[int, int, str]]) -> bytes:
    """Build a minimal valid Go 1.20+ (0xfffffff1) `.gopclntab` section."""
    # Header: magic(4) + pad(2) + minLC(1) + ptrSize(1) + 8 uint64 words = 72 bytes
    nfunc = len(funcs)
    funcnametab = bytearray()
    name_offsets: List[int] = []
    for _, _, name in funcs:
        name_offsets.append(len(funcnametab))
        funcnametab.extend(name.encode("utf-8") + b"\x00")

    header_size = 72
    funcname_off = header_size
    funcdata_off = funcname_off + len(funcnametab)
    # Align to 4 bytes
    while funcdata_off % 4 != 0:
        funcnametab.append(0)
        funcdata_off += 1

    # functab has (2*nfunc + 1) uint32 entries, followed by `_func` records (entryoff u32, nameoff u32)
    functab_size = (2 * nfunc + 1) * 4
    funcdata = bytearray(functab_size)
    for i, (start, _end, _name) in enumerate(funcs):
        func_rec_off = len(funcdata)
        entry_off = start - text_start
        struct.pack_into("<II", funcdata, (2 * i) * 4, entry_off, func_rec_off)
        funcdata.extend(struct.pack("<II", entry_off, name_offsets[i]))
    # Sentinel end PC
    struct.pack_into("<I", funcdata, (2 * nfunc) * 4, funcs[-1][1] - text_start)

    header = struct.pack(
        "<IHBBQQQQQQQQ",
        _GO120_MAGIC,
        0,
        1,
        8,
        nfunc,
        0,
        text_start,
        funcname_off,
        0,
        0,
        0,
        funcdata_off,
    )
    return header + bytes(funcnametab) + bytes(funcdata)


def _build_synthetic_gopclntab_v116(funcs: List[Tuple[int, int, str]]) -> bytes:
    """Build a minimal valid Go 1.16 (0xfffffffa) `.gopclntab` section."""
    nfunc = len(funcs)
    funcnametab = bytearray()
    name_offsets: List[int] = []
    for _, _, name in funcs:
        name_offsets.append(len(funcnametab))
        funcnametab.extend(name.encode("utf-8") + b"\x00")

    header_size = 8 + 7 * 8
    funcname_off = header_size
    funcdata_off = funcname_off + len(funcnametab)
    while funcdata_off % 8 != 0:
        funcnametab.append(0)
        funcdata_off += 1

    functab_size = (2 * nfunc + 1) * 8
    funcdata = bytearray(functab_size)
    for i, (start, _end, _name) in enumerate(funcs):
        func_rec_off = len(funcdata)
        struct.pack_into("<QQ", funcdata, (2 * i) * 8, start, func_rec_off)
        funcdata.extend(struct.pack("<QI", start, name_offsets[i]))
    struct.pack_into("<Q", funcdata, (2 * nfunc) * 8, funcs[-1][1])

    header = struct.pack(
        "<IHBBQQQQQQQ",
        _GO116_MAGIC,
        0,
        1,
        8,
        nfunc,
        0,
        funcname_off,
        0,
        0,
        0,
        funcdata_off,
    )
    return header + bytes(funcnametab) + bytes(funcdata)


def _build_synthetic_gopclntab_v12(funcs: List[Tuple[int, int, str]]) -> bytes:
    """Build a minimal valid Go 1.2 (0xfffffffb) `.gopclntab` section."""
    nfunc = len(funcs)
    header_size = 16
    functab_size = (2 * nfunc + 1) * 8
    buf = bytearray(header_size + functab_size)
    struct.pack_into("<IHBBQ", buf, 0, _GO12_MAGIC, 0, 1, 8, nfunc)

    for i, (start, _end, name) in enumerate(funcs):
        name_off = len(buf)
        buf.extend(name.encode("utf-8") + b"\x00")
        while len(buf) % 8 != 0:
            buf.append(0)
        func_off = len(buf)
        buf.extend(struct.pack("<QI", start, name_off))
        struct.pack_into("<QQ", buf, header_size + (2 * i) * 8, start, func_off)
    struct.pack_into("<Q", buf, header_size + (2 * nfunc) * 8, funcs[-1][1])
    return bytes(buf)


def test_parse_gopclntab_versions() -> None:
    funcs = [
        (0x401000, 0x401100, "runtime.goexit"),
        (0x401100, 0x401250, "main.handleRequest"),
        (0x401250, 0x401400, "main.main"),
    ]
    for payload, text_vaddr in [
        (_build_synthetic_gopclntab_v120(0x401000, funcs), 0x401000),
        (_build_synthetic_gopclntab_v116(funcs), 0),
        (_build_synthetic_gopclntab_v12(funcs), 0),
    ]:
        symtab = parse_gopclntab(payload, text_vaddr=text_vaddr)
        assert symtab is not None
        assert symtab.lookup(0x401000) == "runtime.goexit"
        assert symtab.lookup(0x401188) == "main.handleRequest"
        assert symtab.lookup(0x4013FF) == "main.main"
        assert symtab.lookup(0x400FFF) is None
        assert symtab.lookup(0x401400) is None


def test_parse_elf64_with_gopclntab_and_collapse_stack(tmp_path: Path) -> None:
    funcs = [(0x401000, 0x401200, "main.work"), (0x401200, 0x401300, "main.main")]
    pclntab = _build_synthetic_gopclntab_v120(0x401000, funcs)
    shstrtab = b"\x00.text\x00.gopclntab\x00.shstrtab\x00"

    # Build a minimal valid ELF64 ET_EXEC binary on disk with 4 sections (null, .text, .gopclntab, .shstrtab)
    ehdr_size = 64
    pcln_off = ehdr_size
    shstr_off = pcln_off + len(pclntab)
    shoff = shstr_off + len(shstrtab)

    ehdr = bytearray(ehdr_size)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2  # ELFCLASS64
    ehdr[5] = 1  # ELFDATA2LSB
    ehdr[6] = 1  # EV_CURRENT
    struct.pack_into("<HHIQQQIHHHHHH", ehdr, 16, 2, 62, 1, 0x401000, 0, shoff, 0, ehdr_size, 0, 0, 64, 4, 3)

    sh_null = bytes(64)
    sh_text = struct.pack("<IIQQQQIIQQ", 1, 1, 6, 0x401000, 0x1000, 0x300, 0, 0, 16, 0)
    sh_pcln = struct.pack("<IIQQQQIIQQ", 7, 1, 2, 0x500000, pcln_off, len(pclntab), 0, 0, 8, 0)
    sh_shstr = struct.pack("<IIQQQQIIQQ", 18, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)

    elf_path = tmp_path / "stripped_go_app"
    elf_path.write_bytes(bytes(ehdr) + pclntab + shstrtab + sh_null + sh_text + sh_pcln + sh_shstr)

    parsed = _parse_elf64_sections(str(elf_path))
    assert parsed is not None
    is_pie, text_vaddr, text_file_off, data = parsed
    assert is_pie is False
    assert text_vaddr == 0x401000
    assert text_file_off == 0x1000
    symtab = parse_gopclntab(data, is_pie=is_pie, text_vaddr=text_vaddr, text_file_offset=text_file_off)
    assert isinstance(symtab, GoSymbolTable)

    symbolizer = GoSymbolizer()
    symbolizer._pid_cache[4242] = ("/app/stripped_go_app", 0, symtab)

    raw_stack = "\t 401050 [unknown] (/app/stripped_go_app)\n" "\t 401210 [unknown] (/app/stripped_go_app)\n"
    collapsed = collapse_stack("mygo", raw_stack, insert_dso_name=False, pid=4242, go_symbolizer=symbolizer)
    assert collapsed == "mygo;main.main;main.work"


def test_pyspy_annotation_and_flags(tmp_path: Path) -> None:
    state = _make_profiler_state(tmp_path)

    with patch("gprofiler.profilers.python.resource_path", return_value="/usr/bin/py-spy"), patch(
        "gprofiler.profilers.python.is_linux", return_value=True
    ):
        default_pyspy = PySpyProfiler(11, 10, state, add_versions=True, python_pyspy_process=[])
        default_cmd = default_pyspy._make_command(123, "/tmp/out.col", 10)
        assert "--nonblocking" in default_cmd
        assert "--native" not in default_cmd
        assert "--gil" in default_cmd

        native_nogil_pyspy = PySpyProfiler(
            11, 10, state, add_versions=True, python_pyspy_process=[], native=True, gil=False
        )
        native_cmd = native_nogil_pyspy._make_command(123, "/tmp/out.col", 10)
        assert "--native" in native_cmd
        assert "--nonblocking" not in native_cmd
        assert "--gil" not in native_cmd

        idle_pyspy = PySpyProfiler(11, 10, state, add_versions=True, python_pyspy_process=[], idle=True, gil=True)
        idle_cmd = idle_pyspy._make_command(123, "/tmp/out.col", 10)
        assert "--idle" in idle_cmd
        assert "--nonblocking" in idle_cmd
        assert "--gil" not in idle_cmd

    stacks: StackToSampleCount = Counter(
        {
            "python3;main (/app/main.py:10);dot (/usr/lib/libopenblas.so);c_helper (helper.c:42)": 5,
            "python3;already_tagged (/app/a.py:1)_[p]": 2,
        }
    )
    annotated = _annotate_pyspy_stacks(stacks, native=True)
    assert (
        annotated["python3;main (/app/main.py:10)_[p];dot (/usr/lib/libopenblas.so)_[pn];c_helper (helper.c:42)_[pn]"]
        == 5
    )
    assert annotated["python3;already_tagged (/app/a.py:1)_[p]"] == 2


def test_python_threshold_fallback_creates_pyspy(tmp_path: Path) -> None:
    state = _make_profiler_state(tmp_path)
    mock_ebpf = MagicMock()
    mock_ebpf.should_skip_due_to_python_threshold.return_value = True

    with patch("gprofiler.profilers.python.get_arch", return_value="x86_64"), patch(
        "gprofiler.profilers.python.is_windows", return_value=False
    ), patch.object(PythonProfiler, "_create_ebpf_profiler", return_value=mock_ebpf, create=True):
        profiler = PythonProfiler(
            frequency=11,
            duration=10,
            profiler_state=state,
            python_mode="auto",
            python_add_versions=True,
            python_pyperf_user_stacks_pages=None,
            python_pyperf_verbose=False,
            python_pyspy_process=[],
            python_skip_pyperf_profiler_above=5,
        )
        assert profiler._ebpf_profiler is mock_ebpf
        assert profiler._pyspy_profiler is None

        with patch.object(PySpyProfiler, "start") as mock_pyspy_start, patch.object(
            PySpyProfiler, "snapshot", return_value={}
        ) as mock_pyspy_snapshot:
            profiler.start()
            assert profiler._ebpf_profiler is None
            assert isinstance(profiler._pyspy_profiler, PySpyProfiler)
            mock_pyspy_start.assert_called_once()
            assert profiler.snapshot() == {}
            mock_pyspy_snapshot.assert_called_once()


def test_add_versions_keeps_exited_process_and_batches_lookups() -> None:
    stacks_by_pid: ProcessToStackSampleCounters = defaultdict(Counter)
    stacks_by_pid[999999] = Counter({"python;foo (/app/foo.py:1)": 3})

    with patch("gprofiler.profilers.python.Process", side_effect=NoSuchProcess(999999)):
        enriched = _add_versions_to_stacks(stacks_by_pid)
    assert enriched[999999] == stacks_by_pid[999999]

    # Batching check: multiple stacks for one process should invoke get_modules_versions only ONCE.
    mock_proc = MagicMock()
    multi_stacks: StackToSampleCount = Counter(
        {
            "python;a (/venv/site-packages/pkg/a.py:1)": 2,
            "python;b (/venv/site-packages/pkg/b.py:2)": 4,
        }
    )
    fake_versions: Dict[str, Optional[Tuple[str, str]]] = {
        "/venv/site-packages/pkg/a.py": ("pkg", "1.2.3"),
        "/venv/site-packages/pkg/b.py": ("pkg", "1.2.3"),
    }
    with patch("gprofiler.profilers.python.get_modules_versions", return_value=fake_versions) as mock_get_vers:
        result = _add_versions_to_process_stacks(mock_proc, multi_stacks)
    mock_get_vers.assert_called_once()
    assert result["python;a (/venv/site-packages/pkg/a.py:1 [pkg==1.2.3])"] == 2
    assert result["python;b (/venv/site-packages/pkg/b.py:2 [pkg==1.2.3])"] == 4


def test_python_version_regex_matches_314_and_315() -> None:
    assert _PY_VERSION_STRING_PATTERN.findall(b"\x003.14.2\x00") == [b"3.14.2"]
    assert _PY_VERSION_STRING_PATTERN.findall(b"\x003.15.0\x00") == [b"3.15.0"]
    assert _PY_VERSION_STRING_PATTERN.findall(b"\x003.13.1\x00") == [b"3.13.1"]
