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
import json
import signal
import struct
from pathlib import Path
from threading import Event
from typing import Any, List, Tuple
from unittest.mock import MagicMock, patch

import pytest

from gprofiler.consts import OFFCPU_PROFILING_MODE
from gprofiler.gprofiler_types import UserArgs
from gprofiler.merge import merge_profiles
from gprofiler.metadata.enrichment import EnrichmentOptions
from gprofiler.profiler_state import ProfilerState
from gprofiler.profilers.factory import get_profilers
from gprofiler.profilers.offcpu import OffCpuProfiler
from gprofiler.system_metrics import Metrics
from gprofiler.utils.offcpu_symbolizer import (
    AddressMapEntry,
    ElfSymbolTable,
    KernelSymbolizer,
    OffCpuSymbolizer,
    batch_resolve_elf64_symbols,
    classify_offcpu_stack,
    classify_python_offcpu_stack,
    parse_asyncio_offcpu_text,
    parse_elf64_index,
    parse_elf64_symbols,
    parse_kallsyms_text,
    parse_offcpu_dump,
    parse_perf_map_text,
    parse_proc_maps_text,
    parse_pyspy_offcpu_text,
    should_keep_offcpu_category,
)


def _make_profiler_state(tmp_path: Path, insert_dso_name: bool = False) -> ProfilerState:
    return ProfilerState(
        stop_event=Event(),
        storage_dir=str(tmp_path),
        profile_spawned_processes=False,
        insert_dso_name=insert_dso_name,
        profiling_mode=OFFCPU_PROFILING_MODE,
        container_names_client=None,
        processes_to_profile=None,
        max_processes_per_profiler=0,
        max_system_processes_for_system_profilers=0,
    )


def _build_synthetic_elf64_with_symtab(path: Path, funcs: List[Tuple[int, int, str]], *, is_pie: bool = False) -> None:
    """Create a minimal valid ELF64 binary with PT_LOAD + .symtab + .strtab + .shstrtab."""
    strtab = bytearray(b"\x00")
    symtab = bytearray(24)  # STN_UNDEF
    for addr, size, name in funcs:
        name_off = len(strtab)
        strtab.extend(name.encode("utf-8") + b"\x00")
        # Elf64_Sym: st_name(I), st_info(B), st_other(B), st_shndx(H), st_value(Q), st_size(Q)
        st_info = (1 << 4) | 2  # STB_GLOBAL | STT_FUNC
        symtab.extend(struct.pack("<IBBHQQ", name_off, st_info, 0, 1, addr, size))

    shstrtab = b"\x00.symtab\x00.strtab\x00.shstrtab\x00"

    ehdr_size = 64
    phdr_size = 56
    phoff = ehdr_size
    sym_off = phoff + phdr_size
    str_off = sym_off + len(symtab)
    shstr_off = str_off + len(strtab)
    shoff = shstr_off + len(shstrtab)

    e_type = 3 if is_pie else 2  # ET_DYN vs ET_EXEC
    ehdr = bytearray(ehdr_size)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2  # ELFCLASS64
    ehdr[5] = 1  # ELFDATA2LSB
    ehdr[6] = 1  # EV_CURRENT
    struct.pack_into(
        "<HHIQQQIHHHHHH",
        ehdr,
        16,
        e_type,
        62,
        1,
        0x1000 if is_pie else 0x401000,
        phoff,
        shoff,
        0,
        ehdr_size,
        phdr_size,
        1,
        64,
        4,
        3,
    )

    # PT_LOAD executable segment: vaddr == file_offset for simplicity (exec_vaddr_minus_offset == 0)
    phdr = struct.pack("<IIQQQQQQ", 1, 5, 0x1000, 0x1000 if is_pie else 0x401000, 0, 0x2000, 0x2000, 0x1000)

    sh_null = bytes(64)
    sh_symtab = struct.pack("<IIQQQQIIQQ", 1, 2, 0, 0, sym_off, len(symtab), 2, 1, 8, 24)
    sh_strtab = struct.pack("<IIQQQQIIQQ", 9, 3, 0, 0, str_off, len(strtab), 0, 0, 1, 0)
    sh_shstr = struct.pack("<IIQQQQIIQQ", 17, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)

    path.write_bytes(
        bytes(ehdr) + phdr + bytes(symtab) + bytes(strtab) + shstrtab + sh_null + sh_symtab + sh_strtab + sh_shstr
    )


def test_kallsyms_parsing_and_lookup() -> None:
    text = (
        "0000000000000000 T zeroed_out\n"
        "ffffffff81001000 T __schedule\n"
        "ffffffff81002000 t tcp_recvmsg\n"
        "ffffffff81003000 D some_data_var\n"
        "ffffffff81004000 W futex_wait_queue\n"
    )
    addrs, names = parse_kallsyms_text(text)
    ksym = KernelSymbolizer(addrs, names)
    assert ksym.resolve(0xFFFFFFFF81001040) == "__schedule_[k]"
    assert ksym.resolve(0xFFFFFFFF81002500) == "tcp_recvmsg_[k]"
    assert ksym.resolve(0xFFFFFFFF81004010) == "futex_wait_queue_[k]"
    assert ksym.resolve(0x0000000000001000) == "[unknown]_[k]"


def test_parse_elf64_symtab_and_pie(tmp_path: Path) -> None:
    elf_path = tmp_path / "rust_app"
    _build_synthetic_elf64_with_symtab(
        elf_path,
        [
            (0x1000, 0x100, "_RNvNtCs1234_7mycrate2db5query"),
            (0x1100, 0x80, "handle_request"),
        ],
        is_pie=True,
    )

    symtab = parse_elf64_symbols(str(elf_path))
    assert isinstance(symtab, ElfSymbolTable)
    assert symtab.is_pie is True
    assert symtab.lookup(0x1020) == "_RNvNtCs1234_7mycrate2db5query"
    assert symtab.lookup(0x1140) == "handle_request"
    assert symtab.lookup(0x2000) is None


def test_parse_proc_maps_and_perf_map() -> None:
    maps_text = (
        "555555554000-555555555000 r--p 00000000 08:01 123 /app/server\n"
        "555555555000-555555559000 r-xp 00001000 08:01 123 /app/server\n"
        "7f0000000000-7f0000100000 r-xp 00000000 00:00 0 [vdso]\n"
    )
    entries = parse_proc_maps_text(maps_text)
    assert len(entries) == 2
    assert entries[0] == AddressMapEntry(0x555555555000, 0x555555559000, 0x1000, "/app/server")
    assert entries[1].path == "[vdso]"

    starts, ends, names = parse_perf_map_text("7f1000 100 JIT::executeQuery\n7f2000 80 JIT::main\n")
    assert starts == (0x7F1000, 0x7F2000)
    assert ends == (0x7F1100, 0x7F2080)
    assert names == ("JIT::executeQuery", "JIT::main")


def test_parse_offcpu_dump_full_stack_symbolization() -> None:
    ksym = KernelSymbolizer(
        addrs=(0xFFFFFFFF81001000, 0xFFFFFFFF81002000),
        names=("__schedule", "tcp_recvmsg"),
    )
    sym = OffCpuSymbolizer(kernel_symbolizer=ksym)
    sym._pid_maps[42] = (
        [0x555555555000],
        [AddressMapEntry(0x555555555000, 0x555555559000, 0x1000, "/app/rust_svc")],
    )
    sym._dso_symtabs[(42, "/app/rust_svc")] = ElfSymbolTable(
        starts=(0x1000, 0x1100),
        ends=(0x1100, 0x1200),
        names=("_RNvNtCs1234_7mycrate2db5query", "main"),
        is_pie=True,
        exec_vaddr_minus_offset=0,
    )

    # Raw BPF stacks are leaf-first: query -> main (user), __schedule -> tcp_recvmsg (kernel)
    raw = (
        "42 rust_svc 15000 555555555020,555555555110 ffffffff81001010,ffffffff81002030\n"
        "42 rust_svc 5000 555555555020,555555555110 ffffffff81001010,ffffffff81002030\n"
    )
    parsed = parse_offcpu_dump(raw, symbolizer=sym, insert_dso_name=False)
    assert parsed[42] == {"rust_svc;main;mycrate::db::query;tcp_recvmsg_[k];__schedule_[k]": 20000}


def test_offcpu_profiler_command_metadata_and_snapshot(tmp_path: Path) -> None:
    state = _make_profiler_state(tmp_path)
    profiler = OffCpuProfiler(
        frequency=11,
        duration=1,
        profiler_state=state,
        offcpu_mode="enabled",
        offcpu_min_block_us=2000,
        offcpu_max_block_us=5000000,
        offcpu_state="uninterruptible,interruptible",
        offcpu_path="/usr/local/bin/offcpu",
        offcpu_verbose=True,
    )

    cmd = profiler._build_command()
    assert cmd[0] == "/usr/local/bin/offcpu"
    assert "--min-block-us" in cmd and "2000" in cmd
    assert "--max-block-us" in cmd and "5000000" in cmd
    assert "--state" in cmd and "uninterruptible,interruptible" in cmd
    assert "--verbose" in cmd

    meta = profiler.get_profile_metadata()
    assert meta["sampling_event"] == "off-cpu"
    assert meta["offcpu_unit"] == "microseconds"
    assert meta["offcpu_min_block_us"] == 2000

    # Simulate running offcpu process dumping a snapshot file on SIGUSR2
    mock_proc = MagicMock()
    mock_proc.poll.return_value = None

    def _fake_signal(sig: int) -> None:
        assert sig == signal.SIGUSR2
        # Verify an in-progress .tmp file is ignored until the final renamed dump exists.
        Path(f"{profiler._output_path}.12345.tmp").write_text("", encoding="utf-8")
        dump_file = Path(f"{profiler._output_path}.12345")
        dump_file.write_text("777 my_app 8500 - ffffffff81002010\n", encoding="utf-8")

    mock_proc.send_signal.side_effect = _fake_signal
    profiler._process = mock_proc
    profiler._kernel_symbolizer = KernelSymbolizer((0xFFFFFFFF81002000,), ("io_schedule",))

    with patch.object(state.stop_event, "wait", return_value=False), patch.object(
        profiler, "_refresh_cgroup_filter_file"
    ), patch.object(profiler, "_refresh_go_probes_file", return_value=0), patch.object(
        profiler, "_discover_python_processes", return_value=[]
    ):
        result = profiler.snapshot()

    assert 777 in result
    assert result[777].stacks == {"my_app;[io:disk];io_schedule_[k]": 8500}
    # Dump file must be cleaned up after snapshot
    assert not Path(f"{profiler._output_path}.12345").exists()


def test_offcpu_mode_selected_by_factory(tmp_path: Path) -> None:
    state = _make_profiler_state(tmp_path)
    user_args: UserArgs = {
        "profiling_mode": OFFCPU_PROFILING_MODE,
        "offcpu_mode": "enabled",
        "offcpu_min_block_us": 1000,
        "offcpu_max_block_us": 0,
        "offcpu_state": "all",
        "offcpu_categorize": True,
        "offcpu_filter": "all",
        "offcpu_scope": "auto",
        "offcpu_include_namespaces": None,
        "offcpu_exclude_namespaces": "kube-system,gke-system",
        "offcpu_go_io": False,
        "offcpu_go_io_namespaces": None,
        "offcpu_python": True,
        "offcpu_path": "/usr/local/bin/offcpu",
        "offcpu_verbose": False,
        "frequency": 11,
        "duration": 60,
        "min_duration": 0,
    }
    with patch("gprofiler.profilers.factory.is_windows", return_value=False), patch(
        "gprofiler.profilers.factory.get_arch", return_value="x86_64"
    ):
        system_profiler, process_profilers = get_profilers(user_args, profiler_state=state)

    assert isinstance(system_profiler, OffCpuProfiler)
    assert process_profilers == []


def test_offcpu_container_nspid_python_perf_map(tmp_path: Path) -> None:
    """Verify Python 3.12+ PYTHONPERFSUPPORT=1 /tmp/perf-<nspid>.map resolution in containers."""
    perf_map_file = tmp_path / "perf-1.map"
    perf_map_file.write_text(
        "7f0000001000 40 py::execute:/app/db.py\n" "7f0000002000 40 py::get_user:/app/views.py\n",
        encoding="utf-8",
    )

    ksym = KernelSymbolizer((0xFFFFFFFF81001000, 0xFFFFFFFF81002000), ("__schedule", "tcp_recvmsg"))
    sym = OffCpuSymbolizer(kernel_symbolizer=ksym)
    # Anonymous RX trampoline mapping (empty dso path), as created by CPython perf trampolines
    sym._pid_maps[4242] = ([0x7F0000000000], [AddressMapEntry(0x7F0000000000, 0x7F0000010000, 0, "")])

    real_open = open

    def _fake_open(path: str, *args: object, **kwargs: object) -> object:
        if path == "/proc/4242/root/tmp/perf-1.map":
            return real_open(perf_map_file, *args, **kwargs)  # type: ignore[call-overload]
        raise FileNotFoundError(path)

    with patch("gprofiler.utils.offcpu_symbolizer.get_process_nspid", return_value=1), patch(
        "builtins.open", side_effect=_fake_open
    ):
        raw = "4242 python3 12500 7f0000001010,7f0000002010 ffffffff81001010,ffffffff81002020\n"
        parsed = parse_offcpu_dump(raw, symbolizer=sym, insert_dso_name=False)

    assert parsed[4242] == {
        "python3;py::get_user:/app/views.py_[p];py::execute:/app/db.py_[p];tcp_recvmsg_[k];__schedule_[k]": 12500
    }


def test_mutex_lock_is_scoped_per_profiling_mode() -> None:
    from gprofiler.utils import grab_gprofiler_mutex

    acquired: List[str] = []

    def _fake_run_in_ns(_ns: List[str], fn: object) -> None:
        fn()  # type: ignore[operator]

    with patch("gprofiler.utils.run_in_ns_wrapper", side_effect=_fake_run_in_ns), patch(
        "gprofiler.utils.try_acquire_mutex", side_effect=acquired.append
    ):
        assert grab_gprofiler_mutex("cpu") is True
        assert grab_gprofiler_mutex("offcpu") is True

    assert acquired == ["\x00gprofiler_lock", "\x00gprofiler_lock_offcpu"]


def test_hwmetrics_removed_from_profile_header() -> None:
    enrichment_options = EnrichmentOptions(
        profile_api_version=None,
        container_names=False,
        application_identifiers=False,
        application_identifier_args_filters=[],
        application_metadata=False,
    )
    header = merge_profiles(
        perf_pid_to_profiles={},
        process_profiles={},
        container_names_client=None,
        enrichment_options=enrichment_options,
        metadata={"profiling_mode": "cpu"},
        metrics=Metrics(cpu_avg=1.0, mem_avg=2.0),
        external_app_metadata={},
    ).split("\n", maxsplit=1)[0]
    parsed_header = json.loads(header[2:])
    assert "hwmetrics" not in parsed_header
    assert "htmlblob" not in parsed_header
    assert parsed_header["metrics"] == {"cpu_avg": 1.0, "mem_avg": 2.0}


def test_streaming_elf64_batch_resolve_and_gopclntab_seek(tmp_path: Path) -> None:
    from gprofiler.utils.go_symbols import parse_gopclntab_header, resolve_gopclntab_from_file
    from tests.test_native_and_python_improvements import (
        _build_synthetic_gopclntab_v12,
        _build_synthetic_gopclntab_v116,
        _build_synthetic_gopclntab_v120,
    )

    # 1) Streaming ELF64 .symtab batch resolution (exact + unsized + miss)
    elf_path = tmp_path / "cpp_app"
    _build_synthetic_elf64_with_symtab(
        elf_path,
        [
            (0x1000, 0x100, "_RNvNtCs1234_7mycrate2db5query"),
            (0x1100, 0x80, "handle_request"),
            (0x2000, 0, "unsized_asm_helper"),
        ],
        is_pie=True,
    )
    index = parse_elf64_index(str(elf_path))
    assert index is not None
    assert index.is_pie is True
    resolved = batch_resolve_elf64_symbols(str(elf_path), index, [0x1020, 0x1140, 0x2030, 0x99999])
    assert resolved == {
        0x1020: "_RNvNtCs1234_7mycrate2db5query",
        0x1140: "handle_request",
        0x2030: "unsized_asm_helper",
        0x99999: None,
    }

    # 2) Seek-based .gopclntab lookup across Go 1.2 / 1.16 / 1.20+ without loading full section
    go_funcs = [
        (0x401000, 0x401100, "runtime.goexit"),
        (0x401100, 0x401250, "main.handleRequest"),
        (0x401250, 0x401400, "main.main"),
    ]
    for name, payload, text_vaddr in [
        ("v120", _build_synthetic_gopclntab_v120(0x401000, go_funcs), 0x401000),
        ("v116", _build_synthetic_gopclntab_v116(go_funcs), 0),
        ("v12", _build_synthetic_gopclntab_v12(go_funcs), 0),
    ]:
        pcln_file = tmp_path / f"go_{name}.bin"
        pcln_file.write_bytes(b"\x00" * 64 + payload)
        go_idx = parse_gopclntab_header(payload[:128], 64, len(payload), text_vaddr=text_vaddr)
        assert go_idx is not None
        with open(pcln_file, "rb") as f:
            go_res = resolve_gopclntab_from_file(f, go_idx, [0x400FFF, 0x401000, 0x401188, 0x4013FF, 0x401400])
        assert go_res == {
            0x400FFF: None,
            0x401000: "runtime.goexit",
            0x401188: "main.handleRequest",
            0x4013FF: "main.main",
            0x401400: None,
        }

    # 3) End-to-end OffCpuSymbolizer batch prefetch using real ELF file on disk
    ksym = KernelSymbolizer((0xFFFFFFFF81001000,), ("__schedule",))
    sym = OffCpuSymbolizer(kernel_symbolizer=ksym)
    sym._pid_maps[99] = (
        [0x555555555000],
        [AddressMapEntry(0x555555555000, 0x555555559000, 0x1000, str(elf_path))],
    )
    raw = "99 cpp_app 4200 555555555020,555555555140 ffffffff81001010\n"
    parsed = parse_offcpu_dump(raw, symbolizer=sym, insert_dso_name=False)
    assert parsed[99] == {"cpp_app;handle_request;mycrate::db::query;__schedule_[k]": 4200}


def test_offcpu_io_categorization_filtering_and_go_netpoll_tags() -> None:
    assert classify_offcpu_stack(["vfs_read_[k]", "ext4_file_read_iter_[k]", "io_schedule_[k]"]) == ("[io:disk]", "io")
    assert classify_offcpu_stack(["__sys_recvfrom_[k]", "tcp_recvmsg_[k]", "__schedule_[k]"]) == ("[io:network]", "io")
    assert classify_offcpu_stack(["vfs_read_[k]", "pipe_read_[k]", "__schedule_[k]"]) == ("[io:pipe]", "io")
    assert classify_offcpu_stack(["do_futex_[k]", "futex_wait_queue_[k]"]) == ("[wait:lock]", "lock")
    assert classify_offcpu_stack(["do_epoll_wait_[k]", "ep_poll_[k]"]) == ("[wait:epoll]", "idle")
    assert classify_offcpu_stack(["hrtimer_nanosleep_[k]", "__schedule_[k]"]) == ("[wait:sleep]", "idle")
    assert classify_offcpu_stack(["vfs_write_[k]", "__schedule_[k]"]) == ("[io:vfs]", "io")
    assert classify_offcpu_stack([], bpf_reason_tag="@go_net_read") == ("[io:go_net_read]", "io")
    assert classify_offcpu_stack([], bpf_reason_tag="@go_net_write") == ("[io:go_net_write]", "io")

    assert should_keep_offcpu_category("[io:disk]", "io", "no-idle") is True
    assert should_keep_offcpu_category("[wait:epoll]", "idle", "no-idle") is False
    assert should_keep_offcpu_category("[io:go_net_read]", "io", "io") is True
    assert should_keep_offcpu_category("[io:go_net_read]", "io", "go") is True
    assert should_keep_offcpu_category("[wait:lock]", "lock", "io") is False
    assert should_keep_offcpu_category("[wait:lock]", "lock", "io,lock") is True

    ksym = KernelSymbolizer(
        addrs=(0xFFFFFFFF81001000, 0xFFFFFFFF81002000, 0xFFFFFFFF81003000),
        names=("io_schedule", "do_epoll_wait", "futex_wait_queue"),
    )
    sym = OffCpuSymbolizer(kernel_symbolizer=ksym)
    sym._pid_maps[7] = (
        [0x401000],
        [AddressMapEntry(0x401000, 0x405000, 0x1000, "/app/gosvc")],
    )
    sym._dso_symtabs[(7, "/app/gosvc")] = ElfSymbolTable(
        starts=(0x401000, 0x401100),
        ends=(0x401100, 0x401200),
        names=("runtime.netpollblock", "main.queryDB"),
        is_pie=False,
        exec_vaddr_minus_offset=0,
    )

    raw = (
        "7 gosvc 10000 401010,401120 @go_net_read\n"
        "7 gosvc 5000 - ffffffff81001010\n"
        "7 gosvc 90000 - ffffffff81002010\n"
        "7 gosvc 3000 - ffffffff81003010\n"
    )
    all_cat = parse_offcpu_dump(raw, symbolizer=sym, categorize=True, filter_spec="all")
    assert all_cat[7] == {
        "gosvc;[io:go_net_read];main.queryDB;runtime.netpollblock": 10000,
        "gosvc;[io:disk];io_schedule_[k]": 5000,
        "gosvc;[wait:epoll];do_epoll_wait_[k]": 90000,
        "gosvc;[wait:lock];futex_wait_queue_[k]": 3000,
    }

    io_only = parse_offcpu_dump(raw, symbolizer=sym, categorize=True, filter_spec="io")
    assert io_only[7] == {
        "gosvc;[io:go_net_read];main.queryDB;runtime.netpollblock": 10000,
        "gosvc;[io:disk];io_schedule_[k]": 5000,
    }

    no_idle = parse_offcpu_dump(raw, symbolizer=sym, categorize=True, filter_spec="no-idle")
    assert "gosvc;[wait:epoll];do_epoll_wait_[k]" not in no_idle[7]
    assert no_idle[7]["gosvc;[wait:lock];futex_wait_queue_[k]"] == 3000


def test_find_go_symbol_file_offsets_in_stripped_go120_elf(tmp_path: Path) -> None:
    from gprofiler.utils.go_symbols import find_go_symbol_file_offsets
    from tests.test_native_and_python_improvements import _build_synthetic_gopclntab_v120

    funcs = [
        (0x401000, 0x401080, "runtime.netpollblock"),
        (0x401080, 0x4010C0, "runtime.netpollblockcommit"),
        (0x4010C0, 0x401180, "runtime.netpollready"),
        (0x401180, 0x401200, "main.main"),
    ]
    pclntab = _build_synthetic_gopclntab_v120(0x401000, funcs)
    shstrtab = b"\x00.text\x00.gopclntab\x00.shstrtab\x00"

    ehdr_size = 64
    phdr_size = 56
    phoff = ehdr_size
    pcln_off = phoff + phdr_size
    shstr_off = pcln_off + len(pclntab)
    shoff = shstr_off + len(shstrtab)

    ehdr = bytearray(ehdr_size)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2
    ehdr[5] = 1
    ehdr[6] = 1
    struct.pack_into("<HHIQQQIHHHHHH", ehdr, 16, 2, 62, 1, 0x401000, phoff, shoff, 0, ehdr_size, phdr_size, 1, 64, 4, 3)

    # PT_LOAD executable segment: vaddr 0x401000 -> file offset 0x1000
    phdr = struct.pack("<IIQQQQQQ", 1, 5, 0x1000, 0x401000, 0, 0x2000, 0x2000, 0x1000)
    sh_null = bytes(64)
    sh_text = struct.pack("<IIQQQQIIQQ", 1, 1, 6, 0x401000, 0x1000, 0x200, 0, 0, 16, 0)
    sh_pcln = struct.pack("<IIQQQQIIQQ", 7, 1, 2, 0x500000, pcln_off, len(pclntab), 0, 0, 8, 0)
    sh_shstr = struct.pack("<IIQQQQIIQQ", 18, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)

    elf_path = tmp_path / "go120_svc"
    elf_path.write_bytes(bytes(ehdr) + phdr + pclntab + shstrtab + sh_null + sh_text + sh_pcln + sh_shstr)

    offsets = find_go_symbol_file_offsets(str(elf_path))
    assert offsets == {
        "runtime.netpollblock": 0x1000,
        "runtime.netpollblockcommit": 0x1080,
        "runtime.netpollready": 0x10C0,
    }


def test_python_offcpu_classification_and_parsing() -> None:
    assert classify_python_offcpu_stack(
        ["handle (app/views.py:10)", "execute (pymysql/cursors.py:140)", "read (socket.py:700)"]
    ) == ("[io:py_network]", "io")
    assert classify_python_offcpu_stack(["run (app/job.py:5)", "wait (subprocess.py:1274)"]) == ("[io:py_disk]", "io")
    assert classify_python_offcpu_stack(["worker (app/q.py:8)", "wait (threading.py:337)"]) == (
        "[wait:py_lock]",
        "lock",
    )
    assert classify_python_offcpu_stack(["main (app.py:1)", "select (selectors.py:435)"]) == ("[wait:py_idle]", "idle")
    assert classify_python_offcpu_stack(
        ["Thread.run (threading.py:1014)", "_worker (concurrent/futures/thread.py:97)"]
    ) == ("[wait:py_idle]", "idle")
    assert classify_python_offcpu_stack(["fetch (app/client.py:22)", "get (httpx/_client.py:1750)"], is_async=True) == (
        "[io:py_async_network]",
        "io",
    )
    assert classify_python_offcpu_stack(["heartbeat (app/bg.py:9)", "sleep (asyncio/tasks.py:660)"], is_async=True) == (
        "[wait:py_async_sleep]",
        "idle",
    )

    raw_pyspy = (
        "handle (app/views.py:10);execute (pymysql/cursors.py:140) 5\n"
        "main (app.py:1);EpollSelector.select (selectors.py:435) 20\n"
        "Thread.run (threading.py:1014);_worker (concurrent/futures/thread.py:97) 50\n"
    )
    parsed = parse_pyspy_offcpu_text(
        raw_pyspy, comm="python", sample_rate_hz=10, categorize=True, filter_spec="no-idle"
    )
    assert parsed == {
        "python;[io:py_network];handle (app/views.py:10)_[p];execute (pymysql/cursors.py:140)_[p]": 500_000
    }

    raw_async = (
        "fetch_orders (app/api.py:42);get (httpx/_client.py:1750) 250000\n"
        "ticker (app/bg.py:10);sleep (asyncio/tasks.py:660) 900000\n"
    )
    parsed_async = parse_asyncio_offcpu_text(raw_async, comm="python", categorize=True, filter_spec="no-idle")
    assert parsed_async == {
        "python;[io:py_async_network];fetch_orders (app/api.py:42)_[p];get (httpx/_client.py:1750)_[p]": 250_000
    }


def test_python_asyncio_offcpu_sampler_end_to_end(tmp_path: Path) -> None:
    import asyncio

    from gprofiler import python_asyncio_offcpu

    async def _run() -> None:
        python_asyncio_offcpu.start(interval_s=0.02, dump_sec=0.05, output_dir=str(tmp_path))
        try:
            evt = asyncio.Event()

            async def _wait_for_io() -> None:
                await evt.wait()

            task = asyncio.create_task(_wait_for_io())
            await asyncio.sleep(0.12)
            evt.set()
            await task
        finally:
            python_asyncio_offcpu.stop()

    asyncio.run(_run())

    col_files = list(tmp_path.glob("gprofiler-asyncio-offcpu-*.col"))
    assert col_files, "Expected asyncio off-CPU dump file to be flushed"
    combined = "\n".join(p.read_text(encoding="utf-8") for p in col_files)
    parsed = parse_asyncio_offcpu_text(combined, comm="python", categorize=True, filter_spec="no-idle")
    assert any("_wait_for_io" in stack and "[wait:py_async_lock]" in stack for stack in parsed)


def test_cgroup_discovery_system_exclusions_and_k8s_policy(tmp_path: Path) -> None:
    from gprofiler.utils.cgroup_discovery import (
        DEFAULT_EXCLUDED_K8S_NAMESPACES,
        CgroupDiscoveryResult,
        K8sPodInfo,
        evaluate_k8s_pod_policy,
        extract_pod_uid_from_cgroup_path,
        is_system_daemon_comm,
        parse_cgroup_v2_path_from_text,
    )

    # 1) Critical container runtime & node daemons must always be excluded.
    for daemon in (
        "containerd",
        "containerd-shim",
        "containerd-shim-runc-v2",
        "kubelet",
        "dockerd",
        "runc",
        "k3s",
        "kube-proxy",
        "systemd-journald",
        "gke-metadata-se",
        "gprofiler",
    ):
        assert is_system_daemon_comm(daemon) is True
    for app in ("python", "demo-app", "mass", "traefik", "clickhouse-serv", "pirindb"):
        assert is_system_daemon_comm(app) is False

    # 2) Pod UID extraction across systemd and cgroupfs layouts.
    systemd_cg = (
        "/kubepods.slice/kubepods-burstable.slice/"
        "kubepods-burstable-pod12345678_1234_5678_9abc_def012345678.slice/cri-containerd-abcd.scope"
    )
    cgroupfs_cg = "/kubepods/burstable/pod12345678-1234-5678-9abc-def012345678/abcdef1234"
    assert extract_pod_uid_from_cgroup_path(systemd_cg) == "12345678-1234-5678-9abc-def012345678"
    assert extract_pod_uid_from_cgroup_path(cgroupfs_cg) == "12345678-1234-5678-9abc-def012345678"
    assert extract_pod_uid_from_cgroup_path("/system.slice/containerd.service") is None
    assert parse_cgroup_v2_path_from_text("0::/kubepods.slice/foo.scope\n") == "/kubepods.slice/foo.scope"

    # 3) K8s pod policy: hostPID always blocked, kube-system/gke-system excluded, annotations respected.
    hostpid_pod = K8sPodInfo("u1", "default", "node-agent", host_pid=True, annotations={"gprofiler.io/offcpu": "true"})
    assert evaluate_k8s_pod_policy(
        hostpid_pod,
        include_namespaces=set(),
        exclude_namespaces=set(DEFAULT_EXCLUDED_K8S_NAMESPACES),
        go_io_namespaces=set(),
    ) == (False, False)

    gke_sys_pod = K8sPodInfo("u2", "gke-system", "gke-metrics", host_pid=False)
    assert evaluate_k8s_pod_policy(
        gke_sys_pod,
        include_namespaces=set(),
        exclude_namespaces=set(DEFAULT_EXCLUDED_K8S_NAMESPACES),
        go_io_namespaces=set(),
    ) == (False, False)

    user_pod = K8sPodInfo("u3", "payments", "checkout-api", host_pid=False)
    assert evaluate_k8s_pod_policy(
        user_pod,
        include_namespaces=set(),
        exclude_namespaces=set(DEFAULT_EXCLUDED_K8S_NAMESPACES),
        go_io_namespaces={"orders"},
    ) == (True, False)
    assert evaluate_k8s_pod_policy(
        user_pod, include_namespaces={"payments"}, exclude_namespaces=set(), go_io_namespaces={"payments"}
    ) == (True, True)

    opted_out_pod = K8sPodInfo(
        "u4", "payments", "noisy-job", host_pid=False, annotations={"gprofiler.io/offcpu": "false"}
    )
    assert evaluate_k8s_pod_policy(
        opted_out_pod, include_namespaces={"payments"}, exclude_namespaces=set(), go_io_namespaces=set()
    ) == (False, False)

    # 4) OffCpuProfiler defaults: go_io is opt-in (False), cgroup allowlist flags emitted when cgroup v2 active.
    state = _make_profiler_state(tmp_path)
    profiler = OffCpuProfiler(frequency=11, duration=10, profiler_state=state, offcpu_path="/usr/local/bin/offcpu")
    assert profiler._go_io is False
    profiler._last_discovery = CgroupDiscoveryResult(
        scope="k8s-workloads",
        filter_mode="allow",
        cgroup_ids={101, 202},
        go_io_cgroup_ids={101},
        allowed_pids={1001, 1002},
        go_io_pids={1001},
        k8s_api_used=True,
        cgroup_v2_available=True,
    )
    cmd = profiler._build_command()
    assert "--cgroup-filter-file" in cmd
    assert "--cgroup-filter-mode" in cmd and "allow" in cmd
    assert "--go-probes-file" not in cmd

    # 5) Synthetic cgroup v2 filesystem tree walk: excludes system.slice/containerd & gke-system, allows user app.
    from gprofiler.utils.cgroup_discovery import discover_offcpu_target_cgroups

    cg_root = tmp_path / "cgroup"
    cg_root.mkdir()
    (cg_root / "cgroup.controllers").write_text("cpu memory io\n", encoding="utf-8")
    ctd_dir = cg_root / "system.slice" / "containerd.service"
    ctd_dir.mkdir(parents=True)
    (ctd_dir / "cgroup.procs").write_text("500\n", encoding="utf-8")

    gke_pod_dir = (
        cg_root
        / "kubepods.slice"
        / "kubepods-burstable.slice"
        / "kubepods-burstable-pod11111111_1111_1111_1111_111111111111.slice"
        / "cri-containerd-gkesys.scope"
    )
    gke_pod_dir.mkdir(parents=True)
    (gke_pod_dir / "cgroup.procs").write_text("600\n", encoding="utf-8")

    app_pod_dir = (
        cg_root
        / "kubepods.slice"
        / "kubepods-burstable.slice"
        / "kubepods-burstable-pod22222222_2222_2222_2222_222222222222.slice"
        / "cri-containerd-myapp.scope"
    )
    app_pod_dir.mkdir(parents=True)
    (app_pod_dir / "cgroup.procs").write_text("700\n", encoding="utf-8")

    pods_map = {
        "11111111-1111-1111-1111-111111111111": K8sPodInfo(
            "11111111-1111-1111-1111-111111111111", "gke-system", "gke", False
        ),
        "22222222-2222-2222-2222-222222222222": K8sPodInfo(
            "22222222-2222-2222-2222-222222222222", "default", "api", False
        ),
    }
    res = discover_offcpu_target_cgroups(
        scope="k8s-workloads",
        cgroup_root=str(cg_root),
        k8s_pods_override=pods_map,
        enforce_container_pidns=False,
    )
    assert res.filter_mode == "allow"
    assert res.k8s_api_used is True
    assert app_pod_dir.stat().st_ino in res.cgroup_ids
    assert gke_pod_dir.stat().st_ino not in res.cgroup_ids
    assert ctd_dir.stat().st_ino not in res.cgroup_ids
    assert res.allowed_pids == {700}


def test_compact_kernel_symbolizer_streaming(tmp_path: Path) -> None:
    import array

    kallsyms = tmp_path / "kallsyms"
    kallsyms.write_text(
        "0000000000000000 T zero_sym\n"
        "ffffffff81002000 T schedule\n"
        "ffffffff81001000 t __switch_to\n"
        "ffffffff81003000 D data_sym\n"
        "ffffffff81004000 W tcp_recvmsg\n",
        encoding="utf-8",
    )
    ksym = KernelSymbolizer.from_proc(str(kallsyms))
    assert isinstance(ksym._addrs, array.array)
    assert isinstance(ksym._offsets, array.array)
    assert isinstance(ksym._names_blob, bytes)
    assert ksym.resolve(0xFFFFFFFF81001010) == "__switch_to_[k]"
    assert ksym.resolve(0xFFFFFFFF81002050) == "schedule_[k]"
    assert ksym.resolve(0xFFFFFFFF81004020) == "tcp_recvmsg_[k]"
    assert ksym.resolve(0xFFFFFFFF81000100) == "[unknown]_[k]"


def test_perf_process_no_buildid_and_memory_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import Event

    from gprofiler.utils.perf_process import PerfProcess

    monkeypatch.setattr("gprofiler.utils.perf_process.perf_path", lambda: "/usr/bin/perf")
    pp = PerfProcess(
        frequency=11,
        stop_event=Event(),
        output_path="/tmp/perf.fp",
        is_dwarf=False,
        inject_jit=False,
        extra_args=[],
        processes_to_profile=None,
        switch_timeout_s=180,
    )
    cmd = pp._get_perf_cmd()
    assert "-B" in cmd
    assert pp._memory_restart_threshold_bytes == 64 * 1024 * 1024
    assert pp._RESTART_AFTER_S == 300


def test_cri_k3s_socket_and_local_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from granulate_utils.containers import cri
    from granulate_utils.linux import ns

    from gprofiler.containers_client import _ensure_k3s_cri_support

    _ensure_k3s_cri_support()
    assert "/run/k3s/containerd/containerd.sock" in cri.RUNTIMES

    # When /proc/1/root does not exist, _get_client must fall back to the container-local path.
    local_sock = tmp_path / "containerd.sock"
    local_sock.write_text("", encoding="utf-8")
    tried_uris: list[str] = []

    def fake_try(uri: str, client_cls: object) -> Any:
        tried_uris.append(uri)
        return "fake-client" if client_cls is cri.V1Client else None

    monkeypatch.setattr(ns, "HOST_ROOT_PREFIX", str(tmp_path / "nonexistent_proc1_root"))
    monkeypatch.setattr(cri, "_try_cri_client", fake_try)
    result: Any = cri._get_client(str(local_sock))
    assert result == "fake-client"
    assert tried_uris == [f"unix://{local_sock}"]
