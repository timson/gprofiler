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
Generic eBPF Off-CPU profiler (`--mode offcpu`).

Measures thread off-CPU time (blocking on disk I/O, network/database sockets,
mutexes/futexes, locks, sleeps, and scheduler runqueue preemption) across all
processes and languages (Python, Go, Rust, C++, Java, Node, etc.), producing
collapsed latency stacks weighted in microseconds.
"""

import glob
import os
import resource
import signal
from pathlib import Path
from subprocess import Popen
from typing import Any, Dict, List, Optional, Set, Tuple

from gprofiler.consts import OFFCPU_PROFILING_MODE
from gprofiler.exceptions import CalledProcessError, StopEventSetException
from gprofiler.gprofiler_types import ProcessToProfileData, ProfileData, nonnegative_integer
from gprofiler.log import get_logger_adapter
from gprofiler.metadata import ProfileMetadata
from gprofiler.profiler_state import ProfilerState
from gprofiler.profilers.profiler_base import SystemProfilerBase
from gprofiler.profilers.registry import ProfilerArgument, register_profiler
from gprofiler.utils import (
    cleanup_process_reference,
    random_prefix,
    reap_process,
    remove_files_by_prefix,
    remove_path,
    resource_path,
    run_process,
    start_process,
    wait_event,
)
from gprofiler.utils.go_symbols import find_go_netpoll_file_offsets_cached
from gprofiler.utils.offcpu_symbolizer import KernelSymbolizer, OffCpuSymbolizer, parse_offcpu_dump

logger = get_logger_adapter(__name__)

DEFAULT_OFFCPU_MIN_BLOCK_US = 1000  # 1 ms
DEFAULT_OFFCPU_MAX_BLOCK_US = 0  # unlimited
DEFAULT_OFFCPU_STATE = "all"
DEFAULT_OFFCPU_FILTER = "all"


class OffCpuEbpfError(CalledProcessError):
    """Error raised when the off-CPU eBPF binary fails or times out."""


@register_profiler(
    "OffCpu",
    possible_modes=["enabled", "disabled"],
    default_mode="enabled",
    supported_archs=["x86_64", "aarch64"],
    profiler_mode_argument_help="Enable or disable generic eBPF off-CPU profiling (used with --mode offcpu).",
    disablement_help="Disable generic eBPF off-CPU profiling.",
    profiler_arguments=[
        ProfilerArgument(
            "--offcpu-min-block-us",
            dest="offcpu_min_block_us",
            type=nonnegative_integer,
            default=DEFAULT_OFFCPU_MIN_BLOCK_US,
            help="Minimum off-CPU block duration in microseconds to record. Filters short scheduling noise. "
            "Default: %(default)s (1ms).",
        ),
        ProfilerArgument(
            "--offcpu-max-block-us",
            dest="offcpu_max_block_us",
            type=nonnegative_integer,
            default=DEFAULT_OFFCPU_MAX_BLOCK_US,
            help="Maximum off-CPU block duration in microseconds to record (0 = unlimited). Set e.g. 5000000 (5s) "
            "to filter out long idle sleeps (epoll/worker wait loops). Default: %(default)s.",
        ),
        ProfilerArgument(
            "--offcpu-state",
            dest="offcpu_state",
            type=str,
            default=DEFAULT_OFFCPU_STATE,
            help="Comma-separated thread states to trace: all, uninterruptible (D-state: disk I/O, kernel locks), "
            "interruptible (S-state: sockets, DB waits, futex, sleep), running (CPU runqueue preemption). "
            "Default: %(default)s.",
        ),
        ProfilerArgument(
            "--no-offcpu-categorize",
            dest="offcpu_categorize",
            action="store_false",
            default=True,
            help="Disable inserting off-CPU reason category frames ([io:disk], [io:network], [io:go_net_read], "
            "[io:go_net_write], [wait:lock], [wait:epoll], [wait:sleep], etc.) under each process.",
        ),
        ProfilerArgument(
            "--offcpu-filter",
            dest="offcpu_filter",
            type=str,
            default=DEFAULT_OFFCPU_FILTER,
            help="Filter off-CPU stacks by category: all, no-idle (drops epoll/sleep), io (disk/network/vfs/pipe/"
            "go netpoll only), or comma-separated tokens (io,disk,network,go,vfs,pipe,lock,idle,preempt,other). "
            "Default: %(default)s.",
        ),
        ProfilerArgument(
            "--no-offcpu-go-io",
            dest="offcpu_go_io",
            action="store_false",
            default=True,
            help="Disable entry-only Go runtime netpoll eBPF uprobes (tracks Go goroutine network/socket I/O waits "
            "with full goroutine stacks on Go 1.18+ binaries).",
        ),
        ProfilerArgument(
            "--offcpu-path",
            dest="offcpu_path",
            type=str,
            default=None,
            help="Optional custom path to the offcpu eBPF executable. Defaults to the bundled binary.",
        ),
        ProfilerArgument(
            "--offcpu-verbose",
            dest="offcpu_verbose",
            action="store_true",
            default=False,
            help="Enable verbose libbpf logging from the offcpu binary.",
        ),
    ],
    supported_profiling_modes=[OFFCPU_PROFILING_MODE],
)
class OffCpuProfiler(SystemProfilerBase):
    OFFCPU_RESOURCE = "offcpu/offcpu"
    _DUMP_SIGNAL = signal.SIGUSR2
    _START_TIMEOUT_S = 10
    _DUMP_TIMEOUT_S = 5
    _MAX_GO_BINARIES = 64

    def __init__(
        self,
        frequency: int,
        duration: int,
        profiler_state: ProfilerState,
        offcpu_mode: str = "enabled",
        offcpu_min_block_us: int = DEFAULT_OFFCPU_MIN_BLOCK_US,
        offcpu_max_block_us: int = DEFAULT_OFFCPU_MAX_BLOCK_US,
        offcpu_state: str = DEFAULT_OFFCPU_STATE,
        offcpu_categorize: bool = True,
        offcpu_filter: str = DEFAULT_OFFCPU_FILTER,
        offcpu_go_io: bool = True,
        offcpu_path: Optional[str] = None,
        offcpu_verbose: bool = False,
        min_duration: int = 0,
    ):
        super().__init__(frequency, duration, profiler_state, min_duration)
        assert offcpu_mode == "enabled"
        self._min_block_us = offcpu_min_block_us
        self._max_block_us = offcpu_max_block_us
        self._state = offcpu_state
        self._categorize = offcpu_categorize
        self._filter = offcpu_filter
        self._go_io = offcpu_go_io
        self._offcpu_path = offcpu_path
        self._verbose = offcpu_verbose
        prefix = random_prefix()
        self._output_path = Path(self._profiler_state.storage_dir) / f"offcpu.{prefix}.raw"
        self._go_probes_path = Path(self._profiler_state.storage_dir) / f"offcpu.{prefix}.go_probes.tsv"
        self._process: Optional[Popen] = None
        self._kernel_symbolizer: Optional[KernelSymbolizer] = None

    def _binary_path(self) -> str:
        return self._offcpu_path if self._offcpu_path is not None else resource_path(self.OFFCPU_RESOURCE)

    def _build_command(self) -> List[str]:
        cmd = [
            self._binary_path(),
            "--output",
            str(self._output_path),
            "--min-block-us",
            str(self._min_block_us),
            "--max-block-us",
            str(self._max_block_us),
            "--state",
            self._state,
        ]
        if self._go_io:
            cmd.extend(["--go-probes-file", str(self._go_probes_path)])
        if self._profiler_state.processes_to_profile:
            pids = ",".join(str(p.pid) for p in self._profiler_state.processes_to_profile)
            cmd.extend(["--pid", pids])
        if self._verbose:
            cmd.append("--verbose")
        return cmd

    def _discover_go_netpoll_probes(self) -> List[str]:
        """Discover Go 1.18+ binaries among running processes and return TSV probe lines."""
        exe_paths: List[str] = []
        if self._profiler_state.processes_to_profile:
            exe_paths = [f"/proc/{p.pid}/exe" for p in self._profiler_state.processes_to_profile]
        else:
            exe_paths = glob.glob("/proc/[0-9]*/exe")

        seen_inodes: Set[Tuple[int, int]] = set()
        lines: List[str] = []
        for exe_path in exe_paths:
            if len(lines) >= self._MAX_GO_BINARIES:
                break
            try:
                st = os.stat(exe_path)
            except OSError:
                continue
            ino_key = (st.st_dev, st.st_ino)
            if ino_key in seen_inodes:
                continue
            seen_inodes.add(ino_key)

            offsets = find_go_netpoll_file_offsets_cached(st.st_dev, st.st_ino, st.st_mtime_ns, exe_path)
            if offsets is None:
                continue
            off_block, off_commit, off_ready, off_deadline, off_unblock = offsets
            lines.append(
                f"{exe_path}\t{off_block:x}\t{off_commit:x}\t{off_ready:x}\t{off_deadline:x}\t{off_unblock:x}\n"
            )
        return lines

    def _refresh_go_probes_file(self) -> int:
        if not self._go_io:
            return 0
        lines = self._discover_go_netpoll_probes()
        tmp_path = Path(f"{self._go_probes_path}.tmp")
        try:
            tmp_path.write_text("".join(lines), encoding="utf-8")
            os.replace(tmp_path, self._go_probes_path)
        except OSError:
            logger.debug("Failed to write Go netpoll probes file", exc_info=True)
            tmp_path.unlink(missing_ok=True)
            return 0
        return len(lines)

    @staticmethod
    def _prepare_ebpf_environment() -> None:
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
        if not os.path.ismount("/sys/kernel/debug"):
            os.makedirs("/sys/kernel/debug", exist_ok=True)
            run_process(["mount", "-t", "debugfs", "none", "/sys/kernel/debug"])

    def get_profile_metadata(self) -> Dict[str, Any]:
        return {
            "sampling_event": "off-cpu",
            "sampling_mode": "offcpu",
            "offcpu_unit": "microseconds",
            "offcpu_min_block_us": self._min_block_us,
            "offcpu_max_block_us": self._max_block_us,
            "offcpu_state": self._state,
            "offcpu_categorize": self._categorize,
            "offcpu_filter": self._filter,
            "offcpu_go_io": self._go_io,
        }

    def start(self) -> None:
        logger.info(
            "Starting generic eBPF off-CPU profiler",
            min_block_us=self._min_block_us,
            max_block_us=self._max_block_us,
            state=self._state,
            categorize=self._categorize,
            filter=self._filter,
            go_io=self._go_io,
        )
        self._prepare_ebpf_environment()
        self._kernel_symbolizer = KernelSymbolizer.from_proc()

        remove_path(str(self._output_path), missing_ok=True)
        for stale in glob.glob(f"{self._output_path}.*"):
            remove_path(stale, missing_ok=True)

        if self._go_io:
            go_count = self._refresh_go_probes_file()
            logger.info(f"Discovered {go_count} Go 1.18+ binaries for netpoll I/O uprobes")

        process = start_process(self._build_command())
        try:
            wait_event(
                self._START_TIMEOUT_S,
                self._profiler_state.stop_event,
                lambda: os.path.exists(self._output_path) or process.poll() is not None,
            )
            if not os.path.exists(self._output_path):
                exit_code, stdout, stderr = reap_process(process)
                cleanup_process_reference(process)
                raise OffCpuEbpfError(
                    exit_code,
                    self._build_command(),
                    stdout.decode(errors="replace") if isinstance(stdout, bytes) else stdout,
                    stderr.decode(errors="replace") if isinstance(stderr, bytes) else stderr,
                )
        except Exception:
            if process.poll() is None:
                process.kill()
                cleanup_process_reference(process)
            raise
        self._process = process
        logger.info("Started generic eBPF off-CPU profiler")

    def stop(self) -> None:
        if self._process is not None:
            self._process.terminate()
            exit_code, stdout, stderr = reap_process(self._process)
            cleanup_process_reference(self._process)
            self._process = None
            logger.info(
                "Stopped generic eBPF off-CPU profiler",
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
            )
        remove_path(str(self._output_path), missing_ok=True)
        remove_path(str(self._go_probes_path), missing_ok=True)
        remove_files_by_prefix(f"{self._output_path}.")

    def _is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def _get_metadata(self, pid: int) -> Optional[ProfileMetadata]:
        # Avoid expensive per-PID pyelftools/sha256 metadata scans on off-CPU snapshots.
        return None

    def _wait_for_dump_file(self) -> Path:
        prefix = f"{self._output_path}."
        found: List[Path] = []

        def _has_final_dump() -> bool:
            matches = [p for p in glob.glob(f"{prefix}*") if not p.endswith(".tmp")]
            if matches:
                found.append(Path(matches[0]))
                return True
            return False

        wait_event(self._DUMP_TIMEOUT_S, self._profiler_state.stop_event, _has_final_dump)
        assert found
        return found[0]

    def snapshot(self) -> ProcessToProfileData:
        if not self._is_running():
            logger.warning("Off-CPU eBPF profiler not running, restarting...")
            self.stop()
            self.start()

        if self._profiler_state.stop_event.wait(self._duration):
            raise StopEventSetException

        assert self._process is not None
        if self._go_io:
            self._refresh_go_probes_file()
        remove_files_by_prefix(f"{self._output_path}.")
        self._process.send_signal(self._DUMP_SIGNAL)

        dump_path = self._wait_for_dump_file()
        try:
            raw_text = dump_path.read_text(encoding="utf-8", errors="replace")
        finally:
            dump_path.unlink(missing_ok=True)

        symbolizer = OffCpuSymbolizer(kernel_symbolizer=self._kernel_symbolizer)
        pid_to_stacks = parse_offcpu_dump(
            raw_text,
            symbolizer=symbolizer,
            insert_dso_name=self._profiler_state.insert_dso_name,
            categorize=self._categorize,
            filter_spec=self._filter,
        )

        profiles: ProcessToProfileData = {}
        for pid, stacks in pid_to_stacks.items():
            profiles[pid] = ProfileData(
                stacks=stacks,
                appid=None,
                app_metadata=self._get_metadata(pid),
                container_name=self._profiler_state.get_container_name(pid),
            )
        return profiles
