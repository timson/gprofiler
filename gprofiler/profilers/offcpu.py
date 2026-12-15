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
from collections import Counter
from pathlib import Path
from subprocess import Popen
from typing import Any, Dict, List, Optional, Set, Tuple

from granulate_utils.linux.ns import get_process_nspid
from granulate_utils.linux.process import is_process_basename_matching
from granulate_utils.python import _BLACKLISTED_PYTHON_PROCS, DETECTED_PYTHON_PROCESSES_REGEX
from psutil import NoSuchProcess, Process

from gprofiler.consts import OFFCPU_PROFILING_MODE
from gprofiler.exceptions import CalledProcessError, StopEventSetException
from gprofiler.gprofiler_types import ProcessToProfileData, ProfileData, StackToSampleCount, nonnegative_integer
from gprofiler.log import get_logger_adapter
from gprofiler.metadata import ProfileMetadata
from gprofiler.profiler_state import ProfilerState
from gprofiler.profilers.profiler_base import SystemProfilerBase
from gprofiler.profilers.registry import ProfilerArgument, register_profiler
from gprofiler.utils import (
    cleanup_process_reference,
    pgrep_maps,
    random_prefix,
    reap_process,
    remove_files_by_prefix,
    remove_path,
    resource_path,
    run_process,
    start_process,
    wait_event,
)
from gprofiler.utils.cgroup_discovery import (
    DEFAULT_EXCLUDED_K8S_NAMESPACES,
    CgroupDiscoveryResult,
    discover_offcpu_target_cgroups,
    get_host_pid_ns,
    get_process_cgroup_id,
    is_in_container_pidns,
    is_system_daemon_comm,
    parse_csv_set,
)
from gprofiler.utils.go_symbols import find_go_netpoll_file_offsets_cached
from gprofiler.utils.offcpu_symbolizer import (
    KernelSymbolizer,
    OffCpuSymbolizer,
    parse_asyncio_offcpu_text,
    parse_offcpu_dump,
    parse_pyspy_offcpu_text,
)
from gprofiler.utils.process import process_comm, search_proc_maps

logger = get_logger_adapter(__name__)

DEFAULT_OFFCPU_MIN_BLOCK_US = 1000  # 1 ms
DEFAULT_OFFCPU_MAX_BLOCK_US = 0  # unlimited
DEFAULT_OFFCPU_STATE = "all"
DEFAULT_OFFCPU_FILTER = "all"
DEFAULT_OFFCPU_SCOPE = "auto"
DEFAULT_OFFCPU_EXCLUDE_NAMESPACES = ",".join(sorted(DEFAULT_EXCLUDED_K8S_NAMESPACES))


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
            "--offcpu-scope",
            dest="offcpu_scope",
            type=str,
            choices=["auto", "k8s-workloads", "containers", "all"],
            default=DEFAULT_OFFCPU_SCOPE,
            help="Cgroup v2 profiling scope (Parca/Pyroscope-style isolation). 'auto' uses 'k8s-workloads' on "
            "Kubernetes (allowlists only non-system kubepods, excluding containerd/kubelet/systemd/kube-system/"
            "gke-system) and 'containers' on Docker hosts. Default: %(default)s.",
        ),
        ProfilerArgument(
            "--offcpu-include-namespaces",
            dest="offcpu_include_namespaces",
            type=str,
            default=None,
            help="Comma-separated Kubernetes namespaces to allowlist for off-CPU profiling (strict opt-in mode; "
            "overrides --offcpu-exclude-namespaces when set). Requires pods get/list RBAC + NODE_NAME.",
        ),
        ProfilerArgument(
            "--offcpu-exclude-namespaces",
            dest="offcpu_exclude_namespaces",
            type=str,
            default=DEFAULT_OFFCPU_EXCLUDE_NAMESPACES,
            help="Comma-separated Kubernetes namespaces to exclude from off-CPU profiling when "
            "--offcpu-include-namespaces is not set. Default: %(default)s.",
        ),
        ProfilerArgument(
            "--offcpu-go-io",
            dest="offcpu_go_io",
            action="store_true",
            default=False,
            help="Enable opt-in entry-only Go runtime netpoll eBPF uprobes on containerized user workload Go 1.18+ "
            "binaries (never attaches to containerd, containerd-shim, kubelet, or host-PID-namespace binaries). "
            "Disabled by default for maximum node safety (especially on GKE).",
        ),
        ProfilerArgument(
            "--offcpu-go-io-namespaces",
            dest="offcpu_go_io_namespaces",
            type=str,
            default=None,
            help="Optional comma-separated Kubernetes namespaces allowed for --offcpu-go-io uprobes "
            "(pods can also opt in via annotation gprofiler.io/offcpu-go-io=true).",
        ),
        ProfilerArgument(
            "--no-offcpu-python",
            dest="offcpu_python",
            action="store_false",
            default=True,
            help="Disable Python off-CPU stack collection (py-spy --offcpu + asyncio coroutine off-CPU dump pickup).",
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
    PYSPY_RESOURCE = "python/py-spy"
    _DUMP_SIGNAL = signal.SIGUSR2
    _START_TIMEOUT_S = 10
    _DUMP_TIMEOUT_S = 5
    _PYSPY_COLLECT_TIMEOUT_S = 5
    _MAX_GO_BINARIES = 16
    _MAX_PYTHON_PROCESSES = 16
    _KERNEL_IO_CATEGORIES = ("[io:disk]", "[io:network]", "[io:pipe]", "[io:vfs]")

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
        offcpu_scope: str = DEFAULT_OFFCPU_SCOPE,
        offcpu_include_namespaces: Optional[str] = None,
        offcpu_exclude_namespaces: str = DEFAULT_OFFCPU_EXCLUDE_NAMESPACES,
        offcpu_go_io: bool = False,
        offcpu_go_io_namespaces: Optional[str] = None,
        offcpu_python: bool = True,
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
        self._scope = offcpu_scope
        self._include_namespaces = parse_csv_set(offcpu_include_namespaces)
        self._exclude_namespaces = parse_csv_set(offcpu_exclude_namespaces)
        self._go_io = offcpu_go_io
        self._go_io_namespaces = parse_csv_set(offcpu_go_io_namespaces)
        self._python_offcpu = offcpu_python
        self._offcpu_path = offcpu_path
        self._verbose = offcpu_verbose
        prefix = random_prefix()
        self._output_path = Path(self._profiler_state.storage_dir) / f"offcpu.{prefix}.raw"
        self._cgroup_filter_path = Path(self._profiler_state.storage_dir) / f"offcpu.{prefix}.cgroups.txt"
        self._go_probes_path = Path(self._profiler_state.storage_dir) / f"offcpu.{prefix}.go_probes.tsv"
        self._last_discovery: Optional[CgroupDiscoveryResult] = None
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
        if (
            self._last_discovery is not None
            and self._last_discovery.cgroup_v2_available
            and self._last_discovery.filter_mode in ("allow", "deny")
        ):
            cmd.extend(
                [
                    "--cgroup-filter-file",
                    str(self._cgroup_filter_path),
                    "--cgroup-filter-mode",
                    self._last_discovery.filter_mode,
                ]
            )
        if self._go_io:
            cmd.extend(["--go-probes-file", str(self._go_probes_path)])
        if self._profiler_state.processes_to_profile:
            pids = ",".join(str(p.pid) for p in self._profiler_state.processes_to_profile)
            cmd.extend(["--pid", pids])
        if self._verbose:
            cmd.append("--verbose")
        return cmd

    def _refresh_cgroup_filter_file(self) -> CgroupDiscoveryResult:
        discovery = discover_offcpu_target_cgroups(
            scope=self._scope,
            include_namespaces=sorted(self._include_namespaces),
            exclude_namespaces=sorted(self._exclude_namespaces),
            go_io_namespaces=sorted(self._go_io_namespaces),
        )
        self._last_discovery = discovery
        if discovery.cgroup_v2_available and discovery.filter_mode in ("allow", "deny"):
            tmp_path = Path(f"{self._cgroup_filter_path}.tmp")
            try:
                lines = [f"{cg_id}\n" for cg_id in sorted(discovery.cgroup_ids)]
                tmp_path.write_text("".join(lines), encoding="utf-8")
                os.replace(tmp_path, self._cgroup_filter_path)
            except OSError:
                logger.debug("Failed to write off-CPU cgroup filter file", exc_info=True)
                tmp_path.unlink(missing_ok=True)
        return discovery

    def _is_pid_in_allowed_scope(self, pid: int, comm: str) -> bool:
        if is_system_daemon_comm(comm):
            return False
        discovery = self._last_discovery
        if discovery is None or not discovery.cgroup_v2_available or discovery.filter_mode == "none":
            return True
        cg_id = get_process_cgroup_id(pid)
        if discovery.filter_mode == "allow":
            return cg_id is not None and cg_id in discovery.cgroup_ids
        if discovery.filter_mode == "deny":
            return cg_id is None or cg_id not in discovery.cgroup_ids
        return True

    def _discover_go_netpoll_probes(self) -> List[str]:
        """
        Discover Go 1.18+ binaries strictly inside allowed containerized user workloads.
        Never touches host-PID-namespace daemons (`containerd`, `containerd-shim`, `kubelet`, `dockerd`).
        """
        if not self._go_io:
            return []

        host_pid_ns = get_host_pid_ns()
        discovery = self._last_discovery

        pids: List[int] = []
        if self._profiler_state.processes_to_profile:
            pids = [p.pid for p in self._profiler_state.processes_to_profile]
        else:
            for p_dir in glob.glob("/proc/[0-9]*/exe"):
                try:
                    pids.append(int(p_dir.split("/")[2]))
                except (IndexError, ValueError):
                    continue

        seen_inodes: Set[Tuple[int, int]] = set()
        lines: List[str] = []
        for pid in pids:
            if len(lines) >= self._MAX_GO_BINARIES:
                break
            # Hard guardrail #1: NEVER attach uprobes to host PID namespace processes (containerd/kubelet/shims).
            if not is_in_container_pidns(pid, host_pid_ns=host_pid_ns):
                continue
            # Hard guardrail #2: NEVER attach uprobes to system daemon comms.
            try:
                comm = Path(f"/proc/{pid}/comm").read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if is_system_daemon_comm(comm):
                continue
            # Hard guardrail #3: Require membership in discovered Go-eligible workload cgroups when cgroup v2 is active.
            if discovery is not None and discovery.cgroup_v2_available:
                cg_id = get_process_cgroup_id(pid)
                if cg_id is None or cg_id not in discovery.go_io_cgroup_ids:
                    continue

            exe_path = f"/proc/{pid}/exe"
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
            "offcpu_scope": self._last_discovery.scope if self._last_discovery is not None else self._scope,
            "offcpu_go_io": self._go_io,
            "offcpu_python": self._python_offcpu,
        }

    def start(self) -> None:
        logger.info(
            "Starting generic eBPF off-CPU profiler",
            min_block_us=self._min_block_us,
            max_block_us=self._max_block_us,
            state=self._state,
            categorize=self._categorize,
            filter=self._filter,
            scope=self._scope,
            go_io=self._go_io,
        )
        self._prepare_ebpf_environment()
        self._kernel_symbolizer = KernelSymbolizer.from_proc()

        remove_path(str(self._output_path), missing_ok=True)
        for stale in glob.glob(f"{self._output_path}.*"):
            remove_path(stale, missing_ok=True)

        discovery = self._refresh_cgroup_filter_file()
        logger.info(
            f"Off-CPU cgroup filter initialized: scope={discovery.scope}, mode={discovery.filter_mode}, "
            f"cgroups={len(discovery.cgroup_ids)}, k8s_api={discovery.k8s_api_used}"
        )

        if self._go_io:
            go_count = self._refresh_go_probes_file()
            logger.info(f"Discovered {go_count} containerized Go 1.18+ workload binaries for netpoll I/O uprobes")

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
        remove_path(str(self._cgroup_filter_path), missing_ok=True)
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

    def _discover_python_processes(self) -> List[Process]:
        """Discover CPython processes eligible for off-CPU py-spy / asyncio stack collection."""
        if not self._python_offcpu:
            return []
        try:
            if self._profiler_state.processes_to_profile:
                candidates = [
                    p
                    for p in self._profiler_state.processes_to_profile
                    if search_proc_maps(p, DETECTED_PYTHON_PROCESSES_REGEX) is not None
                ]
            else:
                candidates = list(pgrep_maps(DETECTED_PYTHON_PROCESSES_REGEX))
        except Exception:
            logger.debug("Failed to discover Python processes for off-CPU profiling", exc_info=True)
            return []

        max_procs = (
            self._profiler_state.max_processes_per_profiler
            if self._profiler_state.max_processes_per_profiler > 0
            else self._MAX_PYTHON_PROCESSES
        )
        selected: List[Process] = []
        my_pid = os.getpid()
        for proc in candidates:
            if len(selected) >= max_procs:
                break
            try:
                if proc.pid == my_pid:
                    continue
                comm = process_comm(proc) or ""
                if not self._is_pid_in_allowed_scope(proc.pid, comm):
                    continue
                cmdline = " ".join(proc.cmdline())
                if any(item in cmdline for item in _BLACKLISTED_PYTHON_PROCS):
                    continue
                if is_process_basename_matching(proc, r"^pypy"):
                    continue
                selected.append(proc)
            except (NoSuchProcess, OSError):
                continue
        return selected

    def _start_pyspy_offcpu_workers(self, procs: List[Process]) -> List[Tuple[int, str, Popen, Path]]:
        if not procs:
            return []
        try:
            pyspy_bin = resource_path(self.PYSPY_RESOURCE)
        except Exception:
            return []
        if not os.path.exists(pyspy_bin):
            return []

        workers: List[Tuple[int, str, Popen, Path]] = []
        for proc in procs:
            try:
                comm = process_comm(proc) or "python"
                out_path = Path(self._profiler_state.storage_dir) / f"offcpu_pyspy.{random_prefix()}.{proc.pid}.raw"
                cmd = [
                    pyspy_bin,
                    "record",
                    "--offcpu",
                    "--nonblocking",
                    "-r",
                    str(self._frequency),
                    "-d",
                    str(self._duration),
                    "--format",
                    "raw",
                    "-F",
                    "-p",
                    str(proc.pid),
                    "-o",
                    str(out_path),
                ]
                subproc = start_process(cmd)
                workers.append((proc.pid, comm, subproc, out_path))
            except Exception:
                logger.debug(f"Failed to start py-spy --offcpu for pid {proc.pid}", exc_info=True)
        return workers

    def _collect_pyspy_offcpu_workers(
        self,
        workers: List[Tuple[int, str, Popen, Path]],
        *,
        abort: bool = False,
    ) -> Dict[int, StackToSampleCount]:
        results: Dict[int, StackToSampleCount] = {}
        for pid, comm, subproc, out_path in workers:
            try:
                if abort:
                    if subproc.poll() is None:
                        subproc.terminate()
                    reap_process(subproc)
                else:
                    if subproc.poll() is None:
                        try:
                            subproc.wait(timeout=self._PYSPY_COLLECT_TIMEOUT_S)
                        except Exception:
                            subproc.terminate()
                    exit_code, _stdout, stderr = reap_process(subproc)
                    if exit_code == 0 and out_path.exists():
                        raw_text = out_path.read_text(encoding="utf-8", errors="replace")
                        stacks = parse_pyspy_offcpu_text(
                            raw_text,
                            comm=comm,
                            sample_rate_hz=self._frequency,
                            categorize=self._categorize,
                            filter_spec=self._filter,
                        )
                        if stacks:
                            results[pid] = stacks
                    elif exit_code != 0:
                        logger.debug(f"py-spy --offcpu exited with {exit_code} for pid {pid}: {stderr!r}")
            except Exception:
                logger.debug(f"Failed to collect py-spy --offcpu output for pid {pid}", exc_info=True)
            finally:
                cleanup_process_reference(subproc)
                out_path.unlink(missing_ok=True)
        return results

    def _collect_asyncio_offcpu_dumps(self, procs: List[Process]) -> Dict[int, StackToSampleCount]:
        """Pick up and consume `/tmp/gprofiler-asyncio-offcpu-<nspid>.*.col` dumps from Python containers."""
        results: Dict[int, StackToSampleCount] = {}
        for proc in procs:
            pid = proc.pid
            try:
                comm = process_comm(proc) or "python"
            except Exception:
                comm = "python"

            patterns: List[str] = []
            try:
                nspid = get_process_nspid(pid)
                patterns.append(f"/proc/{pid}/root/tmp/gprofiler-asyncio-offcpu-{nspid}.*.col")
            except Exception:
                pass
            for fallback in (
                f"/proc/{pid}/root/tmp/gprofiler-asyncio-offcpu-{pid}.*.col",
                f"/tmp/gprofiler-asyncio-offcpu-{pid}.*.col",
            ):
                if fallback not in patterns:
                    patterns.append(fallback)

            seen_files: Set[str] = set()
            merged: StackToSampleCount = Counter()
            for pattern in patterns:
                for path_str in sorted(glob.glob(pattern)):
                    if path_str.endswith(".tmp") or path_str in seen_files:
                        continue
                    seen_files.add(path_str)
                    try:
                        text = Path(path_str).read_text(encoding="utf-8", errors="replace")
                        Path(path_str).unlink(missing_ok=True)
                        parsed = parse_asyncio_offcpu_text(
                            text,
                            comm=comm,
                            categorize=self._categorize,
                            filter_spec=self._filter,
                        )
                        merged.update(parsed)
                    except OSError:
                        continue
            if merged:
                results[pid] = merged
        return results

    def snapshot(self) -> ProcessToProfileData:
        if not self._is_running():
            logger.warning("Off-CPU eBPF profiler not running, restarting...")
            self.stop()
            self.start()

        python_procs = self._discover_python_processes() if self._python_offcpu else []
        pyspy_workers = self._start_pyspy_offcpu_workers(python_procs)

        try:
            if self._profiler_state.stop_event.wait(self._duration):
                self._collect_pyspy_offcpu_workers(pyspy_workers, abort=True)
                raise StopEventSetException
        except StopEventSetException:
            raise
        except Exception:
            self._collect_pyspy_offcpu_workers(pyspy_workers, abort=True)
            raise

        assert self._process is not None
        self._refresh_cgroup_filter_file()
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

        # Merge py-spy --offcpu Python stacks (Python 3.6–3.14, zero app config).
        pyspy_results = self._collect_pyspy_offcpu_workers(pyspy_workers)
        for pid, py_stacks in pyspy_results.items():
            existing = pid_to_stacks.get(pid)
            if existing:
                has_perf_py = any("py::" in s for s in existing)
                if not has_perf_py:
                    # Keep kernel disk/network/pipe/vfs I/O stacks; replace symbolless C wait stacks with Python stacks.
                    kept: StackToSampleCount = Counter(
                        {s: v for s, v in existing.items() if any(cat in s for cat in self._KERNEL_IO_CATEGORIES)}
                    )
                    kept.update(py_stacks)
                    pid_to_stacks[pid] = kept
                else:
                    existing.update(py_stacks)
            else:
                pid_to_stacks[pid] = py_stacks

        # Merge asyncio coroutine off-CPU stacks if any Python process enabled the asyncio sampler hook.
        if python_procs:
            asyncio_results = self._collect_asyncio_offcpu_dumps(python_procs)
            for pid, async_stacks in asyncio_results.items():
                if pid in pid_to_stacks:
                    pid_to_stacks[pid].update(async_stacks)
                else:
                    pid_to_stacks[pid] = async_stacks

        profiles: ProcessToProfileData = {}
        for pid, stacks in pid_to_stacks.items():
            # Defense-in-depth: never emit system daemon stacks even on legacy cgroup v1 nodes.
            filtered_stacks: StackToSampleCount = Counter(
                {s: v for s, v in stacks.items() if not is_system_daemon_comm(s.split(";", 1)[0])}
            )
            if not filtered_stacks:
                continue
            profiles[pid] = ProfileData(
                stacks=filtered_stacks,
                appid=None,
                app_metadata=self._get_metadata(pid),
                container_name=self._profiler_state.get_container_name(pid),
            )
        return profiles
