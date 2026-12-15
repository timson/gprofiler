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
Lightweight, stdlib-only `asyncio` coroutine off-CPU / I/O wait sampler for gProfiler.

Because `asyncio` multiplexes many coroutines onto a single OS thread sitting in `epoll_wait`,
kernel-level off-CPU profilers cannot see which suspended coroutines are awaiting network/DB/disk I/O.

Usage (zero application code changes):
    Mount or copy this file as `sitecustomize.py` in a directory on `PYTHONPATH` and set:
        GPROFILER_ASYNCIO_OFFCPU=1

Optional environment variables:
    GPROFILER_ASYNCIO_OFFCPU_INTERVAL=0.1    # Sampling interval in seconds (default: 0.1s = 10 Hz)
    GPROFILER_ASYNCIO_OFFCPU_DUMP_SEC=15     # Atomic dump interval in seconds (default: 15s)
    GPROFILER_ASYNCIO_OFFCPU_DIR=/tmp        # Output directory (default: /tmp)

Or invoke programmatically:
    import gprofiler.python_asyncio_offcpu as asyncio_offcpu
    asyncio_offcpu.start()

gProfiler (`--mode offcpu`) automatically discovers and consumes
`/proc/<pid>/root/tmp/gprofiler-asyncio-offcpu-<nspid>.*.col` dumps and merges the
coroutine wait stacks (`[io:py_async_network]`, `[io:py_async_disk]`, `[wait:py_async_lock]`)
into the off-CPU flamegraph.
"""

import asyncio
import atexit
import glob
import os
import threading
import time
import weakref
from collections import Counter
from typing import Any, Callable, List, Optional, Tuple

_MAX_STALE_DUMP_FILES = 4
_LOCK = threading.Lock()
_COUNTS: "Counter[str]" = Counter()
_LOOPS: "weakref.WeakSet[asyncio.AbstractEventLoop]" = weakref.WeakSet()
_STOP_EVENT: Optional[threading.Event] = None
_SAMPLER_THREAD: Optional[threading.Thread] = None
_HOOK_INSTALLED = False
_ORIG_RUN_FOREVER: Optional[Callable[..., Any]] = None


def _short_filename(filename: str) -> str:
    """Shorten full paths like `/opt/venv/lib/python3.12/site-packages/httpx/_client.py` -> `httpx/_client.py`."""
    norm = filename.replace("\\", "/")
    for marker in ("/site-packages/", "/dist-packages/"):
        idx = norm.rfind(marker)
        if idx != -1:
            return norm[idx + len(marker) :]
    parts = [p for p in norm.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[-2]}/{parts[-1]}"
    return parts[-1] if parts else filename


def _format_task_stack(task: "asyncio.Task[Any]") -> Optional[str]:
    """
    Walk the full suspended coroutine `await` chain (`cr_await` / `gi_yieldfrom` / `ag_await`),
    since stdlib `task.get_stack()` only inspects the outermost coroutine frame and misses nested awaits.
    """
    try:
        coro: Any = task.get_coro()
    except Exception:
        return None

    formatted: List[str] = []
    depth = 0
    while coro is not None and depth < 128:
        depth += 1
        frame = getattr(coro, "cr_frame", None)
        if frame is None:
            frame = getattr(coro, "gi_frame", None)
        if frame is None:
            frame = getattr(coro, "ag_frame", None)

        if frame is not None:
            code = frame.f_code
            short_file = _short_filename(code.co_filename)
            formatted.append(f"{code.co_name} ({short_file}:{frame.f_lineno})")

        nxt = getattr(coro, "cr_await", None)
        if nxt is None:
            nxt = getattr(coro, "gi_yieldfrom", None)
        if nxt is None:
            nxt = getattr(coro, "ag_await", None)
        if nxt is coro:
            break
        coro = nxt

    return ";".join(formatted) if formatted else None


def _sample_loop(loop: asyncio.AbstractEventLoop, interval_us: int) -> None:
    """Executed on the event loop thread via `call_soon_threadsafe` for thread-safe task inspection."""
    try:
        tasks = asyncio.all_tasks(loop)
    except Exception:
        return

    local_counts: List[str] = []
    for task in tasks:
        try:
            if task.done():
                continue
            stack = _format_task_stack(task)
            if stack:
                local_counts.append(stack)
        except Exception:
            continue

    if local_counts:
        with _LOCK:
            for stack in local_counts:
                _COUNTS[stack] += interval_us


def _flush_counts(output_dir: str) -> Optional[str]:
    with _LOCK:
        if not _COUNTS:
            return None
        snapshot = dict(_COUNTS)
        _COUNTS.clear()

    pid = os.getpid()
    ts_ms = int(time.time() * 1000)
    prefix = os.path.join(output_dir, f"gprofiler-asyncio-offcpu-{pid}.")
    final_path = f"{prefix}{ts_ms}.col"
    tmp_path = f"{final_path}.tmp"

    try:
        lines = [f"{stack} {us}\n" for stack, us in snapshot.items() if us > 0]
        if not lines:
            return None
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.writelines(lines)
        os.replace(tmp_path, final_path)
    except OSError:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return None

    # Bound stale files if gProfiler is not currently running to consume them.
    try:
        existing = sorted(p for p in glob.glob(f"{prefix}*.col") if not p.endswith(".tmp"))
        while len(existing) > _MAX_STALE_DUMP_FILES:
            stale = existing.pop(0)
            try:
                os.unlink(stale)
            except OSError:
                pass
    except OSError:
        pass

    return final_path


def _install_loop_hook() -> None:
    global _HOOK_INSTALLED, _ORIG_RUN_FOREVER
    if _HOOK_INSTALLED:
        return
    orig = asyncio.BaseEventLoop.run_forever
    _ORIG_RUN_FOREVER = orig

    def _wrapped_run_forever(self: asyncio.BaseEventLoop, *args: Any, **kwargs: Any) -> Any:
        try:
            _LOOPS.add(self)
        except Exception:
            pass
        return orig(self, *args, **kwargs)

    asyncio.BaseEventLoop.run_forever = _wrapped_run_forever  # type: ignore[method-assign]
    _HOOK_INSTALLED = True


def _sampler_worker(stop_event: threading.Event, interval_s: float, dump_sec: float, output_dir: str) -> None:
    interval_us = max(1, int(interval_s * 1_000_000))
    last_dump = time.monotonic()

    while not stop_event.wait(interval_s):
        try:
            loops: Tuple[asyncio.AbstractEventLoop, ...] = tuple(_LOOPS)
        except Exception:
            loops = ()

        for loop in loops:
            try:
                if loop.is_running() and not loop.is_closed():
                    loop.call_soon_threadsafe(_sample_loop, loop, interval_us)
            except RuntimeError:
                continue

        now = time.monotonic()
        if now - last_dump >= dump_sec:
            _flush_counts(output_dir)
            last_dump = now

    _flush_counts(output_dir)


def start(
    *,
    interval_s: Optional[float] = None,
    dump_sec: Optional[float] = None,
    output_dir: Optional[str] = None,
) -> None:
    """Start the background `asyncio` coroutine off-CPU sampler (idempotent)."""
    global _STOP_EVENT, _SAMPLER_THREAD
    with _LOCK:
        if _SAMPLER_THREAD is not None and _SAMPLER_THREAD.is_alive():
            return

        _install_loop_hook()
        try:
            running_loop = asyncio.get_running_loop()
            _LOOPS.add(running_loop)
        except RuntimeError:
            pass

        eff_interval = (
            interval_s
            if interval_s is not None
            else max(0.01, float(os.environ.get("GPROFILER_ASYNCIO_OFFCPU_INTERVAL", "0.1")))
        )
        eff_dump = (
            dump_sec
            if dump_sec is not None
            else max(1.0, float(os.environ.get("GPROFILER_ASYNCIO_OFFCPU_DUMP_SEC", "15")))
        )
        eff_dir = output_dir if output_dir is not None else os.environ.get("GPROFILER_ASYNCIO_OFFCPU_DIR", "/tmp")

        stop_event = threading.Event()
        _STOP_EVENT = stop_event
        thread = threading.Thread(
            target=_sampler_worker,
            args=(stop_event, eff_interval, eff_dump, eff_dir),
            name="gprofiler-asyncio-offcpu",
            daemon=True,
        )
        _SAMPLER_THREAD = thread
        thread.start()
        atexit.register(stop)


def stop() -> None:
    """Stop the background sampler thread and flush any remaining samples."""
    global _STOP_EVENT, _SAMPLER_THREAD
    stop_event = _STOP_EVENT
    thread = _SAMPLER_THREAD
    if stop_event is not None:
        stop_event.set()
    if thread is not None and thread.is_alive() and thread is not threading.current_thread():
        thread.join(timeout=2.0)
    _STOP_EVENT = None
    _SAMPLER_THREAD = None


if os.environ.get("GPROFILER_ASYNCIO_OFFCPU", "").strip().lower() in ("1", "true", "yes"):
    start()
