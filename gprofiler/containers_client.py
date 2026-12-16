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
import os
from typing import Any, Dict, List, Optional, Set

from granulate_utils.containers import cri as _granulate_cri
from granulate_utils.containers.client import ContainersClient
from granulate_utils.exceptions import NoContainerRuntimesError
from granulate_utils.linux import ns as _granulate_ns
from granulate_utils.linux.containers import get_process_container_id
from psutil import NoSuchProcess, Process

from gprofiler.log import get_logger_adapter
from gprofiler.utils.perf import valid_perf_pid

logger = get_logger_adapter(__name__)

_K3S_CONTAINERD_SOCK = "/run/k3s/containerd/containerd.sock"


def _ensure_k3s_cri_support() -> None:
    """Ensure k3s containerd socket and container-local fallback work even on unpatched granulate-utils."""
    if _K3S_CONTAINERD_SOCK not in _granulate_cri.RUNTIMES:
        _granulate_cri.RUNTIMES.insert(1, _K3S_CONTAINERD_SOCK)

    if getattr(_granulate_cri._get_client, "_gprofiler_fallback_wrapped", False):
        return

    def _get_client_with_fallback(path: str) -> Any:
        candidate_paths: List[str] = []
        if os.path.exists(_granulate_ns.HOST_ROOT_PREFIX):
            host_resolved = _granulate_ns.resolve_host_root_links(path)
            if os.path.exists(host_resolved):
                candidate_paths.append(host_resolved)
        if os.path.exists(path) and path not in candidate_paths:
            candidate_paths.append(path)

        for candidate in candidate_paths:
            uri = "unix://" + candidate
            client = _granulate_cri._try_cri_client(uri, _granulate_cri.V1Client) or _granulate_cri._try_cri_client(
                uri, _granulate_cri.V1Alpha2Client
            )
            if client is not None:
                return client
        return None

    _get_client_with_fallback._gprofiler_fallback_wrapped = True  # type: ignore[attr-defined]
    _granulate_cri._get_client = _get_client_with_fallback


class ContainerNamesClient:
    def __init__(self) -> None:
        _ensure_k3s_cri_support()
        try:
            self._containers_client: Optional[ContainersClient] = ContainersClient()
            logger.info(f"Discovered container runtimes: {self._containers_client.get_runtimes()}")
        except NoContainerRuntimesError:
            logger.warning(
                "Could not find a Docker daemon or CRI-compatible daemon, profiling data will not"
                " include the container names. If you do have a containers runtime and it's not supported,"
                " please open a new issue here:"
                " https://github.com/intel/gprofiler/issues/new"
            )
            self._containers_client = None

        self._pid_to_container_name_cache: Dict[int, str] = {}
        self._current_container_names: Set[str] = set()
        self._container_id_to_name_cache: Dict[str, Optional[str]] = {}

    def reset_cache(self) -> None:
        self._pid_to_container_name_cache.clear()
        self._current_container_names.clear()

    @property
    def container_names(self) -> List[str]:
        return list(self._current_container_names)

    def get_container_name(self, pid: int) -> str:
        if self._containers_client is None:
            return ""

        if not valid_perf_pid(pid):
            return ""

        if pid in self._pid_to_container_name_cache:
            return self._pid_to_container_name_cache[pid]

        container_name: Optional[str] = self._safely_get_process_container_name(pid)
        if container_name is None:
            self._pid_to_container_name_cache[pid] = ""
            return ""

        self._pid_to_container_name_cache[pid] = container_name
        return container_name

    def _safely_get_process_container_name(self, pid: int) -> Optional[str]:
        try:
            try:
                container_id = get_process_container_id(Process(pid))
                if container_id is None:
                    return None
            except NoSuchProcess:
                return None
            return self._get_container_name(container_id)
        except Exception:
            logger.warning(f"Could not get a container name for PID {pid}", exc_info=True)
            return None

    def _get_container_name(self, container_id: str) -> Optional[str]:
        if container_id in self._container_id_to_name_cache:
            container_name = self._container_id_to_name_cache[container_id]
            if container_name is not None:
                # Might happen a few times for the same container name, so we use a set to have unique values
                self._current_container_names.add(container_name)
            return container_name

        self._refresh_container_names_cache()
        if container_id not in self._container_id_to_name_cache:
            self._container_id_to_name_cache[container_id] = None
            return None
        container_name = self._container_id_to_name_cache[container_id]
        if container_name is not None:
            self._current_container_names.add(container_name)
        return container_name

    def _refresh_container_names_cache(self) -> None:
        # We re-fetch all of the currently running containers, so in order to keep the cache small we clear it
        self._container_id_to_name_cache.clear()
        for container in self._containers_client.list_containers() if self._containers_client is not None else []:
            self._container_id_to_name_cache[container.id] = container.name
