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
Parca/Pyroscope-style cgroup v2 & Kubernetes workload discovery for safe off-CPU profiling.

Prevents off-CPU BPF tracing, Go uprobes, and py-spy from ever touching `containerd`,
`containerd-shim`, `kubelet`, `dockerd`, `systemd`, or Kubernetes/GKE control-plane pods.

Walks `/proc/1/root/sys/fs/cgroup` directly so cgroup v2 inode discovery works accurately even
when gProfiler runs inside a private container cgroup namespace (Docker or GKE without cgroupns=host).
"""

import glob
import json
import os
import re
import socket
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from gprofiler.log import get_logger_adapter

logger = get_logger_adapter(__name__)

DEFAULT_CGROUP_ROOT = "/sys/fs/cgroup"
HOST_PROC1_CGROUP_ROOT = "/proc/1/root/sys/fs/cgroup"
_K8S_SA_TOKEN_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/token"
_K8S_SA_CA_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"

# Matches both systemd (`pod1234_5678_...`) and cgroupfs (`pod1234-5678-...`) pod UID segments.
_POD_UID_RE = re.compile(
    r"pod([0-9a-fA-F]{8}[_-][0-9a-fA-F]{4}[_-][0-9a-fA-F]{4}[_-][0-9a-fA-F]{4}[_-][0-9a-fA-F]{12})"
)

DEFAULT_EXCLUDED_K8S_NAMESPACES: FrozenSet[str] = frozenset(
    {
        "kube-system",
        "kube-public",
        "kube-node-lease",
        "gke-system",
        "gmp-system",
        "gmp-public",
        "gke-managed-system",
        "gke-managed-cim",
        "gke-managed-volumepopulator",
        "gke-managed-filestorecsi",
        "gke-mcs",
        "istio-system",
        "config-management-system",
        "config-management-monitoring",
    }
)

# Defense-in-depth denylist of critical node/container-runtime/OS daemons (15-char Linux comm truncated).
SYSTEM_DAEMON_COMMS: FrozenSet[str] = frozenset(
    {
        "containerd",
        "dockerd",
        "runc",
        "crun",
        "crio",
        "conmon",
        "podman",
        "kubelet",
        "kube-proxy",
        "k3s",
        "k3s-server",
        "k3s-agent",
        "etcd",
        "kube-apiserver",
        "kube-controller",
        "kube-scheduler",
        "systemd",
        "systemd-journal",
        "systemd-udevd",
        "systemd-logind",
        "systemd-resolve",
        "systemd-network",
        "dbus-daemon",
        "sshd",
        "cron",
        "gprofiler",
        "offcpu",
        "py-spy",
        "perf",
        "fluent-bit",
        "fluentbit",
        "node-problem-de",
        "gke-metadata-se",
        "konnectivity-ag",
        "calico-node",
        "cilium-agent",
        "cilium-operator",
        "netd",
        "ip-masq-agent",
        "metrics-agent",
        "pdcsi-node-driv",
        "csi-node-driver",
    }
)

SYSTEM_DAEMON_COMM_PREFIXES: Tuple[str, ...] = (
    "containerd-shim",
    "systemd-",
    "kworker/",
    "ksoftirqd/",
    "migration/",
    "rcu_",
)

_DENY_SYSTEM_CGROUP_RELPATHS: Tuple[str, ...] = (
    "init.scope",
    "system.slice/containerd.service",
    "system.slice/docker.service",
    "system.slice/kubelet.service",
    "system.slice/k3s.service",
    "system.slice/k3s-agent.service",
    "system.slice/crio.service",
)

_LOGGED_K8S_FALLBACK = False


@dataclass(frozen=True)
class K8sPodInfo:
    uid: str
    namespace: str
    name: str
    host_pid: bool
    annotations: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CgroupDiscoveryResult:
    scope: str
    filter_mode: str  # "allow" | "deny" | "none"
    cgroup_ids: Set[int]
    go_io_cgroup_ids: Set[int]
    allowed_pids: Set[int]
    go_io_pids: Set[int]
    k8s_api_used: bool
    cgroup_v2_available: bool


def is_system_daemon_comm(comm: str) -> bool:
    """Return True if `comm` belongs to a critical container-runtime, K8s node, or OS daemon."""
    if not comm:
        return False
    c = comm.strip()
    if c in SYSTEM_DAEMON_COMMS:
        return True
    return c.startswith(SYSTEM_DAEMON_COMM_PREFIXES)


def resolve_host_cgroup_root(cgroup_root: Optional[str] = None) -> str:
    """
    Resolve the host cgroup v2 mount root. Prefers `/proc/1/root/sys/fs/cgroup` so containers
    running inside a private cgroup namespace still see the full host cgroup hierarchy.
    """
    if cgroup_root is not None:
        return cgroup_root
    if os.path.exists(os.path.join(HOST_PROC1_CGROUP_ROOT, "cgroup.controllers")):
        return HOST_PROC1_CGROUP_ROOT
    return DEFAULT_CGROUP_ROOT


def is_cgroup_v2(cgroup_root: Optional[str] = None) -> bool:
    root = resolve_host_cgroup_root(cgroup_root)
    return os.path.exists(os.path.join(root, "cgroup.controllers"))


def parse_cgroup_v2_path_from_text(text: str) -> Optional[str]:
    """Parse the unified cgroup v2 relative path from `/proc/<pid>/cgroup` contents."""
    for line in text.splitlines():
        if line.startswith("0::"):
            return line[3:].strip() or "/"
    return None


def get_process_cgroup_v2_path(pid: int) -> Optional[str]:
    try:
        with open(f"/proc/{pid}/cgroup", "r", encoding="utf-8", errors="replace") as f:
            return parse_cgroup_v2_path_from_text(f.read())
    except OSError:
        return None


def get_cgroup_id(rel_path: str, cgroup_root: Optional[str] = None) -> Optional[int]:
    root = resolve_host_cgroup_root(cgroup_root)
    cleaned = rel_path.lstrip("/")
    full_path = os.path.join(root, cleaned) if cleaned else root
    try:
        return os.stat(full_path).st_ino
    except OSError:
        return None


def get_self_cgroup_id(cgroup_root: Optional[str] = None) -> Optional[int]:
    """
    Return the current gProfiler process's cgroup v2 inode ID, working in both host cgroupns
    and private container cgroupns (where `/proc/self/cgroup` is `0::/` and `/sys/fs/cgroup` is self).
    """
    self_rel = get_process_cgroup_v2_path(os.getpid())
    if self_rel == "/":
        try:
            return os.stat(DEFAULT_CGROUP_ROOT).st_ino
        except OSError:
            return None
    if self_rel:
        return get_cgroup_id(self_rel, cgroup_root=cgroup_root)
    return None


def get_host_pid_ns() -> Optional[str]:
    try:
        return os.readlink("/proc/1/ns/pid")
    except OSError:
        return None


def is_in_container_pidns(pid: int, host_pid_ns: Optional[str] = None) -> bool:
    """
    Return True only if `pid` runs in a child PID namespace distinct from host PID 1.
    Guarantees host daemons (`containerd`, `containerd-shim`, `kubelet`, `dockerd`, `hostPID: true` pods)
    are never mistaken for containerized user workloads.
    """
    ref = host_pid_ns if host_pid_ns is not None else get_host_pid_ns()
    if ref is None:
        return False
    try:
        return os.readlink(f"/proc/{pid}/ns/pid") != ref
    except OSError:
        return False


def extract_pod_uid_from_cgroup_path(rel_path: str) -> Optional[str]:
    """Extract normalized lowercase Kubernetes pod UID (`xxxxxxxx-xxxx-...`) from a cgroup path."""
    m = _POD_UID_RE.search(rel_path)
    if not m:
        return None
    return m.group(1).replace("_", "-").lower()


def is_k8s_environment() -> bool:
    return os.environ.get("GPROFILER_IN_K8S") == "1" or os.path.exists(_K8S_SA_TOKEN_PATH)


def is_container_host_environment(cgroup_root: Optional[str] = None) -> bool:
    if os.environ.get("GPROFILER_IN_CONTAINER") == "1":
        return True
    root = resolve_host_cgroup_root(cgroup_root)
    return os.path.exists("/var/run/docker.sock") or os.path.exists(os.path.join(root, "system.slice"))


def resolve_effective_scope(scope: str, cgroup_root: Optional[str] = None) -> str:
    norm = scope.strip().lower()
    if norm in ("k8s-workloads", "containers", "all"):
        return norm
    # "auto"
    if is_k8s_environment():
        return "k8s-workloads"
    if is_container_host_environment(cgroup_root=cgroup_root):
        return "containers"
    return "all"


def parse_csv_set(spec: Optional[str]) -> Set[str]:
    if not spec:
        return set()
    return {tok.strip() for tok in spec.split(",") if tok.strip()}


def fetch_local_k8s_pods(timeout_s: float = 3.0) -> Optional[Dict[str, K8sPodInfo]]:
    """
    Query the in-cluster Kubernetes API for pods scheduled on this node (`spec.nodeName`).
    Returns `{pod_uid_lower: K8sPodInfo}` or `None` if unavailable or RBAC forbids listing pods.
    """
    global _LOGGED_K8S_FALLBACK
    host = os.environ.get("KUBERNETES_SERVICE_HOST")
    port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
    if not host or not os.path.exists(_K8S_SA_TOKEN_PATH):
        return None

    node_name = (
        os.environ.get("NODE_NAME")
        or os.environ.get("KUBERNETES_NODE_NAME")
        or os.environ.get("MY_NODE_NAME")
        or socket.gethostname()
    )
    if not node_name:
        return None

    try:
        with open(_K8S_SA_TOKEN_PATH, "r", encoding="utf-8") as f:
            token = f.read().strip()
        if not token:
            return None

        query = urllib.parse.urlencode({"fieldSelector": f"spec.nodeName={node_name}"})
        host_fmt = f"[{host}]" if ":" in host else host
        url = f"https://{host_fmt}:{port}/api/v1/pods?{query}"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
        ctx = (
            ssl.create_default_context(cafile=_K8S_SA_CA_PATH)
            if os.path.exists(_K8S_SA_CA_PATH)
            else ssl._create_unverified_context()
        )
        with urllib.request.urlopen(req, timeout=timeout_s, context=ctx) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (OSError, urllib.error.URLError, ValueError) as e:
        if not _LOGGED_K8S_FALLBACK:
            logger.info(
                "Kubernetes pod API unavailable for off-CPU namespace filtering "
                f"({e}); using cgroup-v2 kubepods + container-pidns allowlist fallback "
                "(grant pods get/list RBAC and set NODE_NAME to enable namespace/annotation rules)"
            )
            _LOGGED_K8S_FALLBACK = True
        return None

    pods: Dict[str, K8sPodInfo] = {}
    for item in payload.get("items") or []:
        meta = item.get("metadata") or {}
        spec = item.get("spec") or {}
        uid = str(meta.get("uid") or "").lower()
        if not uid:
            continue
        raw_annotations = meta.get("annotations") or {}
        annotations = {str(k): str(v) for k, v in raw_annotations.items()}
        pods[uid] = K8sPodInfo(
            uid=uid,
            namespace=str(meta.get("namespace") or "default"),
            name=str(meta.get("name") or ""),
            host_pid=bool(spec.get("hostPID", False)),
            annotations=annotations,
        )
    return pods


def evaluate_k8s_pod_policy(
    pod: K8sPodInfo,
    *,
    include_namespaces: Set[str],
    exclude_namespaces: Set[str],
    go_io_namespaces: Set[str],
) -> Tuple[bool, bool]:
    """
    Evaluate `(allow_offcpu, allow_go_io)` for a Kubernetes pod.
    `hostPID: true` pods are always excluded for node safety.
    """
    if pod.host_pid:
        return (False, False)

    offcpu_ann = pod.annotations.get("gprofiler.io/offcpu", "").strip().lower()
    if offcpu_ann == "false":
        return (False, False)

    if offcpu_ann == "true":
        allowed = True
    elif include_namespaces:
        allowed = pod.namespace in include_namespaces
    else:
        allowed = pod.namespace not in exclude_namespaces

    if not allowed:
        return (False, False)

    go_ann = pod.annotations.get("gprofiler.io/offcpu-go-io", "").strip().lower()
    if go_ann == "false":
        allow_go = False
    elif go_ann == "true":
        allow_go = True
    elif go_io_namespaces:
        allow_go = pod.namespace in go_io_namespaces
    else:
        allow_go = True

    return (True, allow_go)


def _read_proc_comm(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/comm", "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return ""


def _read_cgroup_procs(cg_dir: str) -> List[int]:
    pids: List[int] = []
    try:
        with open(os.path.join(cg_dir, "cgroup.procs"), "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if s.isdigit():
                    pids.append(int(s))
    except OSError:
        pass
    return pids


def _collect_system_deny_cgroup_ids(
    self_cgroup_id: Optional[int],
    cgroup_root: str,
) -> Set[int]:
    deny_ids: Set[int] = set()
    if self_cgroup_id is not None:
        deny_ids.add(self_cgroup_id)
    for rel in _DENY_SYSTEM_CGROUP_RELPATHS:
        cg_id = get_cgroup_id(rel, cgroup_root=cgroup_root)
        if cg_id is not None:
            deny_ids.add(cg_id)
    return deny_ids


@dataclass(frozen=True)
class _WalkedContainerCgroup:
    cgroup_id: int
    rel_path: str
    pod_uid: Optional[str]
    pids: Tuple[int, ...]


def _walk_container_cgroups_from_cgroupfs(
    *,
    k8s_only: bool,
    cgroup_root: str,
) -> List[_WalkedContainerCgroup]:
    """
    Walk the host cgroup v2 filesystem directly to find all container cgroups (`kubepods*`,
    `system.slice/docker-*.scope`, `docker/*`, `machine.slice/libpod-*.scope`).
    Immune to private container cgroup namespaces.
    """
    roots_to_walk: List[str] = []
    for pattern in ("kubepods*",):
        roots_to_walk.extend(glob.glob(os.path.join(cgroup_root, pattern)))

    if not k8s_only:
        for pattern in (
            "system.slice/docker-*.scope",
            "docker",
            "machine.slice/libpod-*.scope",
            "lxc*",
        ):
            roots_to_walk.extend(glob.glob(os.path.join(cgroup_root, pattern)))

    results: List[_WalkedContainerCgroup] = []
    seen_inodes: Set[int] = set()

    for start_dir in roots_to_walk:
        if not os.path.isdir(start_dir):
            continue
        for dirpath, dirnames, filenames in os.walk(start_dir):
            if "cgroup.procs" not in filenames:
                continue
            rel_path = "/" + os.path.relpath(dirpath, cgroup_root).replace("\\", "/")
            pod_uid = extract_pod_uid_from_cgroup_path(rel_path)

            # Skip intermediate parent slices (e.g. `kubepods.slice`, `kubepods-burstable.slice`, `docker/`)
            # unless they are leaf container directories or contain processes directly.
            is_leaf = len(dirnames) == 0
            pids = _read_cgroup_procs(dirpath)
            if not is_leaf and not pids:
                continue
            if k8s_only and pod_uid is None:
                continue
            # For K8s, skip the pod-level slice itself if it has container sub-cgroups and no direct procs.
            if k8s_only and os.path.basename(dirpath).endswith(".slice") and not pids:
                continue

            try:
                cg_id = os.stat(dirpath).st_ino
            except OSError:
                continue
            if cg_id in seen_inodes:
                continue
            seen_inodes.add(cg_id)
            results.append(
                _WalkedContainerCgroup(
                    cgroup_id=cg_id,
                    rel_path=rel_path,
                    pod_uid=pod_uid,
                    pids=tuple(pids),
                )
            )

    return results


def discover_offcpu_target_cgroups(
    *,
    scope: str = "auto",
    include_namespaces: Optional[Sequence[str]] = None,
    exclude_namespaces: Optional[Sequence[str]] = None,
    go_io_namespaces: Optional[Sequence[str]] = None,
    cgroup_root: Optional[str] = None,
    k8s_pods_override: Optional[Dict[str, K8sPodInfo]] = None,
    enforce_container_pidns: bool = True,
) -> CgroupDiscoveryResult:
    """
    Discover cgroup v2 IDs to pass to `offcpu --cgroup-filter-file` for safe workload-scoped profiling.
    """
    root = resolve_host_cgroup_root(cgroup_root)
    eff_scope = resolve_effective_scope(scope, cgroup_root=root)
    if not is_cgroup_v2(cgroup_root=root):
        return CgroupDiscoveryResult(
            scope=eff_scope,
            filter_mode="none",
            cgroup_ids=set(),
            go_io_cgroup_ids=set(),
            allowed_pids=set(),
            go_io_pids=set(),
            k8s_api_used=False,
            cgroup_v2_available=False,
        )

    self_cgroup_id = get_self_cgroup_id(cgroup_root=root)
    host_pid_ns = get_host_pid_ns() if enforce_container_pidns else None

    if eff_scope == "all":
        deny_ids = _collect_system_deny_cgroup_ids(self_cgroup_id, cgroup_root=root)
        walked = _walk_container_cgroups_from_cgroupfs(k8s_only=False, cgroup_root=root)
        go_ids: Set[int] = set()
        go_pids: Set[int] = set()
        for cg in walked:
            if cg.cgroup_id == self_cgroup_id:
                continue
            valid_pids = [
                p
                for p in cg.pids
                if (not enforce_container_pidns or is_in_container_pidns(p, host_pid_ns=host_pid_ns))
                and not is_system_daemon_comm(_read_proc_comm(p))
            ]
            if valid_pids:
                go_ids.add(cg.cgroup_id)
                go_pids.update(valid_pids)
        return CgroupDiscoveryResult(
            scope=eff_scope,
            filter_mode="deny",
            cgroup_ids=deny_ids,
            go_io_cgroup_ids=go_ids,
            allowed_pids=set(),
            go_io_pids=go_pids,
            k8s_api_used=False,
            cgroup_v2_available=True,
        )

    k8s_only = eff_scope == "k8s-workloads"
    walked = _walk_container_cgroups_from_cgroupfs(k8s_only=k8s_only, cgroup_root=root)

    # Identify gProfiler's own pod UID from walked cgroups (works even inside a private cgroupns!).
    self_pod_uid: Optional[str] = None
    if self_cgroup_id is not None:
        for cg in walked:
            if cg.cgroup_id == self_cgroup_id and cg.pod_uid is not None:
                self_pod_uid = cg.pod_uid
                break

    inc_ns = set(include_namespaces or ())
    exc_ns = set(exclude_namespaces) if exclude_namespaces is not None else set(DEFAULT_EXCLUDED_K8S_NAMESPACES)
    go_ns = set(go_io_namespaces or ())

    k8s_pods: Optional[Dict[str, K8sPodInfo]] = None
    if k8s_only:
        k8s_pods = k8s_pods_override if k8s_pods_override is not None else fetch_local_k8s_pods()
    k8s_api_used = k8s_pods is not None

    allowed_ids: Set[int] = set()
    go_io_ids: Set[int] = set()
    allowed_pids: Set[int] = set()
    go_io_pids: Set[int] = set()

    for cg in walked:
        if cg.cgroup_id == self_cgroup_id:
            continue
        if self_pod_uid is not None and cg.pod_uid == self_pod_uid:
            continue

        # Check processes inside this cgroup: skip hostPID containers and system daemons.
        cg_valid_pids: List[int] = []
        has_hostpid_or_daemon = False
        for pid in cg.pids:
            if enforce_container_pidns and not is_in_container_pidns(pid, host_pid_ns=host_pid_ns):
                has_hostpid_or_daemon = True
                continue
            comm = _read_proc_comm(pid)
            if is_system_daemon_comm(comm):
                has_hostpid_or_daemon = True
                continue
            cg_valid_pids.append(pid)

        # If a cgroup has processes and ALL of them are hostPID or system daemons, never allow it.
        if cg.pids and not cg_valid_pids and has_hostpid_or_daemon:
            continue

        if k8s_only and k8s_pods is not None:
            if cg.pod_uid is None or cg.pod_uid not in k8s_pods:
                continue
            allow_offcpu, allow_go = evaluate_k8s_pod_policy(
                k8s_pods[cg.pod_uid],
                include_namespaces=inc_ns,
                exclude_namespaces=exc_ns,
                go_io_namespaces=go_ns,
            )
            if not allow_offcpu:
                continue
            allowed_ids.add(cg.cgroup_id)
            allowed_pids.update(cg_valid_pids)
            if allow_go:
                go_io_ids.add(cg.cgroup_id)
                go_io_pids.update(cg_valid_pids)
        else:
            allowed_ids.add(cg.cgroup_id)
            allowed_pids.update(cg_valid_pids)
            go_io_ids.add(cg.cgroup_id)
            go_io_pids.update(cg_valid_pids)

    return CgroupDiscoveryResult(
        scope=eff_scope,
        filter_mode="allow",
        cgroup_ids=allowed_ids,
        go_io_cgroup_ids=go_io_ids,
        allowed_pids=allowed_pids,
        go_io_pids=go_io_pids,
        k8s_api_used=k8s_api_used,
        cgroup_v2_available=True,
    )
