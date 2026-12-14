# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Socket probe: count real TCP connections and check they are on Cloudpath.

The probe runs in the driver process, outside the measured workers, and reads
each worker's sockets through ``psutil``. It records the established TCP
connections to port 443 and the remote addresses, then classifies them.

A connection to a DirectPath address fails the run. The ranges below are the
ones Cloud Storage documents for direct connectivity egress rules.
"""

from __future__ import annotations

import ipaddress
import os
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import psutil

DIRECTPATH_NETWORKS = (
    ipaddress.ip_network("34.126.0.0/18"),
    ipaddress.ip_network("2001:4860:8040::/42"),
)

# Environment variables that can route gRPC to DirectPath or xDS. A worker
# refuses to start when any of them is set.
DIRECTPATH_ENV_VARS = (
    "GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS",
    "GRPC_EXPERIMENTAL_GOOGLE_C2P_RESOLVER",
    "GRPC_XDS_BOOTSTRAP",
    "GRPC_XDS_BOOTSTRAP_CONFIG",
)

HTTPS_PORT = 443

Connection = Tuple[int, str, int]  # (local port, remote ip, remote port)


def is_directpath(ip: str) -> bool:
    """Return True when ``ip`` is inside a DirectPath range."""
    try:
        addr = ipaddress.ip_address(ip.split("%")[0])
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return any(addr in net for net in DIRECTPATH_NETWORKS if net.version == addr.version)


def directpath_env(environ: Optional[Dict[str, str]] = None) -> List[str]:
    """Return the DirectPath or xDS variables that are set in ``environ``."""
    environ = os.environ if environ is None else environ
    return [name for name in DIRECTPATH_ENV_VARS if environ.get(name)]


def process_connections(pid: int) -> List[Connection]:
    """Return established TCP connections of ``pid`` to remote port 443."""
    try:
        proc = psutil.Process(pid)
        getter = getattr(proc, "net_connections", None) or proc.connections
        conns = getter(kind="tcp")
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return []
    found: List[Connection] = []
    for conn in conns:
        if conn.status != psutil.CONN_ESTABLISHED or not conn.raddr:
            continue
        if conn.raddr.port != HTTPS_PORT:
            continue
        found.append((conn.laddr.port, conn.raddr.ip, conn.raddr.port))
    return found


def classify(remote_ips: Iterable[str]) -> Dict[str, Any]:
    """Summarize remote addresses and decide the Cloudpath verdict."""
    ips = sorted(set(remote_ips))
    directpath = [ip for ip in ips if is_directpath(ip)]
    return {
        "remote_ips": ips,
        "directpath_ips": directpath,
        "cloudpath_only": not directpath,
    }


class SocketProbe:
    """Samples the sockets of a set of processes on a background thread."""

    def __init__(self, pids: Iterable[int], interval_s: float = 0.25):
        self._pids = list(pids)
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._max_per_pid: Dict[int, int] = {pid: 0 for pid in self._pids}
        self._max_total = 0
        self._distinct: Set[Tuple[int, Connection]] = set()
        self._max_threads: Dict[int, int] = {pid: 0 for pid in self._pids}
        self._by_ip_at_max: Dict[str, int] = {}
        self._samples = 0

    def sample(self) -> None:
        total = 0
        by_ip: Dict[str, int] = {}
        for pid in self._pids:
            conns = process_connections(pid)
            total += len(conns)
            for conn in conns:
                by_ip[conn[1]] = by_ip.get(conn[1], 0) + 1
            self._max_per_pid[pid] = max(self._max_per_pid[pid], len(conns))
            self._distinct.update((pid, conn) for conn in conns)
            try:
                threads = psutil.Process(pid).num_threads()
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                threads = 0
            self._max_threads[pid] = max(self._max_threads[pid], threads)
        if total > self._max_total:
            self._max_total = total
            # Breakdown at the busiest sample. It separates data connections
            # from others, such as an OAuth token endpoint.
            self._by_ip_at_max = dict(sorted(by_ip.items()))
        self._samples += 1

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="socket-probe", daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        """Take a final sample, stop the thread, and return the result."""
        self.sample()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        return self.result()

    def result(self) -> Dict[str, Any]:
        remote_ips = [conn[1] for _pid, conn in self._distinct]
        verdict = classify(remote_ips)
        per_pid = list(self._max_per_pid.values())
        return {
            "samples": self._samples,
            "observed_max_total": self._max_total,
            "observed_max_per_process": max(per_pid) if per_pid else 0,
            "observed_min_per_process": min(per_pid) if per_pid else 0,
            "distinct_connections_seen": len(self._distinct),
            "by_remote_ip_at_max": self._by_ip_at_max,
            "max_threads_per_process": max(self._max_threads.values(), default=0),
            **verdict,
        }


class HostSampler:
    """Samples whole-host CPU utilization and memory use once per interval.

    These are the same quantities as the Cloud Monitoring metrics
    ``compute.googleapis.com/instance/cpu/utilization`` and
    ``agent.googleapis.com/memory/percent_used``, measured on the VM itself.
    They resolve runs that are shorter than the one-minute Cloud Monitoring
    resolution, and they work where the Monitoring API is not available.
    """

    def __init__(self, interval_s: float = 1.0):
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # (wall time in ns, cpu percent since the previous sample, memory percent)
        self._samples: List[Tuple[int, float, float]] = []

    def _sample(self) -> None:
        self._samples.append(
            (time.time_ns(), psutil.cpu_percent(interval=None), psutil.virtual_memory().percent)
        )

    def _loop(self) -> None:
        while not self._stop.wait(self._interval_s):
            self._sample()

    def start(self) -> None:
        psutil.cpu_percent(interval=None)  # prime the counter at the start of the run
        self._thread = threading.Thread(target=self._loop, name="host-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            # A final sample, so a run shorter than one interval still has one.
            self._sample()

    def result(self, t_start_ns: Optional[int], t_end_ns: Optional[int]) -> Dict[str, Any]:
        """Summarize the samples inside the window; fall back to all samples."""
        inside = [
            sample
            for sample in self._samples
            if t_start_ns is not None
            and t_end_ns is not None
            and t_start_ns <= sample[0] <= t_end_ns + int(self._interval_s * 1e9)
        ]
        used = inside or self._samples
        if not used:
            return {"samples": 0, "cpu_utilization_pct": None, "cpu_utilization_pct_max": None,
                    "memory_used_pct_peak": None, "window_matched": False}
        cpu = [sample[1] for sample in used]
        return {
            "samples": len(used),
            "cpu_utilization_pct": sum(cpu) / len(cpu),
            "cpu_utilization_pct_max": max(cpu),
            "memory_used_pct_peak": max(sample[2] for sample in used),
            "window_matched": bool(inside),
        }
