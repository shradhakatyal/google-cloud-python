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

The probe also reads the kernel byte counters of each connection with ``ss``,
where it is installed. A connection that only opened and one that carried the
workload look the same to ``psutil``; the byte counters tell them apart.
"""

from __future__ import annotations

import ipaddress
import os
import re
import subprocess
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

# A connection is "active" when it moved at least this many bytes and at least
# this share of the busiest connection in the same process. A TLS handshake
# alone stays under the byte floor.
ACTIVE_MIN_BYTES = 64 * 1024
ACTIVE_MIN_SHARE = 0.05

Connection = Tuple[int, str, int]  # (local port, remote ip, remote port)

_SS_COMMAND = ("ss", "-H", "-t", "-i", "-n", "state", "established", "dport", "=", ":443")
_SS_COUNTER = re.compile(r"\b(bytes_sent|bytes_acked|bytes_received):(\d+)")


def normalize_ip(ip: str) -> str:
    """Canonical text for an address, so psutil and ss values compare equal."""
    text = ip.strip("[]").split("%")[0]
    try:
        addr = ipaddress.ip_address(text)
    except ValueError:
        return text
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return str(addr)


def parse_ss(text: str) -> Dict[Tuple[int, str], int]:
    """Parse ``ss -H -t -i -n`` output.

    Returns ``{(local port, remote ip): bytes sent + bytes received}``. ``ss``
    prints one line per socket and the counters on the next, indented, line
    (or on the same line with ``-O``).
    """
    found: Dict[Tuple[int, str], int] = {}
    key: Optional[Tuple[int, str]] = None
    for line in text.splitlines():
        if not line.strip():
            continue
        if not line[0].isspace():
            key = None
            tokens = line.split()
            # Skip the State column when it is present, then Recv-Q and Send-Q.
            first = 0 if tokens[0].isdigit() else 1
            if len(tokens) < first + 4:
                continue
            local, peer = tokens[first + 2], tokens[first + 3]
            local_port = local.rsplit(":", 1)[-1]
            peer_ip = peer.rsplit(":", 1)[0]
            if not local_port.isdigit():
                continue
            key = (int(local_port), normalize_ip(peer_ip))
            found.setdefault(key, 0)
        if key is None:
            continue
        counters = {name: int(value) for name, value in _SS_COUNTER.findall(line)}
        if counters:
            sent = max(counters.get("bytes_sent", 0), counters.get("bytes_acked", 0))
            found[key] = max(found[key], sent + counters.get("bytes_received", 0))
    return found


def connection_bytes() -> Optional[Dict[Tuple[int, str], int]]:
    """Byte counters of every established connection to port 443, or None."""
    try:
        out = subprocess.run(
            _SS_COMMAND, capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return parse_ss(out.stdout)


def count_active(byte_counts: Iterable[int]) -> int:
    """Count the connections of one process that carried workload data."""
    counts = list(byte_counts)
    if not counts:
        return 0
    floor = max(ACTIVE_MIN_BYTES, ACTIVE_MIN_SHARE * max(counts))
    return sum(1 for count in counts if count >= floor)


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

    def __init__(self, pids: Iterable[int], interval_s: float = 0.25, bytes_interval_s: float = 2.0):
        self._pids = list(pids)
        self._interval_s = interval_s
        self._bytes_interval_s = bytes_interval_s
        self._bytes: Dict[Tuple[int, str], int] = {}
        self._bytes_samples = 0
        self._bytes_next = 0.0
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

    def sample_bytes(self) -> None:
        """Record the byte counters. Counters only grow, so keep the largest."""
        counts = connection_bytes()
        if counts is None:
            return
        for key, value in counts.items():
            if value > self._bytes.get(key, -1):
                self._bytes[key] = value
        self._bytes_samples += 1

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample()
            if time.monotonic() >= self._bytes_next:
                self.sample_bytes()
                self._bytes_next = time.monotonic() + self._bytes_interval_s
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="socket-probe", daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        """Take a final sample, stop the thread, and return the result."""
        # Sample first: the workers start their teardown right after the window.
        self.sample()
        self.sample_bytes()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        return self.result()

    def _active(self) -> Dict[str, Any]:
        """Connections that carried data, per process and in total."""
        if not self._bytes_samples:
            return {"byte_samples": 0, "active_total": None}
        per_pid: Dict[int, List[int]] = {pid: [] for pid in self._pids}
        for pid, conn in self._distinct:
            per_pid[pid].append(self._bytes.get((conn[0], normalize_ip(conn[1])), 0))
        active = [count_active(counts) for counts in per_pid.values()]
        moved = [sum(counts) for counts in per_pid.values()]
        return {
            "byte_samples": self._bytes_samples,
            "active_total": sum(active),
            "active_max_per_process": max(active, default=0),
            "active_min_per_process": min(active, default=0),
            "socket_bytes_total": sum(moved),
        }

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
            **self._active(),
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
