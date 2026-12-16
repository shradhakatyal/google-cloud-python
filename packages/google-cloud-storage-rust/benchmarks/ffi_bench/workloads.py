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

"""Workload runners WL1 to WL7.

Each runner has three phases:

* ``setup``: untimed. Builds the client, warms the connection, opens readers.
* ``run``: timed. Every latency is measured at the Python boundary with
  ``time.perf_counter`` around one awaited SDK call (or one pass of calls).
* ``teardown``: untimed.

Runners never branch on the client. They only call the ``Backend`` interface.

Two timing modes exist:

* **count** (WL1 to WL4, WL7): a fixed number of operations in one process.
* **duration** (WL5, WL6): operations repeat until the window ends. Only
  operations that start after the warm-up and finish before the end count.

WL1, WL2, WL3 and WL7 switch to the duration mode when the driver sends them a
window (``short_duration_s`` is set). WL4 keeps its fixed read count and can
run unmeasured warm-up reads first.

A gRPC read workload opens one reader per connection (``grpc_connections``)
and uses the readers in turn, so every connection carries reads. A reader is a
long-lived stream, and a client may place a new stream on any of its
connections (the Rust SDK picks one at random). The setup therefore checks
which connection each new reader landed on and keeps exactly one reader per
connection.
"""

from __future__ import annotations

import os
import random
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from . import probe, stats
from .backends import Backend

Window = Optional[Tuple[float, float]]  # (warm-up end, end) on time.monotonic()

MAX_CONSECUTIVE_ERRORS = 10

# Setup read that warms a reader and shows which connection carries it.
PROBE_READ_BYTES = 256 * 1024
# Opens allowed per connection while looking for a reader on every connection.
MAX_OPENS_PER_CONNECTION = 16


def _own_connection_bytes() -> Dict[Tuple[int, str], int]:
    """Byte counters of this process's established connections to port 443."""
    counts = probe.connection_bytes()
    if not counts:
        return {}
    own = {
        (conn[0], probe.normalize_ip(conn[1])) for conn in probe.process_connections(os.getpid())
    }
    return {key: value for key, value in counts.items() if key in own}


def _busiest_connection(
    before: Dict[Tuple[int, str], int], after: Dict[Tuple[int, str], int], expected: int
) -> Optional[Tuple[int, str]]:
    """The one connection whose counters grew by about ``expected`` bytes."""
    floor = max(expected // 2, 1024)
    grown = [key for key, value in after.items() if value - before.get(key, 0) >= floor]
    return grown[0] if len(grown) == 1 else None


def _empty_result() -> Dict[str, Any]:
    return {
        "latencies_s": [],
        "bytes": 0,
        "ops": 0,
        "errors": 0,
        "error_samples": [],
        "unmeasured_ops": 0,
        "created": [],
    }


class Workload:
    """Base class. ``spec`` is the JSON document the driver sent to the worker."""

    def __init__(self, backend: Backend, spec: Dict[str, Any]):
        self.backend = backend
        self.spec = spec
        self.params: Dict[str, Any] = spec.get("params", {})
        self.api: str = spec.get("api", "grpc")
        self.bucket: str = spec.get("bucket", "")
        self.object_name: str = spec.get("object", "")
        self.connections: int = max(1, int(spec.get("grpc_connections", 1)))
        self._readers: List[Any] = []
        self._reader_turn = 0
        # How the readers were placed: opens used, and readers whose connection
        # was identified. Reported in the worker result.
        self.reader_spread: Dict[str, int] = {}

    async def setup(self) -> None:
        return None

    async def run(self, window: Window) -> Dict[str, Any]:
        raise NotImplementedError

    async def teardown(self) -> None:
        readers, self._readers = self._readers, []
        for reader in readers:
            await reader.close()

    # -- helpers -----------------------------------------------------------

    async def _open_reader(self) -> None:
        """Open one warm reader per connection. A reader is one BidiReadObject stream.

        Each new reader does one probe read. The socket byte counters then show
        which connection carried it. A reader that shares a connection with an
        earlier reader is closed, and the open is repeated, until every
        connection has one reader. Both clients run the same steps. When the
        counters are not available the readers are kept as they come.
        """
        wanted = self.connections
        probe_range = [(0, PROBE_READ_BYTES)]
        by_connection: Dict[Tuple[int, str], Any] = {}
        unplaced: List[Any] = []
        opens = 0
        can_identify = wanted > 1
        while len(by_connection) + len(unplaced) < wanted:
            if opens >= wanted * MAX_OPENS_PER_CONNECTION:
                can_identify = False
            before = _own_connection_bytes() if can_identify else {}
            reader = await self.backend.open_reader(self.bucket, self.object_name)
            opens += 1
            got = await reader.read(probe_range)
            key = None
            if can_identify:
                key = _busiest_connection(before, _own_connection_bytes(), got)
                if key is None:
                    can_identify = False
            if key is None:
                unplaced.append(reader)
            elif key in by_connection:
                await reader.close()
            else:
                by_connection[key] = reader
        self._readers = list(by_connection.values()) + unplaced
        self.reader_spread = {
            "readers": len(self._readers),
            "opens": opens,
            "placed_on_distinct_connections": len(by_connection),
        }

    async def _read(self, ranges) -> int:
        """Read ``ranges`` in one call over the configured API."""
        if self.api == "grpc":
            reader = self._readers[self._reader_turn % len(self._readers)]
            self._reader_turn += 1
            return await reader.read(ranges)
        return await self.backend.json_read(self.bucket, self.object_name, ranges)

    async def _warm_read(self, length: int) -> None:
        if self.api == "grpc":
            # Every reader is warmed by its probe read.
            await self._open_reader()
            return
        await self._read([(0, min(length, 64 * 1024))])

    async def _duration_loop(
        self, window: Window, op: Callable[[], Awaitable[Any]]
    ) -> Dict[str, Any]:
        """Repeat ``op`` until the window ends.

        ``op`` returns the bytes moved, or ``(bytes, seconds)`` when only part
        of the operation is the sample (WL1 times the open, not the close).
        """
        if window is None:
            raise ValueError("duration workloads need a time window")
        warm_end, end = window
        result = _empty_result()
        consecutive_errors = 0
        while True:
            t0 = time.monotonic()
            if t0 >= end:
                break
            if "cpu_start" not in result and t0 >= warm_end:
                result["cpu_start"] = time.process_time()
                result["t_start_ns"] = time.time_ns()
            try:
                outcome = await op()
            except Exception as exc:  # noqa: BLE001 - counted and reported
                result["errors"] += 1
                consecutive_errors += 1
                if len(result["error_samples"]) < 5:
                    result["error_samples"].append(repr(exc)[:300])
                if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    raise
                continue
            consecutive_errors = 0
            t1 = time.monotonic()
            if isinstance(outcome, tuple):
                nbytes, elapsed = outcome
            else:
                nbytes, elapsed = outcome, t1 - t0
            if t0 >= warm_end and t1 <= end:
                result["latencies_s"].append(elapsed)
                result["bytes"] += nbytes
                result["ops"] += 1
            else:
                result["unmeasured_ops"] += 1
        result["t_end_ns"] = time.time_ns()
        cpu_start = result.pop("cpu_start", None)
        if cpu_start is not None:
            result["cpu_s"] = time.process_time() - cpu_start
        return result


class OpenWorkload(Workload):
    """WL1: start a BidiReadObject stream and wait for the first response."""

    async def setup(self) -> None:
        # One untimed open per connection, so auth and every channel are warm
        # for both clients.
        for _ in range(self.connections):
            reader = await self.backend.open_reader(self.bucket, self.object_name)
            await reader.close()

    async def run(self, window: Window) -> Dict[str, Any]:
        if window is not None:

            async def op() -> Tuple[int, float]:
                t0 = time.perf_counter()
                reader = await self.backend.open_reader(self.bucket, self.object_name)
                elapsed = time.perf_counter() - t0
                await reader.close()
                return 0, elapsed

            return await self._duration_loop(window, op)
        result = _empty_result()
        for _ in range(int(self.params["open_count"])):
            t0 = time.perf_counter()
            reader = await self.backend.open_reader(self.bucket, self.object_name)
            result["latencies_s"].append(time.perf_counter() - t0)
            result["ops"] += 1
            await reader.close()
        return result


class SerialRangesWorkload(Workload):
    """WL2: read the stride ranges one after another. One sample per pass."""

    def _ranges(self) -> List[Tuple[int, int]]:
        return stats.stride_ranges(
            int(self.params["range_count"]),
            int(self.params["range_size"]),
            int(self.params["range_stride"]),
        )

    async def setup(self) -> None:
        await self._warm_read(int(self.params["range_size"]))

    async def _one_pass(self, ranges: List[Tuple[int, int]], expected: int) -> int:
        got = 0
        for spec in ranges:
            got += await self._read([spec])
        if got != expected:
            raise AssertionError(f"pass returned {got} bytes, expected {expected}")
        return got

    async def run(self, window: Window) -> Dict[str, Any]:
        ranges = self._ranges()
        expected = sum(length for _, length in ranges)
        if window is not None:
            return await self._duration_loop(window, lambda: self._one_pass(ranges, expected))
        result = _empty_result()
        for _ in range(int(self.params["passes"])):
            got = 0
            t0 = time.perf_counter()
            for spec in ranges:
                got += await self._read([spec])
            result["latencies_s"].append(time.perf_counter() - t0)
            if got != expected:
                raise AssertionError(f"pass returned {got} bytes, expected {expected}")
            result["bytes"] += got
            result["ops"] += 1
        return result


class ConcurrentRangesWorkload(SerialRangesWorkload):
    """WL3: read all stride ranges concurrently. One sample per pass."""

    async def _one_pass(self, ranges: List[Tuple[int, int]], expected: int) -> int:
        got = await self._read(ranges)
        if got != expected:
            raise AssertionError(f"pass returned {got} bytes, expected {expected}")
        return got

    async def run(self, window: Window) -> Dict[str, Any]:
        ranges = self._ranges()
        expected = sum(length for _, length in ranges)
        if window is not None:
            return await self._duration_loop(window, lambda: self._one_pass(ranges, expected))
        result = _empty_result()
        for _ in range(int(self.params["passes"])):
            t0 = time.perf_counter()
            got = await self._read(ranges)
            result["latencies_s"].append(time.perf_counter() - t0)
            if got != expected:
                raise AssertionError(f"pass returned {got} bytes, expected {expected}")
            result["bytes"] += got
            result["ops"] += 1
        return result


class RandomRangesWorkload(Workload):
    """WL4: read seeded random small ranges serially. One sample per range."""

    async def setup(self) -> None:
        await self._warm_read(int(self.params["random_size"]))

    async def run(self, window: Window) -> Dict[str, Any]:
        result = _empty_result()
        size = int(self.params["random_size"])
        object_size = int(self.params["object_size"])
        seed = int(self.params["seed"])
        warmup_s = float(self.params.get("warmup_s", 0.0))
        if warmup_s > 0:
            # Unmeasured reads at other seeded offsets, for the same time on
            # both clients. The measured reads below are unchanged.
            rng = random.Random(seed + 1)
            warm_end = time.monotonic() + warmup_s
            while time.monotonic() < warm_end:
                await self._read([(rng.randint(0, object_size - size), size)])
                result["unmeasured_ops"] += 1
        ranges = stats.random_ranges(int(self.params["random_count"]), size, object_size, seed)
        # The measured part starts here, after the warm-up.
        result["t_start_ns"] = time.time_ns()
        cpu_start = time.process_time()
        for spec in ranges:
            t0 = time.perf_counter()
            got = await self._read([spec])
            result["latencies_s"].append(time.perf_counter() - t0)
            if got != size:
                raise AssertionError(f"range returned {got} bytes, expected {size}")
            result["bytes"] += got
            result["ops"] += 1
        result["cpu_s"] = time.process_time() - cpu_start
        result["t_end_ns"] = time.time_ns()
        return result


class ScaleReadWorkload(Workload):
    """WL5: read one chunk at a random offset, repeatedly, for the whole window."""

    async def setup(self) -> None:
        await self._warm_read(int(self.params["scale_range_size"]))

    async def run(self, window: Window) -> Dict[str, Any]:
        size = int(self.params["scale_range_size"])
        max_offset = int(self.params["object_size"]) - size
        rng = random.Random(int(self.params["seed"]) + int(self.spec.get("worker_index", 0)))

        async def op() -> int:
            got = await self._read([(rng.randint(0, max_offset), size)])
            if got != size:
                raise AssertionError(f"read returned {got} bytes, expected {size}")
            return got

        return await self._duration_loop(window, op)


class ScaleWriteWorkload(Workload):
    """WL6: write whole objects, repeatedly, for the whole window."""

    async def setup(self) -> None:
        size = int(self.params["object_size"])
        chunk_size = min(int(self.params["append_size"]), size)
        self._chunk = os.urandom(chunk_size)
        self._size = size
        self._data: Optional[bytes] = None
        if self.api == "json":
            # The JSON upload takes the whole payload in one call.
            repeats, tail = divmod(size, chunk_size)
            self._data = self._chunk * repeats + self._chunk[:tail]
        self._created: List[str] = []
        self._seq = 0

    async def run(self, window: Window) -> Dict[str, Any]:
        prefix = self.spec["prefix"]
        index = int(self.spec.get("worker_index", 0))

        async def op() -> int:
            name = f"{prefix}w{index:03d}-{self._seq:06d}"
            self._seq += 1
            # Recorded before the write so cleanup also covers partial objects.
            self._created.append(name)
            if self.api == "grpc":
                return await self.backend.grpc_write(self.bucket, name, self._size, self._chunk)
            return await self.backend.json_write(self.bucket, name, self._data)

        result = await self._duration_loop(window, op)
        result["created"] = list(self._created)
        return result


class ListWorkload(Workload):
    """WL7: ListObjects or ListBuckets. One sample per call."""

    async def _call(self) -> int:
        limit = int(self.params["list_items"])
        if self.spec["op"] == "list_buckets":
            return await self.backend.list_buckets(self.spec["project"], limit)
        return await self.backend.list_objects(self.bucket, self.spec["prefix"], limit)

    async def setup(self) -> None:
        await self._call()

    async def run(self, window: Window) -> Dict[str, Any]:
        expected = int(self.params["list_items"])
        if window is not None:

            async def op() -> int:
                got = await self._call()
                if got != expected:
                    raise AssertionError(f"list returned {got} items, expected {expected}")
                return 0

            return await self._duration_loop(window, op)
        result = _empty_result()
        for _ in range(int(self.params["list_calls"])):
            t0 = time.perf_counter()
            got = await self._call()
            result["latencies_s"].append(time.perf_counter() - t0)
            if got != expected:
                raise AssertionError(f"list returned {got} items, expected {expected}")
            result["ops"] += 1
        return result


WORKLOAD_CLASSES = {
    "wl1": OpenWorkload,
    "wl2": SerialRangesWorkload,
    "wl3": ConcurrentRangesWorkload,
    "wl4": RandomRangesWorkload,
    "wl5": ScaleReadWorkload,
    "wl6": ScaleWriteWorkload,
    "wl7": ListWorkload,
}

DURATION_WORKLOADS = ("wl5", "wl6")
