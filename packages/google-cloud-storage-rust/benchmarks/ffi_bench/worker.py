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

"""Worker process: runs one workload for one client, once.

The driver starts a fresh worker for every run, because the Rust clients and
the Tokio runtime are process-wide and fixed by the first call.

Protocol on stdin and stdout, one line per message, ``<TAG> <json>``:

1. worker -> driver ``READY``: setup is done and the client is warm.
2. driver -> worker ``START``: carries the window for timed runs. A run is
   timed when the payload has ``end_epoch``; otherwise it is a count run.
3. worker -> driver ``WINDOW_END``: the timed section is over. The driver
   stops its socket probe here, so teardown sockets are never counted.
4. worker -> driver ``RESULT``: samples and process metrics, or an error.
"""

from __future__ import annotations

import asyncio
import json
import os
import resource
import sys
import time
import traceback
from typing import Any, Dict, Optional, Tuple

from . import probe
from .backends import library_versions, make_backend
from .workloads import WORKLOAD_CLASSES


def _emit(tag: str, payload: Dict[str, Any]) -> None:
    sys.stdout.write(f"{tag} {json.dumps(payload)}\n")
    sys.stdout.flush()


def _tokio_threads() -> Optional[int]:
    """Count this process's Tokio threads by thread name.

    Tokio names worker threads and blocking-pool threads alike
    (``tokio-rt-worker``; ``tokio-runtime-w`` in older releases), so the count
    can exceed the configured worker count.
    """
    try:
        count = 0
        for tid in os.listdir("/proc/self/task"):
            with open(f"/proc/self/task/{tid}/comm", "r", encoding="utf-8") as handle:
                if handle.read().startswith("tokio-r"):
                    count += 1
        return count
    except OSError:
        return None


def _pss_bytes() -> Optional[int]:
    try:
        import psutil

        return int(psutil.Process().memory_full_info().pss)
    except Exception:  # noqa: BLE001 - optional metric
        return None


def _to_monotonic(epoch_s: float) -> float:
    return time.monotonic() + (epoch_s - time.time())


async def _read_start() -> Dict[str, Any]:
    loop = asyncio.get_running_loop()
    line = await loop.run_in_executor(None, sys.stdin.readline)
    if not line.startswith("START"):
        raise RuntimeError(f"expected START from the driver, got {line!r}")
    return json.loads(line[len("START") :].strip() or "{}")


async def _run(spec: Dict[str, Any]) -> Dict[str, Any]:
    backend = make_backend(
        spec["client"],
        spec.get("project", ""),
        json_concurrency=int(spec.get("json_concurrency", 1)),
        grpc_connections=int(spec.get("grpc_connections", 1)),
    )
    workload = WORKLOAD_CLASSES[spec["workload"]](backend, spec)
    await workload.setup()
    _emit("READY", {"pid": os.getpid()})

    start = await _read_start()
    window: Optional[Tuple[float, float]] = None
    if "end_epoch" in start:
        window = (_to_monotonic(start["warm_end_epoch"]), _to_monotonic(start["end_epoch"]))
        delay = start["start_epoch"] - time.time()
        if delay > 0:
            await asyncio.sleep(delay)

    t_start_ns = time.time_ns()
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    result = await workload.run(window)
    wall_s = time.perf_counter() - wall_start
    cpu_s = time.process_time() - cpu_start
    t_end_ns = time.time_ns()

    # Snapshot taken before any teardown, while the workload sockets are open.
    own_connections = probe.process_connections(os.getpid())
    process = {
        "pid": os.getpid(),
        "cpu_s": result.pop("cpu_s", cpu_s),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "pss_bytes": _pss_bytes(),
        "tokio_threads": _tokio_threads(),
        "connections_at_end": len(own_connections),
        "remote_ips_at_end": sorted({conn[1] for conn in own_connections}),
        "rust_worker_threads_env": os.environ.get("GCS_RUST_WORKER_THREADS"),
    }
    _emit("WINDOW_END", {})

    describe = backend.describe()
    await workload.teardown()
    await backend.close()
    return {
        "status": "ok",
        "t_start_ns": result.pop("t_start_ns", t_start_ns),
        "t_end_ns": result.pop("t_end_ns", t_end_ns),
        "wall_s": wall_s,
        "process": process,
        "backend": describe,
        "reader_spread": workload.reader_spread,
        "versions": library_versions(),
        **result,
    }


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        sys.stderr.write("usage: python -m ffi_bench.worker '<spec json>'\n")
        return 2
    spec = json.loads(argv[0])
    try:
        blocked = probe.directpath_env()
        if blocked:
            raise RuntimeError(
                "refusing to run: DirectPath or xDS variables are set: " + ", ".join(blocked)
            )
        payload = asyncio.run(_run(spec))
    except BaseException as exc:  # noqa: BLE001 - reported to the driver
        payload = {
            "status": "error",
            "error": repr(exc)[:1000],
            "traceback": traceback.format_exc()[-4000:],
        }
        _emit("RESULT", payload)
        return 1
    _emit("RESULT", payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
