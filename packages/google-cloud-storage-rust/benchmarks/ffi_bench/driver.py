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

"""Benchmark driver: runs the WL1 to WL7 matrix and writes one record per run.

Usage::

    python -m ffi_bench.driver --dry-run
    python -m ffi_bench.driver --workloads wl1,wl2 --runs 10

Every run starts fresh worker processes: one for WL1 to WL4 and WL7, and
``workers`` (48 by default) for WL5 and WL6. Native and FFI runs alternate, and
the order flips on every run index, so neither client always goes first.

WL5 and WL6 always run for a time window. WL1, WL2, WL3 and WL7 run for a
window when ``short_duration_s`` is set, and for a fixed count otherwise.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import fnmatch
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import config as config_lib
from . import probe, report, seed, stats
from .config import Config
from .workloads import DURATION_WORKLOADS

SCHEMA_VERSION = 1
# Single-process workloads that run for a window when short_duration_s is set.
SHORT_TIMED_WORKLOADS = ("wl1", "wl2", "wl3", "wl7")
_BENCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclasses.dataclass(frozen=True)
class Cell:
    """One row of the run matrix: a workload on one API and one bucket type."""

    workload: str
    api: str  # "grpc" or "json"
    bucket_type: str  # "regional", "zonal" or "project"
    op: str = ""  # WL7 only: "list_objects" or "list_buckets"

    @property
    def label(self) -> str:
        parts = [self.workload, self.op, self.api, self.bucket_type]
        return "-".join(part for part in parts if part)


def build_matrix(cfg: Config) -> List[Cell]:
    """Return the cells to run, in order.

    ``cfg.workloads`` selects workloads. ``cfg.skip_cells`` then removes cells
    whose label matches any of its glob patterns.
    """
    cells: List[Cell] = []
    for workload in ("wl1",):
        cells += [Cell(workload, "grpc", "regional"), Cell(workload, "grpc", "zonal")]
    for workload in ("wl2", "wl3", "wl4", "wl5"):
        cells += [
            Cell(workload, "grpc", "regional"),
            Cell(workload, "grpc", "zonal"),
            Cell(workload, "json", "regional"),
        ]
    # BidiWriteObject is not available on Standard Regional; JSON is not
    # available on Zonal.
    cells += [Cell("wl6", "grpc", "zonal"), Cell("wl6", "json", "regional")]
    cells += [
        Cell("wl7", "grpc", "regional", "list_objects"),
        Cell("wl7", "grpc", "zonal", "list_objects"),
        # ListBuckets is project-scoped, so it has no bucket-type dimension.
        Cell("wl7", "grpc", "project", "list_buckets"),
    ]
    return [
        cell
        for cell in cells
        if cell.workload in cfg.workloads
        and not any(fnmatch.fnmatchcase(cell.label, pattern) for pattern in cfg.skip_cells)
    ]


def build_schedule(cfg: Config, matrix: Sequence[Cell]) -> List[Tuple[Cell, int]]:
    """Return ``(cell, run_index)`` in execution order, following ``cfg.order``."""
    indexes = range(1, cfg.runs + 1)
    if cfg.order == "pass":
        return [(cell, run_index) for run_index in indexes for cell in matrix]
    return [(cell, run_index) for cell in matrix for run_index in indexes]


def workload_params(cfg: Config, cell: Cell) -> Dict[str, Any]:
    """Return the parameters a worker needs for ``cell``."""
    if cell.workload == "wl1":
        return {"open_count": cfg.open_count}
    if cell.workload in ("wl2", "wl3"):
        passes = cfg.serial_passes if cell.workload == "wl2" else cfg.concurrent_passes
        return {
            "range_count": cfg.range_count,
            "range_size": cfg.range_size,
            "range_stride": cfg.range_stride,
            "passes": passes,
        }
    if cell.workload == "wl4":
        return {
            "random_count": cfg.random_count,
            "random_size": cfg.random_size,
            "object_size": cfg.small_object_size,
            "seed": cfg.seed,
            "warmup_s": cfg.short_warmup_s,
        }
    if cell.workload == "wl5":
        return {
            "scale_range_size": cfg.scale_range_size,
            "object_size": cfg.object_size,
            "seed": cfg.seed,
        }
    if cell.workload == "wl6":
        return {"object_size": cfg.object_size, "append_size": cfg.append_size}
    return {"list_calls": cfg.list_calls, "list_items": cfg.list_items}


def json_concurrency(cfg: Config, cell: Cell) -> int:
    """HTTP connections the native JSON client may open in one process."""
    if cell.api == "json" and cell.workload == "wl3":
        return cfg.range_count
    return 1


def grpc_connections(cfg: Config, cell: Cell) -> int:
    """gRPC data connections one worker process holds, for both clients.

    JSON requests and the list calls (WL7) stay on one connection, because the
    FFI binding has no setting to open more for them.
    """
    if cell.api == "grpc" and cell.workload != "wl7":
        return cfg.grpc_connections
    return 1


def requested_connections(cfg: Config, cell: Cell, client: str) -> Optional[int]:
    """Connections one worker process is expected to hold, if it is known.

    The FFI JSON pool is managed by the Rust SDK and has no knob, so the value
    is unknown (``None``) when more than one request is in flight.
    """
    if cell.api == "json" and cell.workload == "wl3":
        return cfg.range_count if client == "native" else None
    return grpc_connections(cfg, cell)


def timed_window(cfg: Config, cell: Cell) -> Optional[Tuple[float, float]]:
    """Return ``(warm-up seconds, measured seconds)``, or None for a count run."""
    if cell.workload in DURATION_WORKLOADS:
        return (cfg.warmup_s, cfg.duration_s)
    if cell.workload in SHORT_TIMED_WORKLOADS and cfg.short_duration_s > 0:
        return (cfg.short_warmup_s, cfg.short_duration_s)
    return None


def worker_spec(
    cfg: Config, cell: Cell, client: str, worker_index: int, run_id: str
) -> Dict[str, Any]:
    if cell.workload == "wl4":
        object_name = cfg.small_object
    elif cell.workload == "wl5":
        object_name = cfg.scale_object(worker_index)
    else:
        object_name = cfg.main_object
    prefix = cfg.list_prefix if cell.workload == "wl7" else cfg.run_prefix(run_id)
    return {
        "workload": cell.workload,
        "api": cell.api,
        "op": cell.op,
        "client": client,
        "project": cfg.project,
        "bucket": cfg.bucket_for(cell.bucket_type),
        "object": object_name,
        "prefix": prefix,
        "worker_index": worker_index,
        "json_concurrency": json_concurrency(cfg, cell),
        "grpc_connections": grpc_connections(cfg, cell),
        "params": workload_params(cfg, cell),
    }


def _git_sha() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_BENCH_DIR,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _iso(ns: Optional[int]) -> Optional[str]:
    if ns is None:
        return None
    return datetime.datetime.fromtimestamp(ns / 1e9, datetime.timezone.utc).isoformat()


class _Workers:
    """A set of worker processes and the message queue they write to."""

    def __init__(self, specs: Sequence[Dict[str, Any]], log_dir: str, run_id: str):
        env = os.environ.copy()
        env["PYTHONPATH"] = _BENCH_DIR + os.pathsep + env.get("PYTHONPATH", "")
        os.makedirs(log_dir, exist_ok=True)
        self.messages: "queue.Queue[Tuple[int, str, Dict[str, Any]]]" = queue.Queue()
        self.procs: List[subprocess.Popen] = []
        self._logs = []
        for index, spec in enumerate(specs):
            log = open(os.path.join(log_dir, f"{run_id}-w{index:03d}.err"), "w")
            self._logs.append(log)
            proc = subprocess.Popen(
                [sys.executable, "-m", "ffi_bench.worker", json.dumps(spec)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                env=env,
            )
            self.procs.append(proc)
            threading.Thread(target=self._pump, args=(index, proc), daemon=True).start()

    def _pump(self, index: int, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            tag, _, body = line.strip().partition(" ")
            if tag not in ("READY", "WINDOW_END", "RESULT"):
                continue  # stray library output on stdout
            try:
                payload = json.loads(body) if body else {}
            except json.JSONDecodeError:
                payload = {"status": "error", "error": f"bad message: {line[:200]!r}"}
            self.messages.put((index, tag, payload))
        self.messages.put((index, "EOF", {}))

    def wait_for(self, tag: str, timeout_s: float, results: Dict[int, Dict[str, Any]]) -> None:
        """Block until every live worker has sent ``tag``.

        ``RESULT`` messages are stored in ``results`` whenever they arrive. A
        worker that fails early is counted as done so the others can finish.
        """
        deadline = time.monotonic() + timeout_s
        pending = {i for i in range(len(self.procs)) if i not in results}
        seen = set()
        while pending - seen:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"timed out waiting for {tag} from workers {sorted(pending - seen)}")
            try:
                index, got, payload = self.messages.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            if got == "RESULT":
                results[index] = payload
                seen.add(index)
            elif got == tag:
                seen.add(index)
            elif got == "EOF" and index not in results:
                results[index] = {"status": "error", "error": "worker exited without a result"}
                seen.add(index)

    def send_start(self, payload: Dict[str, Any]) -> None:
        for proc in self.procs:
            try:
                proc.stdin.write(f"START {json.dumps(payload)}\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass

    def close(self) -> None:
        for proc in self.procs:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
        for log in self._logs:
            log.close()


def run_once(
    cfg: Config, cell: Cell, client: str, run_index: int, session: str, output_dir: str
) -> Dict[str, Any]:
    """Run one configuration once and return its record."""
    run_id = f"{session}-{cell.label}-{client}-r{run_index:02d}"
    timed = timed_window(cfg, cell)
    nprocs = cfg.workers if cell.workload in DURATION_WORKLOADS else 1
    specs = [worker_spec(cfg, cell, client, i, run_id) for i in range(nprocs)]
    record: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "run_id": run_id,
        "session": session,
        "cell": cell.label,
        "workload": cell.workload,
        "api": cell.api,
        "bucket_type": cell.bucket_type,
        "op": cell.op,
        "client": client,
        "run_index": run_index,
        "host": socket.gethostname(),
        "harness_git_sha": _git_sha(),
        "workers": nprocs,
        "params": specs[0]["params"],
    }

    workers = _Workers(specs, os.path.join(output_dir, "logs"), run_id)
    results: Dict[int, Dict[str, Any]] = {}
    probe_result: Dict[str, Any] = {}
    window: Dict[str, float] = {}
    host = probe.HostSampler()
    try:
        workers.wait_for("READY", cfg.setup_timeout_s, results)
        if timed is not None:
            warmup_s, duration_s = timed
            start = time.time() + 2.0
            window = {
                "start_epoch": start,
                "warm_end_epoch": start + warmup_s,
                "end_epoch": start + warmup_s + duration_s,
            }
        sockets = probe.SocketProbe([p.pid for p in workers.procs])
        sockets.start()
        host.start()
        workers.send_start(window)
        run_timeout = (sum(timed) + 600) if timed is not None else 3600
        workers.wait_for("WINDOW_END", run_timeout, results)
        probe_result = sockets.stop()
        workers.wait_for("RESULT", 1800, results)
    except TimeoutError as exc:
        record["status"] = "error"
        record["error"] = str(exc)
        for proc in workers.procs:
            if proc.poll() is None:
                proc.kill()
    finally:
        host.stop()
        workers.close()

    _fill_record(cfg, cell, client, record, results, probe_result, window)
    # Whole-host CPU and memory during the measured window, sampled on the VM.
    record["host"] = host.result(record.get("t_start_ns"), record.get("t_end_ns"))

    if cell.workload == "wl6" and client != "fake":
        # Outside the measured window: remove every object this run wrote.
        record["cleanup"] = asyncio.run(
            seed.delete_prefix(cfg, cfg.bucket_for(cell.bucket_type), cfg.run_prefix(run_id))
        )

    samples_dir = os.path.join(output_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)
    with open(os.path.join(samples_dir, f"{run_id}.json"), "w") as handle:
        json.dump(
            {"run_id": run_id, "latencies_s": record.pop("_latencies_s", [])}, handle
        )
    return record


def _fill_record(
    cfg: Config,
    cell: Cell,
    client: str,
    record: Dict[str, Any],
    results: Dict[int, Dict[str, Any]],
    probe_result: Dict[str, Any],
    window: Dict[str, float],
) -> None:
    """Aggregate per-worker results into the run record."""
    ok = [r for r in results.values() if r.get("status") == "ok"]
    failed = [r for r in results.values() if r.get("status") != "ok"]
    latencies: List[float] = [v for r in ok for v in r.get("latencies_s", [])]
    total_bytes = sum(r.get("bytes", 0) for r in ok)
    total_ops = sum(r.get("ops", 0) for r in ok)
    wall_s = max((r.get("wall_s", 0.0) for r in ok), default=0.0)

    if window:
        t_start_ns = int(window["warm_end_epoch"] * 1e9)
        t_end_ns = int(window["end_epoch"] * 1e9)
        span_s = window["end_epoch"] - window["warm_end_epoch"]
    else:
        t_start_ns = min((r["t_start_ns"] for r in ok), default=None)
        t_end_ns = max((r["t_end_ns"] for r in ok), default=None)
        # WL4 reports its own measured part, which excludes its warm-up reads.
        span_s = (t_end_ns - t_start_ns) / 1e9 if ok else wall_s
    if window and cell.workload in DURATION_WORKLOADS:
        # Many processes: throughput is the total over the shared window.
        measured_s = span_s
    else:
        # One process. Busy time: the sum of timed sections, excluding untimed
        # gaps, in the count mode and in the short timed mode alike.
        measured_s = sum(latencies)

    cpu_s = sum(r["process"]["cpu_s"] for r in ok)
    ncpu = os.cpu_count() or 1

    per_process = requested_connections(cfg, cell, client)
    requested_total = per_process * record["workers"] if per_process is not None else None
    observed = probe_result.get("observed_max_total")
    connections = {
        "requested_per_process": per_process,
        "requested_total": requested_total,
        "parity_ok": (observed == requested_total) if requested_total is not None else None,
        # True when every expected connection carried data, not only opened.
        "all_active": (
            probe_result.get("active_total") == requested_total
            if requested_total is not None and probe_result.get("active_total") is not None
            else None
        ),
        # Reader placement: opens used to get one reader on every connection.
        "reader_opens_max": max(
            ((r.get("reader_spread") or {}).get("opens", 0) for r in ok), default=0
        ),
        "readers_placed_min": min(
            ((r.get("reader_spread") or {}).get("placed_on_distinct_connections", 0) for r in ok),
            default=0,
        ),
        **{k: v for k, v in probe_result.items() if k not in ("remote_ips", "directpath_ips", "cloudpath_only")},
    }
    cloudpath = {
        "attempt_direct_path": False,
        "remote_ips": probe_result.get("remote_ips", []),
        "directpath_ips": probe_result.get("directpath_ips", []),
        "ok": bool(probe_result.get("cloudpath_only", True)),
    }

    first = ok[0] if ok else {}
    record.update(
        {
            "t_start_ns": t_start_ns,
            "t_end_ns": t_end_ns,
            "t_start_utc": _iso(t_start_ns),
            "t_end_utc": _iso(t_end_ns),
            "measured_s": measured_s,
            "window_s": span_s,
            "timed": bool(window),
            "wall_s": wall_s,
            "ops": total_ops,
            "bytes": total_bytes,
            "errors": sum(r.get("errors", 0) for r in ok),
            "error_samples": [s for r in ok for s in r.get("error_samples", [])][:5],
            "unmeasured_ops": sum(r.get("unmeasured_ops", 0) for r in ok),
            "latency_ms": stats.latency_summary_ms(latencies),
            "throughput_mb_s": (total_bytes / 1e6 / measured_s) if measured_s else None,
            "throughput_mib_s": (total_bytes / config_lib.MIB / measured_s) if measured_s else None,
            "ops_per_s": (total_ops / measured_s) if measured_s else None,
            "cpu_s": cpu_s,
            "cpu_pct_of_host": (cpu_s / (span_s * ncpu) * 100.0) if span_s else None,
            "host_cpus": ncpu,
            "peak_rss_bytes": sum(r["process"]["peak_rss_bytes"] for r in ok),
            "pss_bytes": sum(r["process"]["pss_bytes"] or 0 for r in ok),
            "connections": connections,
            "cloudpath": cloudpath,
            "tokio_threads_per_process": max(
                (r["process"]["tokio_threads"] or 0 for r in ok), default=0
            ),
            "rust_worker_threads_env": first.get("process", {}).get("rust_worker_threads_env"),
            "backend": first.get("backend"),
            "versions": first.get("versions"),
            "workers_ok": len(ok),
            "workers_failed": len(failed),
            "_latencies_s": latencies,
        }
    )
    if "status" not in record:
        if failed:
            record["status"] = "error"
            record["error"] = failed[0].get("error")
            record["traceback"] = failed[0].get("traceback")
        elif not cloudpath["ok"]:
            record["status"] = "failed_cloudpath"
        else:
            record["status"] = "ok"


def load_records(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    with open(path, "r") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _one_line(record: Dict[str, Any]) -> str:
    lat = record.get("latency_ms") or {}

    def fmt(value: Optional[float], spec: str = ".2f") -> str:
        return "-" if value is None else format(value, spec)

    conn = record.get("connections", {})
    return (
        f"{record['cell']:<28} {record['client']:<6} r{record['run_index']:02d} "
        f"{record['status']:<8} p50/p90/p99={fmt(lat.get('p50'))}/{fmt(lat.get('p90'))}/"
        f"{fmt(lat.get('p99'))} ms  {fmt(record.get('throughput_mb_s'), '.1f')} MB/s  "
        f"{fmt(record.get('ops_per_s'), '.1f')} ops/s  "
        f"conns={conn.get('observed_max_total')}/{conn.get('requested_total')} "
        f"active={conn.get('active_total')}"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    def extra(parser) -> None:
        parser.add_argument("--dry-run", action="store_true", help="Print the matrix and exit.")
        parser.add_argument("--session", default=None, help="Session name (default: UTC timestamp).")
        parser.add_argument(
            "--resume", action="store_true", help="Skip runs already recorded as ok in the session."
        )
        parser.add_argument(
            "--skip-fixture-check", action="store_true", help="Do not verify fixtures first."
        )

    args = config_lib.parse_args(argv, "Run the native vs FFI benchmark matrix.", extra)
    cfg = config_lib.load_config(args)
    cfg.validate(require_environment=not args.dry_run)
    matrix = build_matrix(cfg)

    if args.dry_run:
        total = len(matrix) * len(cfg.clients) * cfg.runs
        print(f"{len(matrix)} cells x {len(cfg.clients)} clients x {cfg.runs} runs = {total} runs")
        if cfg.skip_cells:
            print(f"skipped by --skip-cells: {', '.join(cfg.skip_cells)}")
        for cell in matrix:
            procs = cfg.workers if cell.workload in DURATION_WORKLOADS else 1
            timed = timed_window(cfg, cell)
            mode = f"{timed[1]:g}s after {timed[0]:g}s warm-up" if timed else "count"
            native = requested_connections(cfg, cell, "native")
            ffi = requested_connections(cfg, cell, "ffi")
            print(
                f"  {cell.label:<30} processes={procs} "
                f"connections/process=native:{native},ffi:{'sdk-managed' if ffi is None else ffi} "
                f"mode={mode}"
            )
        return 0

    blocked = probe.directpath_env()
    if blocked:
        print("refusing to run: DirectPath or xDS variables are set: " + ", ".join(blocked))
        return 2

    session = args.session or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = cfg.output_dir or os.path.join(
        os.path.expanduser("~"), "ffi-bench-results", session
    )
    os.makedirs(output_dir, exist_ok=True)
    runs_path = os.path.join(output_dir, "runs.jsonl")

    if not args.skip_fixture_check and "fake" not in cfg.clients:
        status = asyncio.run(seed.check_fixtures(cfg))
        if status["missing"]:
            print(f"{len(status['missing'])} fixtures are missing. Run: python -m ffi_bench.seed --create")
            return 2
        needs_bucket_list = any(cell.op == "list_buckets" for cell in matrix)
        if needs_bucket_list and status["list_buckets_ready"] is not True:
            print(
                f"ListBuckets needs {cfg.list_items} buckets; the project reports "
                f"{status['project_buckets']}. {status.get('list_buckets_error') or ''}"
            )
            return 2

    done = set()
    if args.resume:
        done = {
            (r["cell"], r["client"], r["run_index"])
            for r in load_records(runs_path)
            if r.get("status") == "ok"
        }

    with open(os.path.join(output_dir, "config.json"), "w") as handle:
        # Bucket and project names stay in the output directory, never the repo.
        json.dump({"session": session, "config": cfg.to_dict()}, handle, indent=2)

    print(f"session {session}: results in {output_dir}")
    failures = 0
    for cell, run_index in build_schedule(cfg, matrix):
        # Flip the order on every run so neither client always goes first.
        order = list(cfg.clients) if run_index % 2 else list(reversed(cfg.clients))
        for client in order:
            if (cell.label, client, run_index) in done:
                continue
            record = run_once(cfg, cell, client, run_index, session, output_dir)
            with open(runs_path, "a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(_one_line(record), flush=True)
            if record["status"] != "ok":
                failures += 1
            cooldown = (
                cfg.scale_cooldown_s if cell.workload in DURATION_WORKLOADS else cfg.cooldown_s
            )
            if cooldown > 0:
                time.sleep(cooldown)

    report.write_summaries(load_records(runs_path), output_dir)
    print(f"summaries written to {output_dir}; {failures} runs not ok")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
