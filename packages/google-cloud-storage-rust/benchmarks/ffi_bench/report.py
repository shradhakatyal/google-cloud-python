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

"""Aggregate ``runs.jsonl`` into per-run and per-configuration summaries.

Outputs, all written next to ``runs.jsonl``:

* ``runs.csv``: one row per run (the individual run log).
* ``summary.json`` and ``summary.csv``: one row per configuration and client,
  with n, median, mean, stdev, min and max of every metric.
* ``summary.md``: one Markdown table per configuration, comparing the medians
  of Native and FFI with the percentage difference.

Usage::

    python -m ffi_bench.report <output_dir>
"""

from __future__ import annotations

import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import stats

# (key in the summary, label, extractor from a run record)
METRICS = [
    ("latency_p50_ms", "Latency P50 (ms)", lambda r: (r.get("latency_ms") or {}).get("p50")),
    ("latency_p90_ms", "Latency P90 (ms)", lambda r: (r.get("latency_ms") or {}).get("p90")),
    ("latency_p99_ms", "Latency P99 (ms)", lambda r: (r.get("latency_ms") or {}).get("p99")),
    ("throughput_mb_s", "Throughput (MB/s)", lambda r: r.get("throughput_mb_s") or None),
    ("ops_per_s", "Throughput (ops/s)", lambda r: r.get("ops_per_s")),
    ("cpu_s", "Process CPU (s)", lambda r: r.get("cpu_s")),
    ("cpu_pct_of_host", "Process CPU (% of host)", lambda r: r.get("cpu_pct_of_host")),
    (
        "host_cpu_utilization_pct",
        "Host CPU utilization (%)",
        lambda r: (r.get("host") or {}).get("cpu_utilization_pct"),
    ),
    (
        "host_memory_used_pct_peak",
        "Host peak memory used (%)",
        lambda r: (r.get("host") or {}).get("memory_used_pct_peak"),
    ),
    ("peak_rss_mib", "Peak RSS (MiB)", lambda r: _mib(r.get("peak_rss_bytes"))),
    (
        "connections_observed",
        "TCP connections (observed max)",
        lambda r: (r.get("connections") or {}).get("observed_max_total"),
    ),
    (
        "connections_active",
        "TCP connections that carried data",
        lambda r: (r.get("connections") or {}).get("active_total"),
    ),
]

RUN_COLUMNS = [
    "run_id",
    "cell",
    "workload",
    "api",
    "bucket_type",
    "op",
    "client",
    "run_index",
    "status",
    "t_start_utc",
    "t_end_utc",
    "workers",
    "ops",
    "bytes",
    "errors",
    "measured_s",
    "latency_p50_ms",
    "latency_p90_ms",
    "latency_p99_ms",
    "throughput_mb_s",
    "ops_per_s",
    "cpu_s",
    "cpu_pct_of_host",
    "host_cpu_utilization_pct",
    "host_memory_used_pct_peak",
    "peak_rss_mib",
    "connections_requested",
    "connections_observed",
    "connections_active",
    "connections_parity_ok",
    "cloudpath_ok",
    "tokio_threads_per_process",
]


def _mib(value: Optional[float]) -> Optional[float]:
    return None if value is None else value / (1024 * 1024)


def flatten(record: Dict[str, Any]) -> Dict[str, Any]:
    """Return the ``runs.csv`` row for one run record."""
    row = {key: record.get(key) for key in RUN_COLUMNS}
    for key, _label, extract in METRICS:
        row[key] = extract(record)
    connections = record.get("connections") or {}
    row["connections_requested"] = connections.get("requested_total")
    row["connections_parity_ok"] = connections.get("parity_ok")
    row["cloudpath_ok"] = (record.get("cloudpath") or {}).get("ok")
    return row


def summarize(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return one summary per (cell, client), using only runs with status ok."""
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    order: List[Tuple[str, str]] = []
    for record in records:
        key = (record["cell"], record["client"])
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(record)

    summaries = []
    for cell, client in order:
        runs = groups[(cell, client)]
        ok = [r for r in runs if r.get("status") == "ok"]
        summary: Dict[str, Any] = {
            "cell": cell,
            "client": client,
            "runs_total": len(runs),
            "runs_ok": len(ok),
            "metrics": {key: stats.describe(extract(r) for r in ok) for key, _l, extract in METRICS},
        }
        summaries.append(summary)
    return summaries


def compare(summaries: Sequence[Dict[str, Any]], baseline: str = "native") -> List[Dict[str, Any]]:
    """Attach ``pct_diff_vs_native`` of the medians to every non-baseline summary."""
    base = {s["cell"]: s for s in summaries if s["client"] == baseline}
    out = []
    for summary in summaries:
        item = dict(summary)
        reference = base.get(summary["cell"])
        if summary["client"] != baseline and reference is not None:
            item["pct_diff_vs_native"] = {
                key: stats.pct_diff(
                    summary["metrics"][key]["median"], reference["metrics"][key]["median"]
                )
                for key, _l, _e in METRICS
            }
        out.append(item)
    return out


def _fmt(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:,.{digits}f}"


def _fmt_pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:+.1f}%"


def markdown(summaries: Sequence[Dict[str, Any]]) -> str:
    """Render one table per cell with Native, FFI and the percentage difference."""
    by_cell: Dict[str, Dict[str, Dict[str, Any]]] = {}
    order: List[str] = []
    for summary in summaries:
        if summary["cell"] not in by_cell:
            by_cell[summary["cell"]] = {}
            order.append(summary["cell"])
        by_cell[summary["cell"]][summary["client"]] = summary

    lines: List[str] = []
    for cell in order:
        native = by_cell[cell].get("native")
        ffi = by_cell[cell].get("ffi")
        lines.append(f"### {cell}")
        lines.append("")
        lines.append(
            f"Runs ok: Native {native['runs_ok'] if native else 0}, "
            f"FFI {ffi['runs_ok'] if ffi else 0}. Values are medians across runs."
        )
        lines.append("")
        lines.append("| Metric | Native | FFI (PyO3) | % Diff vs Native |")
        lines.append("| --- | ---: | ---: | ---: |")
        for key, label, _extract in METRICS:
            native_value = native["metrics"][key]["median"] if native else None
            ffi_value = ffi["metrics"][key]["median"] if ffi else None
            if native_value is None and ffi_value is None:
                continue
            diff = (ffi or {}).get("pct_diff_vs_native", {}).get(key)
            lines.append(
                f"| {label} | {_fmt(native_value)} | {_fmt(ffi_value)} | {_fmt_pct(diff)} |"
            )
        lines.append("")
    return "\n".join(lines)


def write_summaries(records: Sequence[Dict[str, Any]], output_dir: str) -> Dict[str, str]:
    """Write all summary files and return their paths."""
    os.makedirs(output_dir, exist_ok=True)
    paths = {
        name: os.path.join(output_dir, name)
        for name in ("runs.csv", "summary.json", "summary.csv", "summary.md")
    }

    with open(paths["runs.csv"], "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUN_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow(flatten(record))

    summaries = compare(summarize(records))
    with open(paths["summary.json"], "w") as handle:
        json.dump(summaries, handle, indent=2)

    with open(paths["summary.csv"], "w", newline="") as handle:
        columns = ["cell", "client", "runs_ok", "metric", "n", "median", "mean", "stdev", "min", "max", "pct_diff_vs_native"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for summary in summaries:
            for key, _label, _extract in METRICS:
                row = {
                    "cell": summary["cell"],
                    "client": summary["client"],
                    "runs_ok": summary["runs_ok"],
                    "metric": key,
                    **summary["metrics"][key],
                    "pct_diff_vs_native": summary.get("pct_diff_vs_native", {}).get(key),
                }
                writer.writerow(row)

    with open(paths["summary.md"], "w") as handle:
        handle.write(markdown(summaries))
    return paths


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) != 1:
        sys.stderr.write("usage: python -m ffi_bench.report <output_dir>\n")
        return 2
    output_dir = argv[0]
    runs_path = os.path.join(output_dir, "runs.jsonl")
    if not os.path.exists(runs_path):
        sys.stderr.write(f"no runs.jsonl in {output_dir}\n")
        return 1
    with open(runs_path, "r") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    for name, path in write_summaries(records, output_dir).items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
