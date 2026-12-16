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

"""Configuration for the FFI benchmark harness.

Every environment-specific value (project, buckets) is required and has no
default, so nothing about a particular environment is committed to the repo.

Precedence, lowest to highest: built-in default, ``FFI_BENCH_*`` environment
variable, command-line flag.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import re
from typing import Any, Dict, List, Optional, Sequence

KIB = 1024
MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

CLIENTS = ("native", "ffi")
WORKLOADS = ("wl1", "wl2", "wl3", "wl4", "wl5", "wl6", "wl7")

_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*$")
_UNITS = {
    "": 1,
    "b": 1,
    "kib": KIB,
    "mib": MIB,
    "gib": GIB,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
}


def parse_size(value: Any) -> int:
    """Parse ``"16MiB"``, ``"200MB"`` or a plain byte count into bytes."""
    if isinstance(value, int):
        return value
    match = _SIZE_RE.match(str(value))
    if not match or match.group(2).lower() not in _UNITS:
        raise ValueError(f"invalid size: {value!r}")
    return int(float(match.group(1)) * _UNITS[match.group(2).lower()])


def _parse_list(value: Any) -> List[str]:
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [part.strip() for part in str(value).split(",") if part.strip()]


@dataclasses.dataclass
class Config:
    """All knobs for a benchmark session.

    Sizes use binary units (MiB) to match the Python gRPC-over-UDS results.
    Throughput is still reported in decimal MB/s.
    """

    # --- Environment (required, no default) ---------------------------------
    project: str = ""
    regional_bucket: str = ""
    zonal_bucket: str = ""

    # --- Layout -------------------------------------------------------------
    prefix: str = "ffi-bench/"
    output_dir: str = ""

    # --- Session ------------------------------------------------------------
    runs: int = 10
    clients: List[str] = dataclasses.field(default_factory=lambda: list(CLIENTS))
    workloads: List[str] = dataclasses.field(default_factory=lambda: list(WORKLOADS))
    # Cell labels or glob patterns to leave out, such as ``wl[1-5]-grpc-regional``.
    skip_cells: List[str] = dataclasses.field(default_factory=list)
    # "cell": finish all runs of a cell before the next cell.
    # "pass": run every cell once, then start the next run index. A pass gives
    # an early result for every cell.
    order: str = "cell"
    cooldown_s: float = 5.0
    scale_cooldown_s: float = 120.0
    seed: int = 20261130
    setup_timeout_s: float = 600.0

    # --- Object shapes ------------------------------------------------------
    object_size: int = 200 * MIB
    small_object_size: int = 100 * MIB

    # --- WL1 Open -----------------------------------------------------------
    open_count: int = 100

    # --- WL2 / WL3 Read50x2x4 -----------------------------------------------
    range_count: int = 50
    range_size: int = 2 * MIB
    range_stride: int = 4 * MIB
    serial_passes: int = 10
    concurrent_passes: int = 20

    # --- WL4 Random8K -------------------------------------------------------
    random_count: int = 2000
    random_size: int = 8 * KIB

    # --- WL5 / WL6 scale ----------------------------------------------------
    workers: int = 48
    duration_s: float = 300.0
    warmup_s: float = 30.0
    scale_range_size: int = 16 * MIB
    append_size: int = 16 * MIB

    # --- WL7 control plane --------------------------------------------------
    list_calls: int = 100
    list_items: int = 100

    # --- Timed mode for the single-process workloads --------------------------
    # 0 keeps the count mode above. A positive ``short_duration_s`` runs WL1,
    # WL2, WL3 and WL7 for that many seconds, after ``short_warmup_s`` seconds
    # of unmeasured operations. WL4 keeps its fixed read count and only gains
    # the warm-up.
    short_duration_s: float = 0.0
    short_warmup_s: float = 0.0

    # --- Connections ----------------------------------------------------------
    # gRPC data connections per worker process, the same for both clients.
    # JSON and the list calls always use one connection per process.
    grpc_connections: int = 1

    def validate(self, require_environment: bool = True) -> None:
        """Raise ``ValueError`` when the configuration cannot be run."""
        if require_environment:
            missing = [
                name
                for name in ("project", "regional_bucket", "zonal_bucket")
                if not getattr(self, name)
            ]
            if missing:
                raise ValueError(
                    "missing required settings: "
                    + ", ".join(missing)
                    + " (set FFI_BENCH_<NAME> or pass --<name>)"
                )
        unknown = [c for c in self.clients if c not in CLIENTS + ("fake",)]
        if unknown:
            raise ValueError(f"unknown clients: {unknown}")
        unknown = [w for w in self.workloads if w not in WORKLOADS]
        if unknown:
            raise ValueError(f"unknown workloads: {unknown}")
        if self.runs < 1:
            raise ValueError("runs must be >= 1")
        if self.order not in ("cell", "pass"):
            raise ValueError(f"order must be 'cell' or 'pass', got {self.order!r}")
        if self.workers < 1:
            raise ValueError("workers must be >= 1")
        if self.duration_s <= 0 or self.warmup_s < 0:
            raise ValueError("duration_s must be > 0 and warmup_s >= 0")
        if self.short_duration_s < 0 or self.short_warmup_s < 0:
            raise ValueError("short_duration_s and short_warmup_s must be >= 0")
        if self.grpc_connections < 1:
            raise ValueError("grpc_connections must be >= 1")
        if not self.prefix or not self.prefix.endswith("/"):
            raise ValueError("prefix must be non-empty and end with '/'")
        last_range_end = (self.range_count - 1) * self.range_stride + self.range_size
        if last_range_end > self.object_size:
            raise ValueError(
                f"{self.range_count} ranges with stride {self.range_stride} overrun "
                f"a {self.object_size}-byte object"
            )
        if self.random_size > self.small_object_size:
            raise ValueError("random_size is larger than small_object_size")
        if self.scale_range_size > self.object_size:
            raise ValueError("scale_range_size is larger than object_size")

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    # --- Object layout ------------------------------------------------------
    # Everything the harness creates lives under ``prefix``. Fixtures are
    # created once by ``ffi_bench.seed``. WL6 writes go under ``runs/``.

    def bucket_for(self, bucket_type: str) -> str:
        if bucket_type == "regional":
            return self.regional_bucket
        if bucket_type == "zonal":
            return self.zonal_bucket
        return ""

    @property
    def fixtures_prefix(self) -> str:
        return f"{self.prefix}fixtures/"

    @property
    def main_object(self) -> str:
        return f"{self.fixtures_prefix}read-main"

    @property
    def small_object(self) -> str:
        return f"{self.fixtures_prefix}read-small"

    def scale_object(self, worker_index: int) -> str:
        return f"{self.fixtures_prefix}scale/w{worker_index:03d}"

    @property
    def list_prefix(self) -> str:
        return f"{self.fixtures_prefix}list/"

    def list_object(self, index: int) -> str:
        return f"{self.list_prefix}item-{index:04d}"

    def run_prefix(self, run_id: str) -> str:
        return f"{self.prefix}runs/{run_id}/"


# (field name, kind, help). ``kind`` is one of str, int, float, size, list.
_FIELDS = [
    ("project", "str", "GCP project ID that owns the buckets (required)."),
    ("regional_bucket", "str", "Standard Regional, non-HNS bucket (required)."),
    ("zonal_bucket", "str", "Zonal (Rapid) bucket (required)."),
    ("prefix", "str", "Object name prefix for everything the harness creates."),
    ("output_dir", "str", "Directory for runs.jsonl and the summaries."),
    ("runs", "int", "Runs per configuration and client."),
    ("clients", "list", "Comma-separated clients: native,ffi."),
    ("workloads", "list", "Comma-separated workloads: wl1..wl7."),
    ("skip_cells", "list", "Comma-separated cell labels or glob patterns to skip."),
    ("order", "str", "Run order: cell (all runs of a cell first) or pass (all cells per run index)."),
    ("cooldown_s", "float", "Pause after a short run, in seconds."),
    ("scale_cooldown_s", "float", "Pause after a WL5 or WL6 run, in seconds."),
    ("seed", "int", "Seed for random offsets, shared by both clients."),
    ("setup_timeout_s", "float", "Timeout for worker setup, in seconds."),
    ("object_size", "size", "Size of the main read and write object."),
    ("small_object_size", "size", "Size of the WL4 object."),
    ("open_count", "int", "WL1: opens per run."),
    ("range_count", "int", "WL2/WL3: ranges per pass."),
    ("range_size", "size", "WL2/WL3: bytes per range."),
    ("range_stride", "size", "WL2/WL3: distance between range starts."),
    ("serial_passes", "int", "WL2: passes per run."),
    ("concurrent_passes", "int", "WL3: passes per run."),
    ("random_count", "int", "WL4: ranges per run."),
    ("random_size", "size", "WL4: bytes per range."),
    ("workers", "int", "WL5/WL6: worker processes."),
    ("duration_s", "float", "WL5/WL6: measured seconds."),
    ("warmup_s", "float", "WL5/WL6: warm-up seconds before the measured window."),
    ("scale_range_size", "size", "WL5: bytes per read."),
    ("append_size", "size", "WL6 gRPC: bytes per append."),
    ("list_calls", "int", "WL7: calls per run."),
    ("list_items", "int", "WL7: items requested per call."),
    ("short_duration_s", "float", "WL1/WL2/WL3/WL7: measured seconds; 0 keeps the count mode."),
    ("short_warmup_s", "float", "WL1 to WL4 and WL7: warm-up seconds before the measured part."),
    ("grpc_connections", "int", "gRPC data connections per worker process, for both clients."),
]


def _coerce(kind: str, value: Any) -> Any:
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "size":
        return parse_size(value)
    if kind == "list":
        return _parse_list(value)
    return str(value)


def env_name(field: str) -> str:
    return "FFI_BENCH_" + field.upper()


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add one ``--flag`` per configuration field to ``parser``."""
    for name, _kind, help_text in _FIELDS:
        parser.add_argument(
            "--" + name.replace("_", "-"),
            dest=name,
            default=None,
            help=f"{help_text} Env: {env_name(name)}.",
        )


def load_config(
    args: Optional[argparse.Namespace] = None,
    environ: Optional[Dict[str, str]] = None,
) -> Config:
    """Build a :class:`Config` from defaults, then environment, then flags."""
    environ = os.environ if environ is None else environ
    cfg = Config()
    for name, kind, _help in _FIELDS:
        raw = environ.get(env_name(name))
        if raw not in (None, ""):
            setattr(cfg, name, _coerce(kind, raw))
        if args is not None:
            flag = getattr(args, name, None)
            if flag not in (None, ""):
                setattr(cfg, name, _coerce(kind, flag))
    return cfg


def parse_args(
    argv: Optional[Sequence[str]], description: str, extra=None
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    add_arguments(parser)
    if extra is not None:
        extra(parser)
    return parser.parse_args(argv)
