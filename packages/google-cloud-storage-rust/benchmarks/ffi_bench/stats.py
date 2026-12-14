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

"""Latency statistics and range generators shared by every workload."""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def percentile(sorted_values: Sequence[float], q: float) -> Optional[float]:
    """Return the ``q`` quantile (0..1) using linear interpolation.

    ``sorted_values`` must be sorted ascending. Returns ``None`` when empty.
    """
    n = len(sorted_values)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac)


def latency_summary_ms(values_s: Iterable[float]) -> Dict[str, Any]:
    """Summarize latencies given in seconds; all outputs are in milliseconds."""
    ordered = sorted(values_s)
    if not ordered:
        return {
            "count": 0,
            "min": None,
            "mean": None,
            "p50": None,
            "p90": None,
            "p99": None,
            "max": None,
        }
    to_ms = 1000.0
    return {
        "count": len(ordered),
        "min": ordered[0] * to_ms,
        "mean": statistics.fmean(ordered) * to_ms,
        "p50": percentile(ordered, 0.50) * to_ms,
        "p90": percentile(ordered, 0.90) * to_ms,
        "p99": percentile(ordered, 0.99) * to_ms,
        "max": ordered[-1] * to_ms,
    }


def describe(values: Iterable[Optional[float]]) -> Dict[str, Any]:
    """Return n, median, mean, stdev, min and max of the non-``None`` values."""
    data = [float(v) for v in values if v is not None]
    if not data:
        return {"n": 0, "median": None, "mean": None, "stdev": None, "min": None, "max": None}
    return {
        "n": len(data),
        "median": statistics.median(data),
        "mean": statistics.fmean(data),
        "stdev": statistics.stdev(data) if len(data) > 1 else 0.0,
        "min": min(data),
        "max": max(data),
    }


def pct_diff(value: Optional[float], baseline: Optional[float]) -> Optional[float]:
    """Return ``(value - baseline) / baseline`` as a percentage."""
    if value is None or baseline is None or baseline == 0:
        return None
    return (value - baseline) / baseline * 100.0


def stride_ranges(count: int, size: int, stride: int) -> List[Tuple[int, int]]:
    """Return ``count`` ``(offset, length)`` ranges of ``size`` every ``stride`` bytes."""
    return [(i * stride, size) for i in range(count)]


def random_ranges(
    count: int, size: int, object_size: int, seed: int
) -> List[Tuple[int, int]]:
    """Return ``count`` seeded random ``(offset, length)`` ranges inside the object.

    The same seed yields the same offsets, so both clients read identical ranges.
    """
    if size > object_size:
        raise ValueError("range size is larger than the object")
    rng = random.Random(seed)
    max_offset = object_size - size
    return [(rng.randint(0, max_offset), size) for _ in range(count)]
