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

"""Unit tests for the FFI benchmark harness. None of them touch the network."""

from __future__ import annotations

import json
import os
import sys

import pytest

_BENCH_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from ffi_bench import config as config_lib  # noqa: E402
from ffi_bench import driver, probe, report, seed, stats  # noqa: E402
from ffi_bench.config import KIB, MIB, Config  # noqa: E402


def _cfg(**overrides) -> Config:
    cfg = Config(project="test-project", regional_bucket="test-rb", zonal_bucket="test-zb")
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


# --------------------------------------------------------------------------
# stats
# --------------------------------------------------------------------------


def test_percentile_interpolates_linearly():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert stats.percentile(values, 0.0) == 1.0
    assert stats.percentile(values, 0.5) == 3.0
    assert stats.percentile(values, 1.0) == 5.0
    assert stats.percentile(values, 0.9) == pytest.approx(4.6)
    assert stats.percentile(values, 0.99) == pytest.approx(4.96)


def test_percentile_edge_cases():
    assert stats.percentile([], 0.5) is None
    assert stats.percentile([7.0], 0.99) == 7.0


def test_latency_summary_is_in_milliseconds():
    summary = stats.latency_summary_ms([0.001, 0.002, 0.003])
    assert summary["count"] == 3
    assert summary["min"] == pytest.approx(1.0)
    assert summary["p50"] == pytest.approx(2.0)
    assert summary["max"] == pytest.approx(3.0)
    assert stats.latency_summary_ms([])["p99"] is None


def test_stride_ranges_fit_inside_the_default_object():
    cfg = Config()
    ranges = stats.stride_ranges(cfg.range_count, cfg.range_size, cfg.range_stride)
    assert len(ranges) == 50
    assert ranges[0] == (0, 2 * MIB)
    assert ranges[1] == (4 * MIB, 2 * MIB)
    last_offset, last_length = ranges[-1]
    assert last_offset + last_length <= cfg.object_size
    assert sum(length for _, length in ranges) == 100 * MIB


def test_random_ranges_are_seeded_and_bounded():
    first = stats.random_ranges(2000, 8 * KIB, 100 * MIB, seed=7)
    second = stats.random_ranges(2000, 8 * KIB, 100 * MIB, seed=7)
    other = stats.random_ranges(2000, 8 * KIB, 100 * MIB, seed=8)
    assert first == second
    assert first != other
    assert all(0 <= offset and offset + length <= 100 * MIB for offset, length in first)
    with pytest.raises(ValueError):
        stats.random_ranges(1, 2 * MIB, MIB, seed=1)


def test_pct_diff_and_describe():
    assert stats.pct_diff(110.0, 100.0) == pytest.approx(10.0)
    assert stats.pct_diff(1.0, 0.0) is None
    assert stats.pct_diff(None, 1.0) is None
    described = stats.describe([1.0, None, 3.0])
    assert described["n"] == 2
    assert described["median"] == 2.0
    assert stats.describe([])["median"] is None


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------


def test_parse_size_units():
    assert config_lib.parse_size("16MiB") == 16 * MIB
    assert config_lib.parse_size("8KiB") == 8 * KIB
    assert config_lib.parse_size("200MB") == 200_000_000
    assert config_lib.parse_size(123) == 123
    with pytest.raises(ValueError):
        config_lib.parse_size("12 parsecs")


def test_environment_values_have_no_default():
    cfg = Config()
    assert cfg.project == ""
    assert cfg.regional_bucket == ""
    assert cfg.zonal_bucket == ""
    with pytest.raises(ValueError, match="missing required settings"):
        cfg.validate()


def test_config_precedence_flag_over_env_over_default():
    args = config_lib.parse_args(["--runs", "3"], "test")
    cfg = config_lib.load_config(
        args,
        environ={
            "FFI_BENCH_RUNS": "7",
            "FFI_BENCH_WORKERS": "4",
            "FFI_BENCH_SCALE_RANGE_SIZE": "1MiB",
            "FFI_BENCH_CLIENTS": "ffi",
        },
    )
    assert cfg.runs == 3  # flag wins over env
    assert cfg.workers == 4  # env wins over default
    assert cfg.scale_range_size == MIB
    assert cfg.clients == ["ffi"]
    assert cfg.duration_s == 300.0  # default


def test_validate_rejects_ranges_that_overrun_the_object():
    cfg = _cfg(object_size=200_000_000)  # decimal 200 MB is too small for a 4 MiB stride
    with pytest.raises(ValueError, match="overrun"):
        cfg.validate()
    _cfg().validate()


def test_validate_rejects_bad_prefix_and_unknown_names():
    with pytest.raises(ValueError, match="prefix"):
        _cfg(prefix="no-trailing-slash").validate()
    with pytest.raises(ValueError, match="unknown workloads"):
        _cfg(workloads=["wl9"]).validate()
    with pytest.raises(ValueError, match="unknown clients"):
        _cfg(clients=["golang"]).validate()


def test_object_layout_stays_under_the_prefix():
    cfg = _cfg(prefix="bench/")
    names = [cfg.main_object, cfg.small_object, cfg.scale_object(3), cfg.list_object(9)]
    names.append(cfg.run_prefix("run-1"))
    assert all(name.startswith("bench/") for name in names)
    assert cfg.scale_object(3).endswith("w003")
    assert cfg.bucket_for("regional") == "test-rb"
    assert cfg.bucket_for("zonal") == "test-zb"
    assert cfg.bucket_for("project") == ""


# --------------------------------------------------------------------------
# probe
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ip,expected",
    [
        ("34.126.0.1", True),
        ("34.126.63.254", True),
        ("34.126.64.1", False),
        ("142.250.72.59", False),
        ("2001:4860:8040::1", True),
        ("2001:4860:807f:ffff::1", True),
        ("2001:4860:8080::1", False),
        ("2607:f8b0:4005::200a", False),
        ("::ffff:34.126.0.1", True),
        ("not-an-ip", False),
    ],
)
def test_is_directpath(ip, expected):
    assert probe.is_directpath(ip) is expected


def test_classify_fails_on_any_directpath_address():
    clean = probe.classify(["142.250.72.59", "142.250.72.59"])
    assert clean["cloudpath_only"] is True
    assert clean["remote_ips"] == ["142.250.72.59"]
    mixed = probe.classify(["142.250.72.59", "34.126.1.2"])
    assert mixed["cloudpath_only"] is False
    assert mixed["directpath_ips"] == ["34.126.1.2"]


def test_directpath_env_detection():
    assert probe.directpath_env({}) == []
    assert probe.directpath_env({"GRPC_XDS_BOOTSTRAP": "/tmp/x"}) == ["GRPC_XDS_BOOTSTRAP"]
    assert probe.directpath_env({"GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS": ""}) == []


def test_host_sampler_window_and_fallback():
    import time

    sampler = probe.HostSampler(interval_s=0.05)
    sampler.start()
    time.sleep(0.4)
    sampler.stop()
    everything = sampler.result(None, None)
    assert everything["samples"] >= 2
    assert everything["window_matched"] is False
    assert 0.0 <= everything["cpu_utilization_pct"] <= 100.0
    assert 0.0 < everything["memory_used_pct_peak"] <= 100.0
    now = time.time_ns()
    inside = sampler.result(now - 10**9, now)
    assert inside["window_matched"] is True
    assert probe.HostSampler().result(0, 1)["samples"] == 0
    # A run shorter than one interval still gets one sample, taken at stop.
    short = probe.HostSampler(interval_s=60.0)
    short.start()
    time.sleep(0.05)
    short.stop()
    short.stop()  # idempotent
    assert short.result(None, None)["samples"] == 1


def test_process_connections_of_missing_pid_is_empty():
    assert probe.process_connections(2**31 - 1) == []


_SS_OUTPUT = """\
0      0          10.128.0.5:33582      142.250.1.207:443
\t cubic wscale:8,10 rto:204 mss:1408 bytes_sent:7699 bytes_acked:7700 bytes_received:14464 segs_out:14
0      0      [2600:1900:4000:1::5]:40000      [2607:f8b0:4001:c5a::cf]:443
\t cubic rto:204 bytes_sent:1000000 bytes_acked:1000000 bytes_received:5000000 segs_out:14
0      0      [::ffff:10.128.0.5]:40001      [::ffff:142.250.1.207]:443
\t cubic rto:204 bytes_acked:300 segs_out:14
"""


def test_parse_ss_reads_byte_counters_per_connection():
    counts = probe.parse_ss(_SS_OUTPUT)
    assert counts == {
        (33582, "142.250.1.207"): 7700 + 14464,
        (40000, "2607:f8b0:4001:c5a::cf"): 6000000,
        # An IPv4-mapped address compares equal to the plain IPv4 address.
        (40001, "142.250.1.207"): 300,
    }
    assert probe.parse_ss("") == {}


def test_count_active_ignores_idle_connections():
    mib = 1024 * 1024
    assert probe.count_active([]) == 0
    assert probe.count_active([10 * mib] * 4) == 4
    # A handshake alone is under the byte floor.
    assert probe.count_active([10 * mib, 20 * 1024, 20 * 1024, 20 * 1024]) == 1
    # A connection far below the busiest one in the process is not active.
    assert probe.count_active([1000 * mib, 10 * mib]) == 1


def test_socket_probe_reports_active_connections(monkeypatch):
    pid = os.getpid()
    sockets = probe.SocketProbe([pid])
    conns = [(5000 + i, "142.250.1.207", 443) for i in range(4)]
    monkeypatch.setattr(probe, "process_connections", lambda _pid: conns)
    moved = {(5000, "142.250.1.207"): 9_000_000, (5001, "142.250.1.207"): 8_000_000,
             (5002, "142.250.1.207"): 9_500_000, (5003, "142.250.1.207"): 20_000}
    monkeypatch.setattr(probe, "connection_bytes", lambda: moved)
    result = sockets.stop()
    assert result["observed_max_total"] == 4
    assert result["active_total"] == 3
    assert result["active_min_per_process"] == 3

    # Without ss the count is unknown, never zero.
    monkeypatch.setattr(probe, "connection_bytes", lambda: None)
    assert probe.SocketProbe([pid]).stop()["active_total"] is None


# --------------------------------------------------------------------------
# matrix
# --------------------------------------------------------------------------


def test_matrix_has_the_expected_cells():
    labels = [cell.label for cell in driver.build_matrix(_cfg())]
    assert len(labels) == 19
    assert len(set(labels)) == 19
    assert "wl1-grpc-regional" in labels and "wl1-grpc-zonal" in labels
    assert "wl1-json-regional" not in labels
    assert "wl6-grpc-zonal" in labels and "wl6-json-regional" in labels
    assert "wl6-grpc-regional" not in labels
    assert labels.count("wl7-list_buckets-grpc-project") == 1
    assert [c.label for c in driver.build_matrix(_cfg(workloads=["wl4"]))] == [
        "wl4-grpc-regional",
        "wl4-grpc-zonal",
        "wl4-json-regional",
    ]


def test_skip_cells_removes_matching_cells():
    blocked = "wl[1-5]-grpc-regional"
    labels = [cell.label for cell in driver.build_matrix(_cfg(skip_cells=[blocked]))]
    assert len(labels) == 14
    assert not any(label.endswith("-grpc-regional") and label[:3] != "wl7" for label in labels)
    # ListObjects on the Regional bucket is not a BidiRead cell and stays.
    assert "wl7-list_objects-grpc-regional" in labels
    assert "wl2-grpc-zonal" in labels and "wl2-json-regional" in labels
    exact = driver.build_matrix(_cfg(skip_cells=["wl6-json-regional", "wl1-grpc-zonal"]))
    assert len(exact) == 17


def test_dry_run_reports_skipped_cells(capsys):
    assert driver.main(["--dry-run", "--skip-cells", "wl[1-5]-grpc-regional"]) == 0
    out = capsys.readouterr().out
    assert "14 cells x 2 clients x 10 runs = 280 runs" in out
    assert "skipped by --skip-cells" in out


def test_schedule_order_cell_and_pass():
    cfg = _cfg(workloads=["wl1"], runs=2)
    matrix = driver.build_matrix(cfg)
    by_cell = [(cell.label, index) for cell, index in driver.build_schedule(cfg, matrix)]
    assert by_cell == [
        ("wl1-grpc-regional", 1),
        ("wl1-grpc-regional", 2),
        ("wl1-grpc-zonal", 1),
        ("wl1-grpc-zonal", 2),
    ]
    cfg.order = "pass"
    by_pass = [(cell.label, index) for cell, index in driver.build_schedule(cfg, matrix)]
    assert by_pass == [
        ("wl1-grpc-regional", 1),
        ("wl1-grpc-zonal", 1),
        ("wl1-grpc-regional", 2),
        ("wl1-grpc-zonal", 2),
    ]
    with pytest.raises(ValueError, match="order"):
        _cfg(order="random").validate()


def test_requested_connections():
    cfg = _cfg()
    grpc = driver.Cell("wl5", "grpc", "zonal")
    wl3_json = driver.Cell("wl3", "json", "regional")
    assert driver.requested_connections(cfg, grpc, "native") == 1
    assert driver.requested_connections(cfg, grpc, "ffi") == 1
    assert driver.requested_connections(cfg, wl3_json, "native") == 50
    assert driver.requested_connections(cfg, wl3_json, "ffi") is None
    assert driver.json_concurrency(cfg, wl3_json) == 50
    assert driver.json_concurrency(cfg, grpc) == 1


def test_grpc_connections_apply_to_grpc_data_cells_only():
    cfg = _cfg(grpc_connections=4)
    for client in ("native", "ffi"):
        for workload in ("wl1", "wl2", "wl3", "wl4", "wl5", "wl6"):
            cell = driver.Cell(workload, "grpc", "zonal")
            assert driver.requested_connections(cfg, cell, client) == 4
        # JSON and the list calls stay on one connection for both clients.
        assert driver.requested_connections(cfg, driver.Cell("wl5", "json", "regional"), client) == 1
        assert (
            driver.requested_connections(
                cfg, driver.Cell("wl7", "grpc", "zonal", "list_objects"), client
            )
            == 1
        )
    spec = driver.worker_spec(cfg, driver.Cell("wl2", "grpc", "zonal"), "ffi", 0, "run-1")
    assert spec["grpc_connections"] == 4
    spec = driver.worker_spec(cfg, driver.Cell("wl2", "json", "regional"), "ffi", 0, "run-1")
    assert spec["grpc_connections"] == 1
    with pytest.raises(ValueError, match="grpc_connections"):
        _cfg(grpc_connections=0).validate()


def test_timed_window_per_workload():
    cfg = _cfg(duration_s=180.0, warmup_s=15.0)
    # Count mode by default for the single-process workloads.
    assert driver.timed_window(cfg, driver.Cell("wl2", "grpc", "zonal")) is None
    assert driver.timed_window(cfg, driver.Cell("wl5", "grpc", "zonal")) == (15.0, 180.0)
    cfg = _cfg(duration_s=180.0, warmup_s=15.0, short_duration_s=45.0, short_warmup_s=10.0)
    for workload in ("wl1", "wl2", "wl3", "wl7"):
        assert driver.timed_window(cfg, driver.Cell(workload, "grpc", "zonal")) == (10.0, 45.0)
    # WL4 keeps its fixed read count; it only gains the warm-up.
    wl4 = driver.Cell("wl4", "grpc", "zonal")
    assert driver.timed_window(cfg, wl4) is None
    assert driver.workload_params(cfg, wl4)["warmup_s"] == 10.0
    assert driver.timed_window(cfg, driver.Cell("wl6", "grpc", "zonal")) == (15.0, 180.0)


def test_worker_spec_objects_and_prefixes():
    cfg = _cfg()
    wl4 = driver.worker_spec(cfg, driver.Cell("wl4", "grpc", "zonal"), "ffi", 0, "run-1")
    assert wl4["object"] == cfg.small_object and wl4["bucket"] == "test-zb"
    assert wl4["params"]["seed"] == cfg.seed
    wl5 = driver.worker_spec(cfg, driver.Cell("wl5", "json", "regional"), "native", 5, "run-1")
    assert wl5["object"] == cfg.scale_object(5) and wl5["worker_index"] == 5
    wl6 = driver.worker_spec(cfg, driver.Cell("wl6", "grpc", "zonal"), "ffi", 0, "run-1")
    assert wl6["prefix"] == cfg.run_prefix("run-1")
    wl7 = driver.worker_spec(cfg, driver.Cell("wl7", "grpc", "project", "list_buckets"), "ffi", 0, "r")
    assert wl7["op"] == "list_buckets" and wl7["prefix"] == cfg.list_prefix


# --------------------------------------------------------------------------
# seed
# --------------------------------------------------------------------------


def test_fixture_plan_and_prefix_guard():
    cfg = _cfg(workers=2, list_items=3)
    plan = seed.fixture_plan(cfg)
    # Per bucket: main + small + 2 scale objects + 3 list items.
    assert len(plan) == 2 * (1 + 1 + 2 + 3)
    assert all(name.startswith(cfg.prefix) for _bucket, name, _size in plan)
    seed._guard(cfg, cfg.main_object)
    with pytest.raises(ValueError, match="outside prefix"):
        seed._guard(cfg, "someone-elses/object")


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


def _record(client: str, run_index: int, p50: float, mb_s: float, status: str = "ok"):
    return {
        "run_id": f"s-wl2-grpc-zonal-{client}-r{run_index:02d}",
        "cell": "wl2-grpc-zonal",
        "workload": "wl2",
        "api": "grpc",
        "bucket_type": "zonal",
        "op": "",
        "client": client,
        "run_index": run_index,
        "status": status,
        "latency_ms": {"p50": p50, "p90": p50 * 1.5, "p99": p50 * 2},
        "throughput_mb_s": mb_s,
        "ops_per_s": 10.0,
        "cpu_s": 1.0,
        "cpu_pct_of_host": 0.5,
        "peak_rss_bytes": 64 * MIB,
        "connections": {"requested_total": 1, "observed_max_total": 1, "parity_ok": True},
        "cloudpath": {"ok": True},
    }


def test_report_summaries_and_percentage_difference(tmp_path):
    records = [
        _record("native", 1, 100.0, 200.0),
        _record("native", 2, 120.0, 180.0),
        _record("ffi", 1, 50.0, 400.0),
        _record("ffi", 2, 70.0, 360.0),
        _record("ffi", 3, 9999.0, 1.0, status="error"),  # ignored
    ]
    summaries = report.compare(report.summarize(records))
    native = next(s for s in summaries if s["client"] == "native")
    ffi = next(s for s in summaries if s["client"] == "ffi")
    assert native["runs_ok"] == 2 and ffi["runs_ok"] == 2 and ffi["runs_total"] == 3
    assert native["metrics"]["latency_p50_ms"]["median"] == pytest.approx(110.0)
    assert ffi["metrics"]["latency_p50_ms"]["median"] == pytest.approx(60.0)
    assert ffi["pct_diff_vs_native"]["latency_p50_ms"] == pytest.approx(-45.4545, rel=1e-4)
    assert ffi["pct_diff_vs_native"]["throughput_mb_s"] == pytest.approx(100.0)
    assert "pct_diff_vs_native" not in native

    paths = report.write_summaries(records, str(tmp_path))
    text = open(paths["summary.md"]).read()
    assert "### wl2-grpc-zonal" in text
    assert "| Latency P50 (ms) | 110.00 | 60.00 | -45.5% |" in text
    rows = open(paths["runs.csv"]).read().strip().splitlines()
    assert len(rows) == 1 + len(records)


# --------------------------------------------------------------------------
# driver end to end with the fake client
# --------------------------------------------------------------------------


def test_run_once_count_mode_with_fake_client(tmp_path):
    cfg = _cfg(clients=["fake"], serial_passes=3, range_count=4)
    record = driver.run_once(
        cfg, driver.Cell("wl2", "grpc", "zonal"), "fake", 1, "sess", str(tmp_path)
    )
    assert record["status"] == "ok", record.get("error")
    assert record["workers"] == 1 and record["workers_ok"] == 1
    assert record["ops"] == 3
    assert record["bytes"] == 3 * 4 * cfg.range_size
    assert record["latency_ms"]["count"] == 3
    assert record["throughput_mb_s"] > 0
    assert record["t_start_utc"] < record["t_end_utc"]
    assert record["cloudpath"]["ok"] is True
    assert record["connections"]["requested_total"] == 1
    assert "_latencies_s" not in record
    samples = json.load(open(tmp_path / "samples" / f"{record['run_id']}.json"))
    assert len(samples["latencies_s"]) == 3


def test_run_once_short_timed_mode_with_fake_client(tmp_path):
    cfg = _cfg(clients=["fake"], range_count=4, short_duration_s=0.6, short_warmup_s=0.2)
    for workload in ("wl1", "wl2", "wl3"):
        record = driver.run_once(
            cfg, driver.Cell(workload, "grpc", "zonal"), "fake", 1, "sess", str(tmp_path)
        )
        assert record["status"] == "ok", record.get("error")
        assert record["timed"] is True and record["workers"] == 1
        assert record["ops"] > 0 and record["unmeasured_ops"] > 0
        assert record["window_s"] == pytest.approx(0.6, abs=0.01)
        # One process: throughput uses the busy time, not the window length.
        assert 0 < record["measured_s"] <= 0.6
        assert record["latency_ms"]["count"] == record["ops"]
        assert (record["t_end_ns"] - record["t_start_ns"]) / 1e9 == pytest.approx(0.6, abs=0.01)
        if workload != "wl1":
            assert record["bytes"] == record["ops"] * 4 * cfg.range_size


def test_run_once_wl4_warms_up_then_reads_a_fixed_count(tmp_path):
    cfg = _cfg(clients=["fake"], random_count=5, short_duration_s=0.6, short_warmup_s=0.3)
    record = driver.run_once(
        cfg, driver.Cell("wl4", "grpc", "zonal"), "fake", 1, "sess", str(tmp_path)
    )
    assert record["status"] == "ok", record.get("error")
    assert record["timed"] is False
    assert record["ops"] == 5 and record["latency_ms"]["count"] == 5
    assert record["unmeasured_ops"] > 0
    # The measured part excludes the warm-up.
    assert record["window_s"] < 0.3


def test_readers_and_native_clients_rotate_over_connections(monkeypatch):
    import asyncio

    from ffi_bench import backends, workloads

    class CountingReader:
        def __init__(self):
            self.reads = 0

        async def read(self, ranges):
            self.reads += 1
            return sum(length for _, length in ranges)

        async def close(self):
            return None

    class CountingBackend(backends.FakeBackend):
        def __init__(self):
            super().__init__(delay_s=0)
            self.readers = []

        async def open_reader(self, bucket, object_name):
            self.readers.append(CountingReader())
            return self.readers[-1]

    backend = CountingBackend()
    spec = {
        "api": "grpc",
        "grpc_connections": 4,
        "params": {"range_count": 8, "range_size": 16, "range_stride": 32, "passes": 3},
    }
    workload = workloads.SerialRangesWorkload(backend, spec)

    async def run():
        await workload.setup()
        return await workload.run(None)

    result = asyncio.run(run())
    assert result["ops"] == 3
    # One reader per connection, and the reads are spread evenly over them.
    assert len(backend.readers) == 4
    assert [reader.reads for reader in backend.readers] == [7, 7, 7, 7]

    native = backends.NativeBackend("p", grpc_connections=4)
    monkeypatch.setattr(native, "_grpc_at", lambda index: index)
    assert [native._next_grpc() for _ in range(6)] == [0, 1, 2, 3, 0, 1]
    assert native._grpc() == 0


def test_readers_end_up_on_distinct_connections(monkeypatch):
    """A client that places streams at random still gets one reader per connection."""
    import asyncio

    from ffi_bench import backends, workloads

    placements = [0, 0, 1, 0, 2, 2, 3]  # connection picked for each open, in order
    counters = {(5000 + i, "142.250.1.207"): 6000 for i in range(4)}

    class PlacedReader:
        def __init__(self, connection):
            self.connection = connection
            self.closed = False

        async def read(self, ranges):
            got = sum(length for _, length in ranges)
            counters[(5000 + self.connection, "142.250.1.207")] += got
            return got

        async def close(self):
            self.closed = True

    class RandomPlacementBackend(backends.FakeBackend):
        def __init__(self):
            super().__init__(delay_s=0)
            self.readers = []

        async def open_reader(self, bucket, object_name):
            self.readers.append(PlacedReader(placements[len(self.readers)]))
            return self.readers[-1]

    monkeypatch.setattr(workloads, "_own_connection_bytes", lambda: dict(counters))
    backend = RandomPlacementBackend()
    workload = workloads.ScaleReadWorkload(backend, {"api": "grpc", "grpc_connections": 4})
    asyncio.run(workload._open_reader())

    kept = [reader for reader in backend.readers if not reader.closed]
    assert sorted(reader.connection for reader in kept) == [0, 1, 2, 3]
    assert workload.reader_spread == {
        "readers": 4,
        "opens": 7,
        "placed_on_distinct_connections": 4,
    }
    # The three readers that shared a connection were closed.
    assert [reader.connection for reader in backend.readers if reader.closed] == [0, 0, 2]

    # Counters that do not single out one connection: keep readers as they come.
    assert workloads._busiest_connection({}, {}, 1000) is None
    both = {(1, "a"): 5000, (2, "a"): 5000}
    assert workloads._busiest_connection({}, both, 4096) is None
    assert workloads._busiest_connection({(1, "a"): 4000}, both, 4096) == (2, "a")


def test_run_once_duration_mode_uses_separate_processes(tmp_path):
    cfg = _cfg(clients=["fake"], workers=2, duration_s=1.0, warmup_s=0.2)
    record = driver.run_once(
        cfg, driver.Cell("wl5", "grpc", "zonal"), "fake", 1, "sess", str(tmp_path)
    )
    assert record["status"] == "ok", record.get("error")
    assert record["workers"] == 2 and record["workers_ok"] == 2
    assert record["ops"] > 0
    assert record["measured_s"] == 1.0
    assert record["bytes"] == record["ops"] * cfg.scale_range_size
    assert record["connections"]["requested_total"] == 2
    # Whole-host CPU and memory are sampled during the window.
    assert record["host"]["samples"] >= 1
    assert record["host"]["memory_used_pct_peak"] > 0
    # The measured window excludes the warm-up.
    assert (record["t_end_ns"] - record["t_start_ns"]) / 1e9 == pytest.approx(1.0, abs=0.01)


def test_driver_main_writes_ten_records_and_summaries(tmp_path):
    code = driver.main(
        [
            "--clients", "fake",
            "--workloads", "wl1,wl7",
            "--runs", "2",
            "--project", "p",
            "--regional-bucket", "rb",
            "--zonal-bucket", "zb",
            "--output-dir", str(tmp_path),
            "--cooldown-s", "0",
            "--open-count", "3",
            "--list-calls", "3",
            "--session", "unit",
        ]
    )
    assert code == 0
    records = driver.load_records(str(tmp_path / "runs.jsonl"))
    # wl1 has 2 cells and wl7 has 3 cells; 1 client; 2 runs each.
    assert len(records) == 10
    assert {r["status"] for r in records} == {"ok"}
    assert len({r["run_id"] for r in records}) == 10
    for name in ("runs.csv", "summary.json", "summary.csv", "summary.md", "config.json"):
        assert (tmp_path / name).exists()


def test_driver_resume_skips_completed_runs(tmp_path):
    argv = [
        "--clients", "fake", "--workloads", "wl1", "--runs", "1",
        "--project", "p", "--regional-bucket", "rb", "--zonal-bucket", "zb",
        "--output-dir", str(tmp_path), "--cooldown-s", "0", "--open-count", "2",
        "--session", "unit",
    ]
    assert driver.main(argv) == 0
    assert driver.main(argv + ["--resume"]) == 0
    assert len(driver.load_records(str(tmp_path / "runs.jsonl"))) == 2


def test_dry_run_needs_no_environment(capsys):
    assert driver.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "19 cells x 2 clients x 10 runs = 380 runs" in out


def test_worker_refuses_directpath_environment(monkeypatch, capsys):
    from ffi_bench import worker

    monkeypatch.setenv("GRPC_XDS_BOOTSTRAP", "/tmp/bootstrap.json")
    code = worker.main([json.dumps({"workload": "wl1", "client": "fake"})])
    assert code == 1
    out = capsys.readouterr().out
    assert out.startswith("RESULT ")
    assert "refusing to run" in json.loads(out[len("RESULT ") :])["error"]
