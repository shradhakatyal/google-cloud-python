# FFI Benchmark Harness

This harness compares the native Python GCS SDK with the PyO3 (FFI) client on
seven workloads. It runs over Cloudpath only and logs the real TCP connection
count for every run.

## Scope

| Workload | What one sample is | gRPC Regional | gRPC Zonal | JSON Regional |
| --- | --- | --- | --- | --- |
| WL1 Open | One `BidiReadObject` open, until metadata arrives | Yes | Yes | N/A |
| WL2 Read50x2x4 Serial | One pass: 50 ranges of 2 MiB, 4 MiB stride, one after another | Yes | Yes | Yes |
| WL3 Read50x2x4 Concurrent | One pass: the same 50 ranges, all at once | Yes | Yes | Yes |
| WL4 Random8K | One 8 KiB range at a seeded random offset | Yes | Yes | Yes |
| WL5 Scale Read | One 16 MiB read at a random offset | Yes | Yes | Yes |
| WL6 Scale Write | One 200 MiB object write | N/A | Yes | Yes |
| WL7 Control Plane | One `ListObjects` or `ListBuckets` call for 100 items | Yes | Yes | N/A |

`ListBuckets` is project-scoped, so it runs once and has no bucket type. The
matrix has 19 cells. With 2 clients and 10 runs, a full session is 380 runs.

Sizes are binary (MiB). Throughput is reported in decimal MB/s.

## Setup

Run these steps from `packages/google-cloud-storage-rust`.

```bash
# 1. Build the extension and install the test tools.
python -m venv .venv            # or: virtualenv .venv
.venv/bin/pip install "maturin>=1.7,<2.0" pytest psutil "../google-cloud-storage[grpc]"
VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release

# 2. Point the harness at your project and buckets. There are no defaults.
export FFI_BENCH_PROJECT=<project-id>
export FFI_BENCH_REGIONAL_BUCKET=<standard-regional-bucket>
export FFI_BENCH_ZONAL_BUCKET=<zonal-bucket>

# 3. Create the fixture objects once.
cd benchmarks
../.venv/bin/python -m ffi_bench.seed --check
../.venv/bin/python -m ffi_bench.seed --create
```

The VM and both buckets must be in the same region and zone.

`seed --create` writes these objects into each bucket, under `ffi-bench/fixtures/`:

| Object | Count | Size | Used by |
| --- | --- | --- | --- |
| `read-main` | 1 | 200 MiB | WL1, WL2, WL3 |
| `read-small` | 1 | 100 MiB | WL4 |
| `scale/wNNN` | 48 | 200 MiB each | WL5 |
| `list/item-NNNN` | 100 | 1 KiB each | WL7 |

`ListBuckets` needs at least 100 buckets in the project, and the caller needs
`storage.buckets.list` on the project. `seed --check` reports the count. Without
that permission, skip the cell with `--skip-cells wl7-list_buckets-grpc-project`.

## Running

```bash
cd benchmarks

# Print the matrix without touching the network.
../.venv/bin/python -m ffi_bench.driver --dry-run

# Full session: 19 cells, 2 clients, 10 runs.
../.venv/bin/python -m ffi_bench.driver --session full-01

# One workload, fewer runs.
../.venv/bin/python -m ffi_bench.driver --workloads wl2 --runs 3

# Leave out cells that cannot run. Patterns are globs on the cell label.
# This one skips the five gRPC read cells on the Standard Regional bucket.
../.venv/bin/python -m ffi_bench.driver --skip-cells 'wl[1-5]-grpc-regional'

# Run every cell once before starting the next run index. The first pass
# gives an early result for every cell, so a bad setup shows up quickly.
../.venv/bin/python -m ffi_bench.driver --session full-01 --order pass

# Timed mode for the single-process workloads, with 4 gRPC connections per
# process on both clients. WL1, WL2, WL3 and WL7 run for 45 s after a 15 s
# warm-up. WL4 keeps its 2,000 reads and gains the warm-up. WL5 and WL6 run
# for 180 s after a 15 s warm-up.
../.venv/bin/python -m ffi_bench.driver --session timed-01 --order pass \
  --runs 5 --short-duration-s 45 --short-warmup-s 15 \
  --duration-s 180 --warmup-s 15 --grpc-connections 4

# Continue a session after an interruption.
../.venv/bin/python -m ffi_bench.driver --session full-01 --resume

# Rebuild the summaries from an existing runs.jsonl.
../.venv/bin/python -m ffi_bench.report ~/ffi-bench-results/full-01
```

Every flag has an environment variable: `--runs` is `FFI_BENCH_RUNS`. Flags win
over environment variables. `--help` lists all of them.

## Measurement

- **Latency.** `time.perf_counter` around one awaited SDK call, or around one
  pass for WL2 and WL3. P50, P90 and P99 use linear interpolation.
- **Throughput.** Bytes divided by measured time. For WL1 to WL4 and WL7 the
  measured time is the sum of the timed sections. For WL5 and WL6 it is the
  window length.
- **Count mode and timed mode.** By default WL1 to WL4 and WL7 run a fixed
  number of operations. With `--short-duration-s`, WL1, WL2, WL3 and WL7 repeat
  their operation for that many seconds, after `--short-warmup-s` seconds of
  unmeasured operations. Only operations that start after the warm-up and
  finish before the end are counted. WL4 always runs `--random-count` reads;
  `--short-warmup-s` adds unmeasured reads at other offsets before them.
- **Scale runs.** WL5 and WL6 start 48 worker processes with one coroutine
  each. Only operations that start after the warm-up and finish before the end
  are counted.
- **Process CPU and memory.** Each worker reports its CPU seconds and peak RSS.
  These supplement the Cloud Monitoring metrics, which have about one minute of
  resolution. Use `t_start_utc` and `t_end_utc` to query Cloud Monitoring.
- **Host CPU and memory.** The driver samples whole-host CPU utilization and
  memory use once per second during the measured window (`host` in the run
  record). These are the same quantities as the Cloud Monitoring metrics
  `compute.googleapis.com/instance/cpu/utilization` and
  `agent.googleapis.com/memory/percent_used`, measured on the VM. Use them when
  the Monitoring API or Ops Agent is not available.
- **Fresh process per run.** The Rust clients and the Tokio runtime are
  process-wide and fixed by the first call, so every run starts new workers.
- **Order.** Native and FFI alternate, and the order flips on every run index.

## Connection Parity

Parity is by construction, then checked by measurement.

| Client | Path | Setting |
| --- | --- | --- |
| Native | gRPC | N `AsyncGrpcClient` objects per process. Each is one `grpc.aio` channel. |
| FFI | gRPC | `subchannel_count=N` and `stream_count=1` per process |
| Native | JSON | `HTTPAdapter(pool_maxsize=M)`, where M is the in-flight request count |
| FFI | JSON | The Rust SDK manages its pool. There is no knob. |

N is `--grpc-connections` (default 1). A scale run with 48 processes requests
48 x N connections on both sides: 48 by default, 192 with N = 4.

The native SDK has no channel pool, so the harness holds N clients and uses
them in turn. To load every connection on both clients in the same way, a read
workload opens N readers (one `BidiReadObject` stream each) and rotates its
reads over them.

A reader is a long-lived stream, and the client decides which connection
carries it. The native adapter gives each new stream the next client. The Rust
SDK balances over its subchannels with `tower` power-of-two-choices, and every
subchannel reports the same load, so it places a new stream at random. N opens
would then often leave a connection without a reader. The setup therefore reads
256 KiB on each new reader and looks at the socket byte counters to see which
connection carried it. A reader that shares a connection with an earlier one is
closed and the open is repeated, until every connection has exactly one reader.
Both clients run the same steps, outside the measured window. The record keeps
`reader_opens_max` and `readers_placed_min`.

Opens (WL1) and writes (WL6) start one stream per operation. Over a run they
use every connection on both clients: in strict rotation on the native client,
at random on the FFI client.

`--grpc-connections` applies to the gRPC data cells only. JSON cells and the
list calls (WL7) keep one connection per process on both clients, because the
FFI binding has no setting to open more for them.

A probe in the driver samples each worker's established TCP sockets to port 443
every 0.25 seconds. The record stores the requested count, the observed maximum,
and `parity_ok`.

The probe also reads the kernel byte counters of every connection with `ss`,
about every 2 seconds. `active_total` is the number of connections that carried
workload data: at least 64 KiB, and at least 5% of the busiest connection in
the same process. `all_active` is true when it equals the requested count. An
open but idle connection therefore shows up as a difference between
`observed_max_total` and `active_total`. Both fields are empty when `ss` is not
installed.

WL3 JSON is the known exception. The native client needs one HTTP/1.1
connection per concurrent range. The FFI client may multiplex them. The record
keeps both observed counts so the difference is visible.

## Cloudpath Check

- Both gRPC clients are built with `attempt_direct_path=False`. No flag turns
  DirectPath on.
- A worker refuses to start when `GRPC_XDS_BOOTSTRAP`,
  `GRPC_XDS_BOOTSTRAP_CONFIG`, `GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS` or
  `GRPC_EXPERIMENTAL_GOOGLE_C2P_RESOLVER` is set.
- The probe records every remote address. A run fails with status
  `failed_cloudpath` if any address is in `34.126.0.0/18` or
  `2001:4860:8040::/42`.

This check is meaningful only on a Compute Engine VM, where DirectPath is
possible at all.

## Output

Results go to `~/ffi-bench-results/<session>/` unless `--output-dir` is set.
They contain bucket names, so keep them out of the repository.

| File | Content |
| --- | --- |
| `runs.jsonl` | One JSON record per run. Source of truth. |
| `runs.csv` | The individual run log, one row per run. |
| `summary.json`, `summary.csv` | n, median, mean, stdev, min and max per cell and client |
| `summary.md` | One table per cell: Native, FFI (PyO3), `% Diff vs Native` |
| `samples/<run_id>.json` | Raw latencies of one run, in seconds |
| `logs/<run_id>-wNNN.err` | Worker stderr |
| `config.json` | The configuration of the session |

Main fields of a run record:

| Field | Meaning |
| --- | --- |
| `cell`, `client`, `run_index`, `status` | Identity and outcome |
| `t_start_utc`, `t_end_utc` | Measured window, for Cloud Monitoring queries |
| `latency_ms` | `count`, `min`, `mean`, `p50`, `p90`, `p99`, `max` |
| `throughput_mb_s`, `ops_per_s` | Throughput |
| `cpu_s`, `cpu_pct_of_host`, `peak_rss_bytes` | Summed over the worker processes |
| `connections` | `requested_total`, `observed_max_total`, `parity_ok`, `active_total`, `all_active` |
| `timed`, `window_s` | Whether the run used a time window, and the measured window length |
| `cloudpath` | `remote_ips`, `directpath_ips`, `ok` |
| `tokio_threads_per_process`, `backend.effective` | FFI runtime settings actually in effect |
| `versions`, `harness_git_sha` | Library versions and harness commit |

## Cleanup

WL6 deletes the objects it wrote after every run, outside the measured window,
and records the result in `cleanup`. Deletes are limited to names under the
configured prefix.

```bash
# Remove the fixtures when the benchmark is finished.
../.venv/bin/python -m ffi_bench.seed --delete
```

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

The tests need no network. A `fake` client drives the full driver path,
including the 2-process duration mode and the timed single-process mode.

## Known Limits

- `BidiReadObject` on a Standard Regional bucket needs an allowlist. Without
  it the five gRPC Regional read cells fail with `PERMISSION_DENIED`. Use
  `--skip-cells 'wl[1-5]-grpc-regional'` to leave them out.
- WL6 JSON uses each SDK's default upload path. The upload mode can differ
  between the two SDKs. The run record names the call used.
- The peak RSS of a worker covers its whole lifetime, including setup.
- The last operation of a scale run can finish slightly after the window ends.
  That operation is not counted, but its CPU time is.
