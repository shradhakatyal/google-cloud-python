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

"""Tests for the binding additions: client_config, list_buckets, stream_count.

None of them touch the network.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys

import pytest

from google.cloud.storage_rust import (
    AsyncGrpcClient,
    BucketMetadata,
    _rust_core,
    rust_client_config,
)


def test_client_config_reports_an_uninitialized_process():
    config = rust_client_config()
    assert set(config) == {
        "worker_threads",
        "storage_initialized",
        "control_initialized",
        "storage_endpoint",
        "storage_subchannel_count",
        "control_endpoint",
    }
    # No test in this file performs live I/O, so no client has been built.
    assert config["storage_initialized"] is False
    assert config["control_initialized"] is False
    assert config["storage_subchannel_count"] is None


def _worker_threads_in_fresh_process(env_value):
    env = os.environ.copy()
    env.pop("GCS_RUST_WORKER_THREADS", None)
    if env_value is not None:
        env["GCS_RUST_WORKER_THREADS"] = env_value
    code = (
        "import json; from google.cloud.storage_rust import rust_client_config; "
        "print(json.dumps(rust_client_config()))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)["worker_threads"]


def test_worker_thread_count_defaults_to_four():
    assert _worker_threads_in_fresh_process(None) == 4


def test_worker_thread_count_follows_the_environment():
    assert _worker_threads_in_fresh_process("7") == 7


def test_invalid_worker_thread_value_falls_back_to_default():
    assert _worker_threads_in_fresh_process("0") == 4
    assert _worker_threads_in_fresh_process("many") == 4


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_list_buckets_simulated(backend):
    async def call():
        # The native client builds a grpc.aio channel, which needs a running loop.
        client = AsyncGrpcClient(backend=backend, attempt_direct_path=False)
        return await client.list_buckets(
            "my-project", prefix="p-", max_results=100, simulated_count=250
        )

    buckets = asyncio.run(call())
    assert len(buckets) == 100
    assert all(isinstance(bucket, BucketMetadata) for bucket in buckets)
    assert buckets[0].bucket_id == "p-bucket-000000"
    assert buckets[0].name == "projects/_/buckets/p-bucket-000000"
    assert buckets[0].project == "projects/my-project"
    assert buckets[99].bucket_id == "p-bucket-000099"


def test_list_buckets_simulated_matches_across_backends():
    async def both():
        rust = await AsyncGrpcClient(backend="rust").list_buckets(
            "projects/demo", max_results=5, simulated_count=5
        )
        python = await AsyncGrpcClient(backend="python", attempt_direct_path=False).list_buckets(
            "projects/demo", max_results=5, simulated_count=5
        )
        return rust, python

    rust, python = asyncio.run(both())
    assert rust == python


def test_stream_count_is_optional_and_stored():
    assert AsyncGrpcClient(backend="rust").stream_count is None
    client = AsyncGrpcClient(backend="rust", subchannel_count=1, stream_count=1)
    assert client.subchannel_count == 1
    assert client.stream_count == 1


def test_binding_signatures_expose_the_new_arguments():
    assert "stream_count" in _rust_core.RustMultiRangeDownloader.open.__text_signature__
    assert "subchannel_count" in _rust_core.json_read_ranges_bytes.__text_signature__
    assert "subchannel_count" in _rust_core.json_write_object.__text_signature__
    assert "max_results" in _rust_core.list_buckets_async.__text_signature__
