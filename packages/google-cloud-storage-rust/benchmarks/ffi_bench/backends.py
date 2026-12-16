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

"""Client adapters: one interface over the native SDK and the PyO3 (FFI) client.

Each adapter exposes the same small set of coroutines, so a workload runner
never branches on the client. Two rules are enforced here and nowhere else:

* **Cloudpath only.** Every gRPC client is built with
  ``attempt_direct_path=False``. There is no switch to turn DirectPath on.
* **The same connection count on both clients.** A process holds
  ``grpc_connections`` gRPC data connections (1 by default). The native SDK has
  no channel pool, so the native adapter creates that many
  ``AsyncGrpcClient`` objects and uses them in turn. The FFI client is built
  with ``subchannel_count=grpc_connections`` and ``stream_count=1``. The native
  JSON client gets an ``HTTPAdapter`` pool of exactly ``json_concurrency``
  connections.

The native adapter calls the public ``google.cloud.storage`` API directly. It
does not go through ``google.cloud.storage_rust`` with ``backend="python"``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib.metadata
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

Range = Tuple[int, int]


def _version(dist: str) -> Optional[str]:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def library_versions() -> Dict[str, Optional[str]]:
    """Versions of the libraries that affect the measurement."""
    return {
        "python": sys.version.split()[0],
        "google-cloud-storage": _version("google-cloud-storage"),
        "google-cloud-storage-rust": _version("google-cloud-storage-rust"),
        "google-api-core": _version("google-api-core"),
        "google-auth": _version("google-auth"),
        "grpcio": _version("grpcio"),
        "requests": _version("requests"),
        "urllib3": _version("urllib3"),
        "protobuf": _version("protobuf"),
    }


class _ReusedBuffer:
    """Writable sink that copies each chunk into a reused ``bytearray``.

    The native multi-range downloader writes into a caller-supplied buffer.
    Reusing one avoids ``BytesIO`` growth and allocation churn in the baseline.
    """

    def __init__(self, capacity: int):
        self._view = memoryview(bytearray(capacity))
        self.size = 0

    def reset(self) -> "_ReusedBuffer":
        self.size = 0
        return self

    def write(self, data: Any) -> int:
        src = memoryview(data)
        if src.format != "B" or src.ndim != 1:
            src = src.cast("B")
        end = self.size + src.nbytes
        if end > len(self._view):
            raise ValueError(f"received {end} bytes for a {len(self._view)}-byte range")
        self._view[self.size : end] = src
        self.size = end
        return src.nbytes


class Backend:
    """Interface implemented by every client adapter."""

    name = "base"

    async def open_reader(self, bucket: str, object_name: str) -> Any:
        raise NotImplementedError

    async def json_read(self, bucket: str, object_name: str, ranges: Sequence[Range]) -> int:
        """Read ``ranges`` concurrently over HTTP/JSON; return total bytes."""
        raise NotImplementedError

    async def grpc_write(self, bucket: str, object_name: str, size: int, chunk: bytes) -> int:
        """Write a ``size``-byte object over BidiWriteObject in ``chunk`` appends."""
        raise NotImplementedError

    async def json_write(self, bucket: str, object_name: str, data: bytes) -> int:
        raise NotImplementedError

    async def list_objects(self, bucket: str, prefix: str, limit: int) -> int:
        raise NotImplementedError

    async def list_buckets(self, project: str, limit: int) -> int:
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:
        return {"client": self.name}

    async def close(self) -> None:
        return None


# --------------------------------------------------------------------------
# Native Python SDK
# --------------------------------------------------------------------------


class _NativeReader:
    def __init__(self, mrd: Any):
        self._mrd = mrd
        self._buffers: Dict[Tuple[int, int], _ReusedBuffer] = {}

    def _buffer(self, index: int, length: int) -> _ReusedBuffer:
        key = (index, length)
        buf = self._buffers.get(key)
        if buf is None:
            buf = self._buffers[key] = _ReusedBuffer(length)
        return buf.reset()

    async def read(self, ranges: Sequence[Range]) -> int:
        bufs = [self._buffer(i, length) for i, (_, length) in enumerate(ranges)]
        await self._mrd.download_ranges(
            [(offset, length, buf) for (offset, length), buf in zip(ranges, bufs)]
        )
        return sum(buf.size for buf in bufs)

    async def close(self) -> None:
        await self._mrd.close()


class NativeBackend(Backend):
    """Pure-Python SDK: ``grpc.aio`` for gRPC, ``requests`` for JSON."""

    name = "native"

    def __init__(self, project: str, json_concurrency: int = 1, grpc_connections: int = 1):
        self._project = project
        self._json_concurrency = max(1, json_concurrency)
        # One AsyncGrpcClient is one grpc.aio channel, which is one TCP
        # connection. The SDK has no channel pool, so more connections means
        # more clients. They are created on first use.
        self._grpc_connections = max(1, grpc_connections)
        self._grpc_clients: List[Any] = []
        self._grpc_index = 0
        self._json_client: Any = None
        self._blobs: Dict[Tuple[str, str], Any] = {}
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = None

    # -- clients -----------------------------------------------------------

    def _grpc_at(self, index: int) -> Any:
        from google.cloud.storage.asyncio.async_grpc_client import AsyncGrpcClient

        while len(self._grpc_clients) <= index:
            # Cloudpath only: never let the SDK pick the google-c2p resolver.
            self._grpc_clients.append(AsyncGrpcClient(attempt_direct_path=False))
        return self._grpc_clients[index]

    def _grpc(self) -> Any:
        """The first client. List calls use it, so they stay on one connection."""
        return self._grpc_at(0)

    def _next_grpc(self) -> Any:
        """The next client in turn. Opens and writes spread over all connections."""
        client = self._grpc_at(self._grpc_index % self._grpc_connections)
        self._grpc_index += 1
        return client

    def _json(self) -> Any:
        if self._json_client is None:
            import requests.adapters
            from google.cloud import storage

            client = storage.Client(project=self._project)
            adapter = requests.adapters.HTTPAdapter(
                pool_connections=1,
                pool_maxsize=self._json_concurrency,
                pool_block=True,
            )
            client._http.mount("https://", adapter)
            self._json_client = client
        return self._json_client

    def _blob(self, bucket: str, object_name: str) -> Any:
        key = (bucket, object_name)
        blob = self._blobs.get(key)
        if blob is None:
            blob = self._blobs[key] = self._json().bucket(bucket).blob(object_name)
        return blob

    # -- data plane --------------------------------------------------------

    async def open_reader(self, bucket: str, object_name: str) -> _NativeReader:
        from google.cloud.storage.asyncio.async_multi_range_downloader import (
            AsyncMultiRangeDownloader,
        )

        mrd = await AsyncMultiRangeDownloader.create_mrd(self._next_grpc(), bucket, object_name)
        return _NativeReader(mrd)

    def _json_read_one(self, bucket: str, object_name: str, spec: Range) -> int:
        offset, length = spec
        data = self._blob(bucket, object_name).download_as_bytes(
            start=offset, end=offset + length - 1
        )
        return len(data)

    async def json_read(self, bucket: str, object_name: str, ranges: Sequence[Range]) -> int:
        if len(ranges) == 1:
            # A single blocking call on the event loop thread: no executor hop
            # inside the timed section.
            return self._json_read_one(bucket, object_name, ranges[0])
        if len(ranges) > self._json_concurrency:
            raise ValueError(
                f"{len(ranges)} concurrent ranges need json_concurrency >= {len(ranges)}"
            )
        if self._pool is None:
            self._pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=self._json_concurrency
            )
        loop = asyncio.get_running_loop()
        sizes = await asyncio.gather(
            *(
                loop.run_in_executor(self._pool, self._json_read_one, bucket, object_name, r)
                for r in ranges
            )
        )
        return sum(sizes)

    async def grpc_write(self, bucket: str, object_name: str, size: int, chunk: bytes) -> int:
        from google.cloud.storage.asyncio.async_appendable_object_writer import (
            AsyncAppendableObjectWriter,
        )

        writer = AsyncAppendableObjectWriter(self._next_grpc(), bucket, object_name)
        await writer.open()
        remaining = size
        while remaining > 0:
            data = chunk if remaining >= len(chunk) else chunk[:remaining]
            await writer.append(data)
            remaining -= len(data)
        await writer.close(finalize_on_close=True)
        return size

    async def json_write(self, bucket: str, object_name: str, data: bytes) -> int:
        self._blob(bucket, object_name).upload_from_string(
            data, content_type="application/octet-stream"
        )
        return len(data)

    # -- control plane -----------------------------------------------------

    async def list_objects(self, bucket: str, prefix: str, limit: int) -> int:
        from google.cloud import _storage_v2 as storage_v2

        request = storage_v2.ListObjectsRequest(
            parent=f"projects/_/buckets/{bucket}", prefix=prefix, page_size=limit
        )
        pager = await self._grpc().grpc_client.list_objects(request=request)
        count = 0
        async for page in pager.pages:
            count += len(page.objects)
            if count >= limit:
                break
        return min(count, limit)

    async def list_buckets(self, project: str, limit: int) -> int:
        from google.cloud import _storage_v2 as storage_v2

        request = storage_v2.ListBucketsRequest(parent=f"projects/{project}", page_size=limit)
        pager = await self._grpc().grpc_client.list_buckets(request=request)
        count = 0
        async for page in pager.pages:
            count += len(page.buckets)
            if count >= limit:
                break
        return min(count, limit)

    # -- lifecycle ---------------------------------------------------------

    def describe(self) -> Dict[str, Any]:
        return {
            "client": self.name,
            "attempt_direct_path": False,
            "grpc_connections": self._grpc_connections,
            "grpc_clients_created": len(self._grpc_clients),
            "json_pool_maxsize": self._json_concurrency,
            "json_upload": "blob.upload_from_string (SDK default: resumable above 8 MiB)",
        }

    async def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)


# --------------------------------------------------------------------------
# PyO3 (FFI) client
# --------------------------------------------------------------------------


class _FfiReader:
    def __init__(self, mrd: Any):
        self._mrd = mrd

    async def read(self, ranges: Sequence[Range]) -> int:
        chunks = await self._mrd.download_ranges_bytes(list(ranges))
        return sum(len(chunk) for chunk in chunks)

    async def close(self) -> None:
        await self._mrd.close()


class FfiBackend(Backend):
    """Rust core through PyO3: ``tonic`` for gRPC, ``reqwest`` for JSON."""

    name = "ffi"

    def __init__(self, project: str, subchannel_count: int = 1, stream_count: int = 1):
        self._project = project
        self._subchannel_count = subchannel_count
        self._stream_count = stream_count
        self._client: Any = None

    def _ffi(self) -> Any:
        if self._client is None:
            from google.cloud.storage_rust import AsyncGrpcClient

            self._client = AsyncGrpcClient(
                backend="rust",
                attempt_direct_path=False,
                subchannel_count=self._subchannel_count,
                stream_count=self._stream_count,
            )
        return self._client

    async def open_reader(self, bucket: str, object_name: str) -> _FfiReader:
        from google.cloud.storage_rust import AsyncMultiRangeDownloader

        mrd = await AsyncMultiRangeDownloader.create_mrd(self._ffi(), bucket, object_name)
        return _FfiReader(mrd)

    async def json_read(self, bucket: str, object_name: str, ranges: Sequence[Range]) -> int:
        chunks = await self._ffi().json_read_ranges(bucket, object_name, list(ranges))
        return sum(len(chunk) for chunk in chunks)

    async def grpc_write(self, bucket: str, object_name: str, size: int, chunk: bytes) -> int:
        from google.cloud.storage_rust import AsyncAppendableObjectWriter

        writer = AsyncAppendableObjectWriter(self._ffi(), bucket, object_name)
        await writer.open()
        remaining = size
        while remaining > 0:
            data = chunk if remaining >= len(chunk) else chunk[:remaining]
            await writer.append(data)
            remaining -= len(data)
        await writer.close(finalize_on_close=True)
        return size

    async def json_write(self, bucket: str, object_name: str, data: bytes) -> int:
        await self._ffi().json_write_object(bucket, object_name, data)
        return len(data)

    async def list_objects(self, bucket: str, prefix: str, limit: int) -> int:
        objects, _prefixes = await self._ffi().list_objects(
            bucket, prefix=prefix, max_results=limit
        )
        return len(objects)

    async def list_buckets(self, project: str, limit: int) -> int:
        buckets = await self._ffi().list_buckets(project, max_results=limit)
        return len(buckets)

    def describe(self) -> Dict[str, Any]:
        from google.cloud.storage_rust import rust_client_config

        return {
            "client": self.name,
            "attempt_direct_path": False,
            "requested_subchannel_count": self._subchannel_count,
            "requested_stream_count": self._stream_count,
            "effective": rust_client_config(),
            "json_upload": "Storage::write_object send_unbuffered (SDK default)",
        }


# --------------------------------------------------------------------------
# Fake client (tests only)
# --------------------------------------------------------------------------


class _FakeReader:
    def __init__(self, delay_s: float):
        self._delay_s = delay_s

    async def read(self, ranges: Sequence[Range]) -> int:
        await asyncio.sleep(self._delay_s)
        return sum(length for _, length in ranges)

    async def close(self) -> None:
        return None


class FakeBackend(Backend):
    """No-network client so the driver can be tested end to end."""

    name = "fake"

    def __init__(self, delay_s: float = 0.001):
        self._delay_s = delay_s

    async def open_reader(self, bucket: str, object_name: str) -> _FakeReader:
        await asyncio.sleep(self._delay_s)
        return _FakeReader(self._delay_s)

    async def json_read(self, bucket: str, object_name: str, ranges: Sequence[Range]) -> int:
        await asyncio.sleep(self._delay_s)
        return sum(length for _, length in ranges)

    async def grpc_write(self, bucket: str, object_name: str, size: int, chunk: bytes) -> int:
        await asyncio.sleep(self._delay_s)
        return size

    async def json_write(self, bucket: str, object_name: str, data: bytes) -> int:
        await asyncio.sleep(self._delay_s)
        return len(data)

    async def list_objects(self, bucket: str, prefix: str, limit: int) -> int:
        await asyncio.sleep(self._delay_s)
        return limit

    async def list_buckets(self, project: str, limit: int) -> int:
        await asyncio.sleep(self._delay_s)
        return limit


def make_backend(
    client: str, project: str, json_concurrency: int = 1, grpc_connections: int = 1
) -> Backend:
    """Build the adapter for ``client`` (``native``, ``ffi`` or ``fake``).

    ``grpc_connections`` is the number of gRPC data connections one process
    holds. Both clients get the same number: the native adapter creates that
    many clients, and the FFI adapter sets that many subchannels. Each reader
    is one stream (``stream_count=1``), and the workload opens one reader per
    connection.
    """
    if client == "native":
        return NativeBackend(
            project, json_concurrency=json_concurrency, grpc_connections=grpc_connections
        )
    if client == "ffi":
        return FfiBackend(project, subchannel_count=max(1, grpc_connections), stream_count=1)
    if client == "fake":
        return FakeBackend()
    raise ValueError(f"unknown client: {client!r}")
