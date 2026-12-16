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

"""Fixture creation, fixture checks, and prefix-scoped cleanup.

Nothing here is implicit. Fixtures are created only by ``--create`` and removed
only by ``--delete``. Every delete is limited to names under ``Config.prefix``.

Usage::

    python -m ffi_bench.seed --check
    python -m ffi_bench.seed --create
    python -m ffi_bench.seed --delete

All calls use the native SDK with ``attempt_direct_path=False``.
"""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import config as config_lib
from .config import Config

LIST_ITEM_SIZE = 1024
_CHUNK = 16 * config_lib.MIB


def fixture_plan(cfg: Config) -> List[Tuple[str, str, int]]:
    """Return ``(bucket_type, object_name, size)`` for every fixture object."""
    plan: List[Tuple[str, str, int]] = []
    for bucket_type in ("regional", "zonal"):
        plan.append((bucket_type, cfg.main_object, cfg.object_size))
        plan.append((bucket_type, cfg.small_object, cfg.small_object_size))
        for i in range(cfg.workers):
            plan.append((bucket_type, cfg.scale_object(i), cfg.object_size))
        for i in range(cfg.list_items):
            plan.append((bucket_type, cfg.list_object(i), LIST_ITEM_SIZE))
    return plan


def _grpc_client() -> Any:
    from google.cloud.storage.asyncio.async_grpc_client import AsyncGrpcClient

    return AsyncGrpcClient(attempt_direct_path=False)


def _guard(cfg: Config, name: str) -> None:
    if not cfg.prefix or not name.startswith(cfg.prefix):
        raise ValueError(f"refusing to touch {name!r}: outside prefix {cfg.prefix!r}")


async def list_objects(client: Any, bucket: str, prefix: str) -> Dict[str, int]:
    """Return ``{name: size}`` for every object under ``prefix``."""
    from google.cloud import _storage_v2 as storage_v2

    request = storage_v2.ListObjectsRequest(
        parent=f"projects/_/buckets/{bucket}", prefix=prefix, page_size=1000
    )
    found: Dict[str, int] = {}
    pager = await client.grpc_client.list_objects(request=request)
    async for page in pager.pages:
        for obj in page.objects:
            found[obj.name] = int(obj.size)
    return found


async def count_buckets(client: Any, project: str, limit: int) -> int:
    """Return how many buckets the project has, up to ``limit``."""
    from google.cloud import _storage_v2 as storage_v2

    request = storage_v2.ListBucketsRequest(parent=f"projects/{project}", page_size=limit)
    pager = await client.grpc_client.list_buckets(request=request)
    count = 0
    async for page in pager.pages:
        count += len(page.buckets)
        if count >= limit:
            break
    return min(count, limit)


async def delete_names(
    cfg: Config, client: Any, bucket: str, names: Iterable[str], parallelism: int = 32
) -> List[str]:
    """Delete ``names``; return the ones that could not be deleted."""
    from google.api_core import exceptions as api_exceptions

    semaphore = asyncio.Semaphore(parallelism)

    async def one(name: str) -> Optional[str]:
        _guard(cfg, name)
        async with semaphore:
            try:
                await client.delete_object(bucket, name)
            except api_exceptions.NotFound:
                pass
            except Exception:  # noqa: BLE001 - reported to the caller
                return name
        return None

    failed = await asyncio.gather(*(one(name) for name in dict.fromkeys(names)))
    return [name for name in failed if name]


async def delete_prefix(cfg: Config, bucket: str, prefix: str) -> Dict[str, Any]:
    """Delete everything under ``prefix`` and confirm the prefix is empty."""
    _guard(cfg, prefix)
    client = _grpc_client()
    names = list(await list_objects(client, bucket, prefix))
    failed = await delete_names(cfg, client, bucket, names)
    remaining = list(await list_objects(client, bucket, prefix))
    return {"listed": len(names), "delete_failed": len(failed), "remaining": len(remaining)}


async def _create_grpc(client: Any, bucket: str, name: str, size: int) -> None:
    from google.cloud.storage.asyncio.async_appendable_object_writer import (
        AsyncAppendableObjectWriter,
    )

    writer = AsyncAppendableObjectWriter(client, bucket, name)
    await writer.open()
    chunk = os.urandom(min(_CHUNK, size))
    remaining = size
    while remaining > 0:
        data = chunk if remaining >= len(chunk) else chunk[:remaining]
        await writer.append(data)
        remaining -= len(data)
    await writer.close(finalize_on_close=True)


def _create_json(json_client: Any, bucket: str, name: str, size: int) -> None:
    chunk = os.urandom(min(_CHUNK, size))
    repeats, tail = divmod(size, len(chunk))
    json_client.bucket(bucket).blob(name).upload_from_string(
        chunk * repeats + chunk[:tail], content_type="application/octet-stream"
    )


async def check_fixtures(cfg: Config) -> Dict[str, Any]:
    """Compare the fixture plan with what the buckets hold."""
    client = _grpc_client()
    existing = {
        bucket_type: await list_objects(client, cfg.bucket_for(bucket_type), cfg.fixtures_prefix)
        for bucket_type in ("regional", "zonal")
    }
    missing: List[Tuple[str, str, int]] = []
    for bucket_type, name, size in fixture_plan(cfg):
        if existing[bucket_type].get(name) != size:
            missing.append((bucket_type, name, size))
    # Counting buckets needs storage.buckets.list on the project. Without it the
    # count is unknown; only the ListBuckets cell depends on it.
    buckets: Optional[int] = None
    bucket_error: Optional[str] = None
    try:
        buckets = await count_buckets(client, cfg.project, cfg.list_items)
    except Exception as exc:  # noqa: BLE001 - reported to the caller
        bucket_error = repr(exc)[:300]
    return {
        "planned": len(fixture_plan(cfg)),
        "missing": missing,
        "project_buckets": buckets,
        "list_buckets_ready": None if buckets is None else buckets >= cfg.list_items,
        "list_buckets_error": bucket_error,
    }


async def create_fixtures(cfg: Config, parallelism: int = 8) -> Dict[str, Any]:
    """Create the fixtures that are missing or have the wrong size."""
    from google.cloud import storage

    status = await check_fixtures(cfg)
    client = _grpc_client()
    json_client = storage.Client(project=cfg.project)
    semaphore = asyncio.Semaphore(parallelism)
    loop = asyncio.get_running_loop()

    async def one(bucket_type: str, name: str, size: int) -> None:
        _guard(cfg, name)
        bucket = cfg.bucket_for(bucket_type)
        async with semaphore:
            if bucket_type == "zonal":
                # Appendable objects cannot be overwritten in place.
                await delete_names(cfg, client, bucket, [name])
                await _create_grpc(client, bucket, name, size)
            else:
                await loop.run_in_executor(None, _create_json, json_client, bucket, name, size)

    await asyncio.gather(*(one(*item) for item in status["missing"]))
    after = await check_fixtures(cfg)
    return {"created": len(status["missing"]), "still_missing": len(after["missing"])}


async def delete_fixtures(cfg: Config) -> Dict[str, Any]:
    return {
        bucket_type: await delete_prefix(cfg, cfg.bucket_for(bucket_type), cfg.fixtures_prefix)
        for bucket_type in ("regional", "zonal")
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    def extra(parser) -> None:
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument("--check", action="store_true", help="Report missing fixtures.")
        group.add_argument("--create", action="store_true", help="Create missing fixtures.")
        group.add_argument("--delete", action="store_true", help="Delete all fixtures.")

    args = config_lib.parse_args(argv, "Manage FFI benchmark fixtures.", extra)
    cfg = config_lib.load_config(args)
    cfg.validate()

    if args.check:
        status = asyncio.run(check_fixtures(cfg))
        print(f"planned objects: {status['planned']}")
        print(f"missing objects: {len(status['missing'])}")
        for bucket_type, name, size in status["missing"][:10]:
            print(f"  {bucket_type}: {name} ({size} bytes)")
        ready = status["list_buckets_ready"]
        if ready is None:
            print(f"project buckets: unknown ({status['list_buckets_error']})")
            print("The ListBuckets cell cannot run without storage.buckets.list.")
        else:
            print(
                f"project buckets: {status['project_buckets']} "
                f"(ListBuckets needs {cfg.list_items}: {'ok' if ready else 'NOT ENOUGH'})"
            )
        return 0 if not status["missing"] and ready is not False else 1
    if args.create:
        result = asyncio.run(create_fixtures(cfg))
        print(f"created: {result['created']}, still missing: {result['still_missing']}")
        return 0 if result["still_missing"] == 0 else 1
    result = asyncio.run(delete_fixtures(cfg))
    for bucket_type, outcome in result.items():
        print(f"{bucket_type}: {outcome}")
    return 0 if all(o["remaining"] == 0 for o in result.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
