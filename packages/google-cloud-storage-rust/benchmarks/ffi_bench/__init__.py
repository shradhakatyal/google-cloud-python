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

"""Benchmark harness comparing the native Python GCS SDK with the PyO3 (FFI) client.

The harness runs seven workloads (WL1 to WL7) against a Standard Regional
bucket and a Zonal (Rapid) bucket, over Cloudpath only. See ``README.md`` in
this directory for the run matrix, the configuration, and the output schema.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
