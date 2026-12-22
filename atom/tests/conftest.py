# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""pytest configuration for the tests."""

import warnings

import pytest

# Runs at collection time, before imports in test files
warnings.filterwarnings(
    "ignore",
    message="The 'experimental' package contains unstable APIs",
    category=FutureWarning,
)


@pytest.fixture(autouse=True)
def _dynamo_limits_restored():
    """The exact carry gradient's model sets dynamo's recompile limits for its process
    (atom.core.fail_past_the_recompile_limit): each test leaves them as it found them."""
    import torch._dynamo.config as dynamo

    names = ("recompile_limit", "accumulated_recompile_limit", "fail_on_recompile_limit_hit")
    saved = {name: getattr(dynamo, name) for name in names}
    yield
    for name, value in saved.items():
        setattr(dynamo, name, value)
