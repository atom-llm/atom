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


"""Utility functions for the tests."""

import pytest
import torch


ignore_flex_attention_warnings = pytest.mark.filterwarnings(
    "ignore:flex_attention called without torch.compile:UserWarning",
)


def eager_flex_attention(query, key, value, score_mod=None, scale=None, enable_gqa=False,
                         block_mask=None, **_):
    """Exact eager re-implementation of flex_attention for tiny CPU tests.

    Compiled (and on this platform even eager) FlexAttention is unsupported on
    macOS CPU; this loops score_mod over every (b, h, q, k) so the dense
    equivalence test runs real attention math. A BlockMask (or a bare
    mask_mod) is applied element-wise as -inf, as the kernel does.
    """
    b, hq, seq_q, head_dim = query.shape
    hk = key.shape[1]
    if enable_gqa and hk != hq:
        key = key.repeat_interleave(hq // hk, dim=1)
        value = value.repeat_interleave(hq // hk, dim=1)
    if scale is None:
        scale = head_dim**-0.5
    scores = torch.einsum("bhqd,bhkd->bhqk", query.float(), key.float()) * scale
    mask_mod = getattr(block_mask, "mask_mod", block_mask)
    if score_mod is not None or mask_mod is not None:
        for bi in range(b):
            for hi in range(hq):
                for qi in range(seq_q):
                    for ki in range(scores.size(-1)):
                        idx = (torch.tensor(bi), torch.tensor(hi), torch.tensor(qi), torch.tensor(ki))
                        if score_mod is not None:
                            scores[bi, hi, qi, ki] = score_mod(scores[bi, hi, qi, ki], *idx)
                        if mask_mod is not None and not bool(mask_mod(*idx)):
                            scores[bi, hi, qi, ki] = float("-inf")
    # a fully masked row is all -inf: the kernel returns zeros there
    probs = torch.nan_to_num(scores.softmax(dim=-1), nan=0.0)
    output = torch.einsum("bhqk,bhkd->bhqd", probs, value.float()).to(query.dtype)
    return_aux = _.get("return_aux")
    if return_aux is not None:
        from torch.nn.attention.flex_attention import AuxOutput

        return output, AuxOutput(
            lse=(
                torch.logsumexp(scores.float(), dim=-1)
                if return_aux.lse
                else None
            )
        )
    return output
