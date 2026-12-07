# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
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
"""The sampler's model class loads a plain Hub
checkpoint, with eviction disabled, as the stock model; a saved eviction config that
names the removed gate options loads at their one remaining setting."""

import json

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from atom.sampling import model_class_for
from models.qwen3.configuration_qwen3_atom import Qwen3ConfigAtom


def _stock(tmp_path):
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256)
    model = Qwen3ForCausalLM(cfg).eval()
    model.save_pretrained(tmp_path)
    return model


def test_a_plain_checkpoint_loads_as_the_stock_model(tmp_path):
    stock = _stock(tmp_path)
    model = model_class_for(str(tmp_path)).from_pretrained(tmp_path, dtype=torch.float32, dms_disable_eviction=True).eval()
    ids = torch.randint(0, 128, (2, 40))
    with torch.no_grad():
        torch.testing.assert_close(model(ids).logits, stock(ids).logits, atol=1e-5, rtol=1e-5)


def test_a_saved_config_naming_the_removed_gate_options_loads(tmp_path):
    Qwen3ConfigAtom(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                   num_key_value_heads=2, head_dim=16).save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    for gate, loads in ((dict(dms_separate_alpha=True, dms_alpha_per="head"), True),
                        (dict(dms_separate_alpha=False), False), (dict(dms_alpha_per="layer"), False)):
        (tmp_path / "config.json").write_text(json.dumps({**saved, **gate}))
        if loads:
            config = Qwen3ConfigAtom.from_pretrained(tmp_path)
            assert not hasattr(config, "dms_separate_alpha") and not hasattr(config, "dms_alpha_per")
        else:
            with pytest.raises(AssertionError, match="removed"):
                Qwen3ConfigAtom.from_pretrained(tmp_path)
