# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SGLang's Qwen3 with the eviction weights: the one-shot gate (dms_proj_alpha on its
RMSNorm of the layer's pre-norm residual) and the qk scorer. Each attention
call passes the decision feature and the key logit (sglang_atom.core) to the
'atom' backend as RadixAttention keywords. The pre-norm residual is the one
SGLang's fused add + norm returns, handed over through the layer boundary's
capture callback. Under dms_fused (plugin.server_args(fused=True)) a decode
passes the gate's projection instead (dms_gate: its RMSNorm one launch,
atom.engine.fused.rms_norm, bit for bit the op-by-op one); the backend's step
finishes the key logit."""

import torch
from torch import nn

from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.pooler import Pooler, PoolingType
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.models.qwen2 import Qwen2Model
from sglang.srt.models.qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM, Qwen3Model
from sglang.srt.runtime_context import get_parallel, get_stream
from sglang.srt.utils import add_prefix, is_cuda
from atom.engine.fused import rms_norm
from sglang_atom import plugin
from sglang_atom.core import Rule, key_logit, qk_feature

plugin.install()


class Qwen3AtomDecoderLayer(Qwen3DecoderLayer):
    def __init__(self, config, layer_id: int = 0, **kwargs):
        super().__init__(config, layer_id=layer_id, **kwargs)
        self.rule = Rule.from_config(config)
        self.fused = bool(getattr(config, "dms_fused", False))
        attn = self.self_attn
        attn.dms_proj_alpha_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        attn.dms_proj_alpha = nn.Linear(config.hidden_size, attn.num_kv_heads, bias=config.attention_bias)
        attn.dms_multi_window_qk_scorer = None if self.rule.gate_only else nn.Parameter(
            torch.empty(attn.num_kv_heads, attn.head_dim, attn.head_dim))

    def forward(self, positions, hidden_states, forward_batch, post_residual_addition=None, capture_output=None):
        assert capture_output is None, "auxiliary hidden-state capture is not served"
        attn, logits = self.self_attn, []
        raw = self.fused and forward_batch.forward_mode.is_decode()

        def capture(residual, owned=False):
            if raw:
                norm = rms_norm(residual, attn.dms_proj_alpha_norm.weight, self.rule.rms_norm_eps)
                logits.append(torch.nn.functional.linear(norm, attn.dms_proj_alpha.weight, attn.dms_proj_alpha.bias))
            else:
                logits.append(key_logit(residual, attn.dms_proj_alpha_norm.weight, attn.dms_proj_alpha.weight,
                                        attn.dms_proj_alpha.bias, self.rule))

        hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch, post_residual_addition=post_residual_addition,
                                                   capture=capture if self.rule.key_gate else None)
        if hidden_states.shape[0] != 0:
            q, k, v = attn.forward_prepare_native(positions=positions, hidden_states=hidden_states)
            feature = None if self.rule.gate_only else qk_feature(q, attn.dms_multi_window_qk_scorer)
            key = {"dms_gate" if raw else "dms_key_logit": logits[0] if logits else None}
            out = attn.attn(q, k, v, forward_batch, save_kv_cache=False, dms_feature=feature, **key)
            hidden_states, _ = attn.o_proj(out)
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        hidden_states = self.mlp(hidden_states, forward_batch=forward_batch)
        return self.ffn_boundary.finish(hidden_states, forward_batch)


class Qwen3AtomModel(Qwen3Model):
    def __init__(self, config, quant_config=None, prefix: str = ""):
        Qwen2Model.__init__(self, config=config, quant_config=quant_config, prefix=prefix,
                            decoder_layer_type=Qwen3AtomDecoderLayer, alt_stream=get_stream("alt") if is_cuda() else None)


class Qwen3AtomForCausalLM(Qwen3ForCausalLM):
    """Qwen3ForCausalLM's construction on the eviction layers (one pipeline stage)."""

    def __init__(self, config, quant_config=None, prefix: str = ""):
        nn.Module.__init__(self)
        self.pp_group = get_parallel().pp_group
        assert self.pp_group.world_size == 1, "one pipeline stage"
        self.config, self.quant_config = config, quant_config
        self.model = Qwen3AtomModel(config, quant_config=quant_config, prefix=add_prefix("model", prefix))
        self.lm_head = self.model.embed_tokens if config.tie_word_embeddings else ParallelLMHead(
            config.vocab_size, config.hidden_size, quant_config=quant_config,
            use_attn_tp_group=get_parallel().enable_dp_lm_head, prefix=add_prefix("lm_head", prefix))
        self.logits_processor = LogitsProcessor(config)
        self.pooler = Pooler(pooling_type=PoolingType.LAST, normalize=True)
        self.capture_aux_hidden_states = False

    def load_weights(self, weights):
        """Qwen3's loader; every eviction parameter must come from the checkpoint and every
        eviction weight in it must land in a parameter."""
        params = {name for name, _ in self.named_parameters() if ".dms_" in name}
        seen = set()

        def tracked():
            for name, tensor in weights:
                if ".dms_" in name:
                    seen.add(name if name.startswith("model.") else f"model.{name}")
                yield name, tensor

        super().load_weights(tracked())
        assert seen == params, f"eviction weights missing {sorted(params - seen)[:4]}, unused {sorted(seen - params)[:4]}"


EntryClass = Qwen3AtomForCausalLM
