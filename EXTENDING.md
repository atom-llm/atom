# Extending the library

This is a guide for people who change the code. Consult `README.md` for every command and the file map, and the paper for a formal description of the method. Paths here are relative to `atom/`, the directory with `pyproject.toml`.

## How the parts fit

**Configuration.** Each experiment has one YAML file under `configs/`. A key under `dms:` becomes the model argument `dms_<key>`, except `initial_cr`, `final_cr` and `final_step`, which build the compression schedule. The `chunked_training:` section configures the chunked trainer (`ChunkedTrainingConfig` in `atom/chunked_training.py`), and the `rl:` section configures the RL loop (`rl_settings` in `scripts/rl_rollout.py`).

**The policy.** Two components decide whether a token should remain in memory: the token gate (`dms_proj_alpha`, which gives one score per token and KV head) and the scorer (`dms_multi_window_qk_scorer`, which compares a past token's key with a later query). RefMem (`mw`) uses both and revisits past key-value pairs at every window. One-shot eviction (`sw`) uses the gate alone and decides only once. In both, a positive gate score pushes a token towards eviction. Internally, `mw` works with a retention score, so the code subtracts the gate's score.

**Training at 32K.** The entry point is `distillation_forward` in `atom/training/engine.py`. One model acts as both student and teacher, and the teacher runs with a full memory (i.e., with eviction turned off). The base model is frozen and only the policy is trained. The state and the losses are in `atom/core.py`, and the attention is in `atom/attention.py`.

**Training at 160K.** The code is in `atom/chunked_training.py` and in `ModifiedTrainer` in `atom/training/engine.py`. A sequence runs in chunks, and only the compressed memory passes from one chunk to the next (`build_carry_candidates`). The same code serves the retrofit at 160K (`chunked_training.retrofit`) and RL (`policy_gradient_token_loss`). With `exact_carry_gradient`, a forward sweep stores the memory each chunk receives, and a reverse sweep recomputes each chunk and passes the memory's gradient back to the chunk before it.

**Chunk and carry mechanism.** In RL, each prompt gets several sampled answers (a group), and they all share that prompt. The prompt runs in chunks of `chunked_training.chunk_size` tokens. The last prompt chunk is cut at the last multiple of the window size at or before the position that predicts the first answer token. Each answer's chunks start from that point, so every boundary falls on a multiple of the window size. There are three kinds of keys that cross a boundary: the keys younger than the window, the keys the memory keeps, and the evicted keys whose soft retention is at least `chunked_training.epsilon`. Where the chunks fall never changes the forward pass or the keep decisions. With `epsilon` above 0, it only changes which evicted keys still pass a gradient across a boundary.

**Inference.** `atom/cache_multi_window.py` is the RefMem cache, and `dms_attn_eval_mode_multi_window` in `atom/attention.py` is its decode step. `atom/attention_prefill.py` runs a prompt in chunks and produces the same memory as a single pass. `atom/engine/` holds the paged memory that SGLang serves from, and `sglang_atom/` holds the SGLang plugin.

**Resume.** Resuming from a checkpoint reproduces the run exactly. The gate noise depends only on the step plus, at 32K, the process and the gradient-accumulation slot, or, at 160K, the sequence and the layer.

## What the trainer logs

Every metric name starts with `gl_`, which marks a value averaged over processes.

| Name | Meaning |
|---|---|
| `distil_loss` | the KL to the dense teacher |
| `dms_memory_reads_loss` | the share of the dense key-value items that the memory reads |
| `dms_simulated_attention_cr` | the inverse of that share: the compression of the reads |
| `dms_target_cr` | the target compression ratio (CR) at the current step, annealed from `initial_cr` to `final_cr` during training |
| `dms_row_target_cr` | the target CR of each sequence based on its own length, averaged over the sequences |
| `dms_reads_over_target` | reads over the target's reads: above 1, the sequence is not compressed enough yet |
| `dms_ever_carried_frac` | the share of tokens that crossed a chunk boundary: what the exact gradient stores |
| `dms_exact_keep_mismatch` | keep decisions the reverse sweep did not reproduce (must be 0) |
| `pg_logp_mismatch` | the gap between the sampler's and the trainer's log-probabilities |
| `pg_ratio_mean`, `pg_clip_frac` | the policy-gradient ratio and the share of tokens it clips |

**Targets and sequence length.** By default, every sequence is held to the same target CR, whatever its length. The chunked trainer can instead raise the target for longer sequences: a sequence of L tokens is held to `dms_target_cr` × (L / `reads_law_anchor`)^(1 − `reads_law_exponent`). So `dms_target_cr` is the target at the anchor length, and longer sequences must be compressed more.

In our experiments, the 32K retrofit holds every sequence to one target, since all its sequences are 32,768 tokens long. At 160K, the anchor is 32,768 tokens and the exponent is 2/3, so a target of 4× at 32,768 tokens becomes 6.8× at 160K.

## A new model family

Use `models/qwen3/` as the reference: copy it and adapt the parts below.

1. **Config** (`configuration_qwen3_atom.py`): the base config plus the `dms_*` fields. If only some layers have a policy, also define `dms_num_gated_layers` and `dms_decision_kv_heads`, because the trainer's noise depends on them.
2. **Attention layer** (`Qwen3AttentionAtom`): the gate (`dms_proj_alpha_norm`, `dms_proj_alpha`), the scorer (`dms_multi_window_qk_scorer`, initialised to zero) and the three paths of the forward pass:
   - the full-length pass, used at 32K and at inference: `prepare_attention_input`, `dms_attention`, `post_process_attention_output`
   - the chunked trainer: `compute_carried_log_retention_grid`, `chunked_dms_attention`, `build_carry_candidates`
   - the packed trees of the `dense` setting: `tree_attention`.
3. **Model** (`Qwen3ForCausalLMAtom`): the decoder loop (`dms_run_decoder_layers`) and the caches (`get_cache`).
4. **Entry points**: `train.py` and `extract.py`. The scripts refer to `models.qwen3` directly.
5. **SGLang** (`sglang_atom/models/qwen3_atom.py`): the same gate and scorer, added to SGLang's model of the family.
6. **Tests**: use the suite's tests of the qwen3 model as the checklist.

## A new dataset for the 32K retrofit

1. Register it in `atom/training/data.py`:

```python
def my_dataset_filter_fn(ds_elem):
    return ds_elem["quality_score"] > 0.8

def my_dataset_extract_fn(ds_elem):
    return {
        "conversation": [
            {"role": "user", "content": ds_elem["prompt"]},
            {"role": "assistant", "content": ds_elem["response"]},
        ]
    }

MyNewDataset = DatasetInfo(
    args=("org/my-dataset",),
    kwargs={"split": "train"},
    filter_fn=my_dataset_filter_fn,
    extract_fn=my_dataset_extract_fn,
)
```

2. Set the mix in the config. The weights are shares of training windows, not of examples.

```yaml
data:
  blend: "MyNewDataset:0.5,OpenR1Math220k:0.5"
```

Examples are joined end to end and cut at `data.max_length`, so check how many examples fit in a window and where the cut falls. With a thinking model, every assistant turn needs a non-empty think block. A student learns to copy the length and style of its targets. The dataset cache is keyed by its path, so if you change the examples, use a new cache directory.

## A new prompt pool for RL

1. **Pool.** Add a subcommand to `scripts/rl_data.py`, following `golongrl` as the example, with one entry per prompt:

```json
{"id": "...", "source": "<the task name the reward uses>", "messages": [{"role": "user", "content": "..."}],
 "meta": {"ground_truth": "...", "extra_info": {}, "prompt_tokens": 12345}}
```

Count `prompt_tokens` with the chat template applied, and drop prompts longer than `rl.max_input_tokens`. Write `pool-meta.json` next to the pool, as `golongrl` does, because the loop checks it against the config.

2. **Reward.** `golongrl_reward` in `scripts/rl_rollout.py` scores an answer using the prompt's `source` and `meta` fields. The scoring rules are in `atom/third_party/golongrl/rewards.py`. For a new task please add its rule there.
3. **Config.** Copy `configs/qwen3_4b_rl_dense_160k.yaml` and set `rl.pool`, `rl.pool_subset` and the lengths: `rl.max_input_tokens` plus `rl.max_tokens` must fit within `rl.max_model_len`, which must fit within `data.max_length`.

If all of a prompt's answers are right, or all are wrong, the prompt is filtered out and gives no training signal. In the first updates, check the share of groups whose rewards differ.
