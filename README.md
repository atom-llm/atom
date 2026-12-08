<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/atom-word-on-blue.svg">
    <img src="assets/atom-word-on-white.svg" alt="AToM" width="360">
  </picture>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.10052"><b>Paper</b></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/atom-llm"><b>Models</b></a> &nbsp;·&nbsp;
  <a href="#results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#reproducing-the-three-stages"><b>Reproduce</b></a>
</p>

# AToM

AToM (adaptive tokenization and memory) is a library that compresses the key-value (KV) memory of Transformer LLMs, both in training and in inference. It is not on PyPI yet. Install it from this repository (see [Setup](#setup)) and import it as `atom`.

This library covers previous compression policies as well as a novel one, **refreshable memory** (RefMem, a.k.a. multi-window compression, or `mw` in the configs and code). When equipped with RefMem, the model treats its KV memory as a recurrent state of adaptive size that it updates by re-judging past KV entries in light of newer information. This is performed efficiently, by revisiting each entry only once per window of tokens (512 by default). Training adds a penalty on how many KV entries the model reads: with a target that rises with context length, the memory grows sub-linearly. The memory is compressed during training too, so long-context training itself runs on the smaller memory. Sliding-window attention, full attention, hybrids thereof and one-shot eviction are special cases of RefMem. Some of these fix in advance which entries to keep, or how many, whereas RefMem learns both end-to-end.

![RefMem re-checks its memory every window and trains chunk by chunk. It fits 3x the context of full memory on one H200 at almost the same accuracy](assets/overview.svg)

All the methods share the same trainer, inference engine and evaluation.

| Method | Where the memory lives | Trained | Code |
|---|---|---|---|
| Refreshable memory (RefMem, `mw`) | KV entries, decided again at every window | yes | `atom/core.py`, `atom/attention.py`, `atom/cache_multi_window.py`, `atom/engine/` |
| One-shot eviction ([DMS](https://arxiv.org/abs/2506.05345), `sw`) | KV entries, decided once | yes | the gate in `atom/core.py` (`sw` configs) |
| SnapKV, sliding window with sinks | KV entries, chosen by a fixed rule | no | `atom/engine/snapkv.py`, `sglang_atom/core.py` |
| Text compaction (MemAgent-style) | rewritten text | yes | `scripts/rl_memagent.py`, `scripts/memagent_decode_probe.py` |
| Full memory | every KV entry | yes | `--disable_eviction`, the `dense` configs |

[EXTENDING.md](EXTENDING.md) explains how the code fits together and how to add a model, a dataset or a prompt pool. The evaluation protocol is described in [EVAL_GUIDE.md](atom/atom/eval/EVAL_GUIDE.md).

## Models

We release fine-tunes of Qwen3-4B-Thinking-2507 trained on long-context RLVR with different memory policies:

| Model | Memory |
|---|---|
| [`atom-llm/atom-Qwen3-4B-Thinking-2507-refmem`](https://huggingface.co/atom-llm/atom-Qwen3-4B-Thinking-2507-refmem) | RefMem |
| [`atom-llm/atom-Qwen3-4B-Thinking-2507-dms`](https://huggingface.co/atom-llm/atom-Qwen3-4B-Thinking-2507-dms) | DMS, one-shot eviction |
| [`atom-llm/atom-Qwen3-4B-Thinking-2507-full`](https://huggingface.co/atom-llm/atom-Qwen3-4B-Thinking-2507-full) | Full memory (a plain Qwen3 model architecture that runs on any engine) |

The first two need this package installed (see [Setup](#setup)).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "atom-llm/atom-Qwen3-4B-Thinking-2507-refmem"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
ids = tokenizer.apply_chat_template([{"role": "user", "content": "..."}], add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
out = model.generate(**ids, max_new_tokens=4096, past_key_values=model.get_cache())
print(tokenizer.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

To serve them on SGLang with the compressed memory, run this from `atom/` in the SGLang environment (see [Setup](#setup)).

```bash
PYTHONPATH=. python -m sglang_atom.serve --model atom-llm/atom-Qwen3-4B-Thinking-2507-refmem --arm mw   # --arm sw: DMS
```

This starts a server that accepts OpenAI-style requests, which you can send from another terminal.

```bash
curl http://127.0.0.1:30000/v1/chat/completions -H "Content-Type: application/json" -d '{"messages": [{"role": "user", "content": "What is 17 * 23?"}]}'
```

The full-memory model runs on standard SGLang (`python -m sglang.launch_server --model-path <name>`) or any other engine.

## Setup

The code is written for CUDA GPUs and the NVIDIA PyTorch container, which provides flash-attn and FlexAttention. The tests also run on a CPU.

```bash
docker pull nvcr.io/nvidia/pytorch:25.11-py3
```

Run all commands from `atom/`, the directory that contains `pyproject.toml`.

```bash
cd atom
pip uninstall -y torchao            # the image ships a torchao build that transformers and peft reject
pip install -e ".[golongrl]"        # golongrl adds the rule-based rewards used in RL
```

`transformers`, `datasets`, `accelerate` and `peft` are pinned in `pyproject.toml` because the modelling code subclasses their classes.

RL sampling and the 160K evaluation run on [SGLang](https://github.com/sgl-project/sglang) v0.5.23 (image `lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f`), in an environment separate from training. SGLang loads our plugin, `sglang_atom/`, through `PYTHONPATH` rather than as an installed package.

## Reproducing the three stages

### Before you start

- The configs assume GPUs with 141 GB of memory (H200). A retrofit run uses 2 of them, an RL run 4, and an evaluation or sweep 1. As configured, the 160K stages do not fit on smaller GPUs.
- The configs read and write under `/workspace`, the container's working directory. Each stage expects the model it starts from in `/workspace/retrofit-students/<model>`, and the RL prompt pool and the sampled answers go to `/workspace/chunked-extend/`. Mount your storage there or change these paths in a copy of the config. Checkpoints go to the config's `hf_trainer.output_dir`, relative to `atom/`.
- The retrofit configs use a global batch of 8 sequences (1 sequence × 4 accumulation steps × 2 processes). Run them on 2 GPUs, or change `per_device_train_batch_size` and `gradient_accumulation_steps` so that their product times the number of GPUs is still 8.
- Every config sets `resume_from_checkpoint: auto`, so running the same command again resumes an interrupted run from its latest checkpoint.
- The retrofit configs do not log anywhere (`report_to: []`). Set `report_to: [wandb]` to log to Weights & Biases. The RL loop logs there unless you set `WANDB=0`.

### 1. Policy distillation at 32K (retrofit)

The base model parameters remain frozen and only the eviction policy is trained, for 544 steps. The policy learns to match the same model running with full memory (KL divergence), with a hinge loss that penalises memory reads above a target compression.

| Config | Run |
|---|---|
| `configs/qwen3_4b_mw_c32768_cr4_gate.yaml` | RefMem, 4x compression target, the starting point of stage 2 |
| `configs/qwen3_4b_sw_c32768_cr4.yaml` | One-shot eviction (DMS), 4x compression target, the starting point of stage 2 |

```bash
export ATOM_DISABLE_CORE_COMPILE=1   # needed under FSDP with gradient accumulation (runs the eviction projections eagerly)
CUDA_VISIBLE_DEVICES=0,1 bash scripts/train.sh configs/qwen3_4b_mw_c32768_cr4_gate.yaml
```

`scripts/train.sh` first prepares the dataset (OpenR1-Math-220k, downloaded on first use) in a single process, then starts one training process per visible GPU. Training saves only checkpoints for resuming the run. To get a model you can load with `from_pretrained`, export it from a checkpoint.

```bash
python -m models.qwen3.extract \
    --config configs/qwen3_4b_mw_c32768_cr4_gate.yaml \
    --checkpoint retrofit/outputs/mw-4b-cr4-gate-c32768/checkpoint-544 \
    --output /workspace/retrofit-students/dms-qwen3-4b-mw-cr4-gate-c32768-w512-s42
```

The export checks tensor shapes and then test-loads the model with `from_pretrained` (`--no-load-validate` skips the load). Without `--output`, it writes to `<checkpoint>/student_model_hf`. For one-shot eviction, use `configs/qwen3_4b_sw_c32768_cr4.yaml`, `retrofit/outputs/sw-4b-cr4-c32768/checkpoint-544` and `/workspace/retrofit-students/dms-qwen3-4b-sw-cr4-c32768-w512-s42`. Stage 2 expects both models at these paths.

### 2. Policy distillation at 160K

The two models from stage 1 continue training at the sequence lengths of stage 3, for 512 steps, with the chunked trainer (`chunked_training.retrofit`). The base model is still frozen and the policy still learns from the full-memory model. The compression target now grows with length, to 4 (L / 32768)^(1/3) for a sequence of L tokens (6.8x at 163,840 tokens). The training data are the base model's own answers to prompts from the RL pool.

```bash
hf download Qwen/Qwen3-4B-Thinking-2507                     # the loop runs offline, so the base model must already be in the Hub cache

# build the GoLongRL prompt pool shared by stages 2 and 3 (CPU only, set by rl.pool in the config)
bash scripts/rl_loop.sh pool

# sample the base model's answers to the last 4,096 prompts of the pool with SGLang on 4 GPUs
CONFIG=configs/qwen3_4b_retrofit_rows_160k.yaml STAGE=rows GPUS=4 bash scripts/rl_loop.sh staged

# train and export the RefMem model
export ATOM_DISABLE_CORE_COMPILE=1
CUDA_VISIBLE_DEVICES=0,1 bash scripts/train.sh configs/qwen3_4b_mw_c163840_law_gate.yaml
python -m models.qwen3.extract \
    --config configs/qwen3_4b_mw_c163840_law_gate.yaml \
    --checkpoint retrofit/outputs/mw-4b-law-gate-c163840/checkpoint-512 \
    --output /workspace/retrofit-students/dms-qwen3-4b-mw-law-gate-c163840-w512-s42
```

For one-shot eviction, use `configs/qwen3_4b_sw_c163840_law.yaml`, `retrofit/outputs/sw-4b-law-c163840/checkpoint-512` and `/workspace/retrofit-students/dms-qwen3-4b-sw-law-c163840-w512-s42`.

### 3. RLVR at 160K

This stage follows the recipe of [GoLongRL](https://arxiv.org/abs/2605.19577), with inputs of up to 160K tokens and outputs of up to 16K. Each update samples 16 answers per prompt and scores them with GoLongRL's rule-based rewards. Prompts whose answers all get the same reward are dropped, and the rest go into one on-policy step of full fine-tuning with the clipped GRPO objective. Training runs for 75 updates and saves a loadable model after updates 25, 50 and 75.

| Config | Memory | Starts from |
|---|---|---|
| `configs/qwen3_4b_rl_dense_160k.yaml` | Full (no eviction) | the base model |
| `configs/qwen3_4b_rl_mw_160k.yaml` | RefMem | the RefMem model from stage 2 |
| `configs/qwen3_4b_rl_sw_160k.yaml` | One-shot eviction (DMS) | the one-shot model from stage 2 |
| `configs/qwen3_4b_rl_memagent_160k.yaml` | Text compaction (MemAgent-style), a text memory of fixed length | the base model |

`scripts/rl_loop.sh` runs the whole RL loop on one machine. The comments at the top of the script describe each stage and every setting you can pass to it as an environment variable (such as `CONFIG`, `STAGE` and `GPUS`). By default it runs everything in the current environment. To use separate training and SGLang environments, set `TRAIN_ENV` and `SGLANG_ENV` to command prefixes, for example `SGLANG_ENV="apptainer exec --nv /path/to/sglang.sif"`. A prefix must keep the working directory and the environment variables, and see the same paths.

Our runs used the colocated loop, which keeps the trainer running on the same GPUs as one SGLang server per GPU. It first checks that both fit in memory (`STAGE=fit`) and then trains (`STAGE=loop`, which runs the fit check first if it has not passed yet). For RefMem and DMS, the fit check needs `FIT_ROWS`: a file of sampled answers long enough to fill the largest training step. A trial run of the staged loop (`STAGE=pilot`) writes one, and the colocated loop then continues the same run. Full memory needs no trial run.

```bash
# full memory
CONFIG=configs/qwen3_4b_rl_dense_160k.yaml STAGE=fit GPUS=4 bash scripts/rl_loop.sh colocated
CONFIG=configs/qwen3_4b_rl_dense_160k.yaml STAGE=loop GPUS=4 bash scripts/rl_loop.sh colocated

# RefMem (for DMS, use configs/qwen3_4b_rl_sw_160k.yaml and its run directory): a trial run, then the run
CONFIG=configs/qwen3_4b_rl_mw_160k.yaml STAGE=pilot GPUS=4 bash scripts/rl_loop.sh staged
CONFIG=configs/qwen3_4b_rl_mw_160k.yaml FIT_ROWS=outputs/rl/rl-mw-4b-160k/iter-0000/rows.jsonl STAGE=loop GPUS=4 bash scripts/rl_loop.sh colocated
```

As an alternative, you can run RLVR via a staged loop. It runs sampling and training as separate stages, which take turns on the same GPUs. This lowers the peak memory, so no fit check is needed, but restarting both stages at every iteration makes it slower. Text compaction runs must use the staged loop, because only it can sample their answers. Their sampler also computes the rewards itself, inside the SGLang environment, so that environment needs the packages of the `golongrl` extra (listed in `pyproject.toml`). Run only one staged loop at a time in the same copy of the repository. At each iteration, the loop points a fixed folder in the repository (`atom/training/datasets_cache`) at that iteration's training data, so a second loop would redirect it and the first would train on the wrong data. Either loop can resume a run started by the other.

```bash
CONFIG=configs/qwen3_4b_rl_memagent_160k.yaml GPUS=4 bash scripts/rl_loop.sh staged
```

Samples, statistics and logs are written to `$RL_ROOT/<run>` (default `outputs/rl`). Checkpoints and saved models go to `$RL_BIG/<run>` (in `outputs/` and `keep/`, for example `keep/student-iter0075`), which defaults to `$RL_ROOT`.

At the first optimiser step of every iteration, the loop checks that the sampler and the trainer give the same log-probabilities for the sampled tokens. If they differ by more than a small margin, the loop stops.

## Evaluation

### Accuracy on long-context benchmarks

We follow GoLongRL's evaluation protocol, including its prompts, input truncation, answer extraction and scoring. The full-memory model runs on standard SGLang and the compressed models run through our plugin.

```bash
export GOLONG_DATA=/workspace/golong-data
TASKS="golong_mrcr golong_lbv2 golong_corpusqa golong_docmath golong_frames golong_lbv1qa"

# download the data at pinned revisions and check their sha256 (training environment)
python -m atom.eval.golong --prepare "$GOLONG_DATA" --tasks $TASKS

# one result file per task (SGLang environment, one GPU), with --arm dense, mw or sw
PYTHONUNBUFFERED=1 python -m atom.eval.golong_sglang \
    --model outputs/rl/rl-mw-4b-160k/keep/student-iter0075 --name qwen3-4b-rl-mw --arm mw \
    --tasks $TASKS --results-dir /workspace/results-golong --seed 0 \
    --log /workspace/results-golong/mw.log 2>&1 | tee /workspace/results-golong/mw.log
```

`--log` must indicate the same file that `tee` writes to, because the memory figures are read from the engine's report in that file. Each result file records the accuracy, the capped share, the compression of memory reads during decoding, the KV memory in use and the request latencies. The other methods use a different `--arm`. To evaluate a released model, download it with `hf download <name> --local-dir <dir>` and pass `--model <dir>`, with `--arm mw` for RefMem, `--arm sw` for DMS or `--arm dense` for full memory.

- `--arm memagent --config configs/qwen3_4b_rl_memagent_160k.yaml` evaluates a text-compaction model. It reads the input in chunks, rewrites a short text memory after each chunk, and answers from that memory (in our config, chunks of 14,000 tokens and a memory of at most 2,048 tokens).
- `--arm swa --swa-window W` and `--arm snapkv --snapkv-frac f` run the training-free baselines. They need the fixed-policy model described in `configs/qwen3_4b_rl_fw_160k.yaml`, whose header gives the `models.qwen3.extract --start` command that creates it.

DocMath, FRAMES, CorpusQA and LongBench v1 QA are also scored by an LLM judge. Until the judge has run, their result files hold only the rule-based part of the score. The judge needs no GPU.

```bash
GEMINI_API_KEY=... python -m atom.eval.golong_judge --results-dir /workspace/results-golong --data-root "$GOLONG_DATA"
```

The judge keeps GoLongRL's prompts and scoring, but uses a Gemini model by default. [EVAL_GUIDE.md](atom/atom/eval/EVAL_GUIDE.md) describes the tasks, the settings and the judge.

### Efficiency

#### Training cost by length

This measures the peak memory and time of one training step of the whole model at several prompt lengths, on one GPU. At each length, the prompt is the longest LongBench v2 prompt that is no longer than that length. A length that does not fit is reported as out of memory.

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
LENGTHS=49152,114688,245760
python -m atom.eval.golong --prepare "$GOLONG_DATA" --tasks golong_lbv2
python scripts/rl_data.py lbv2 --data "$GOLONG_DATA" --lengths "$LENGTHS" --item 0 --out /workspace/cost/pool.jsonl --workers 4
python scripts/train_step_profile.py --out /workspace/cost --pool /workspace/cost/pool.jsonl \
    --mw outputs/rl/rl-mw-4b-160k/keep/student-iter0075 --arms mw --layers 36 --lengths "$LENGTHS"
```

`--arms dense` and `--arms memagent` need no model path, and `--arms sw --sw <model>` measures one-shot eviction. The lengths above are only examples.

#### Serving by length

This measures the time per output token, the time to the first token and the KV memory in use as the prompt grows, with the same number of concurrent requests for every method (SGLang environment, one GPU).

```bash
python -m atom.eval.golong --prepare "$GOLONG_DATA" --tasks golong_mrcr golong_mrcr_128k_512k golong_mrcr_512k_1m
PYTHONUNBUFFERED=1 python -m atom.eval.golong_sglang \
    --model outputs/rl/rl-mw-4b-160k/keep/student-iter0075 --name qwen3-4b-rl-mw --arm mw \
    --serving-lengths 32768 131072 --in-flight 1 8 32 --capacity-tokens 1000000 --max-new-tokens 1024 \
    --results-dir /workspace/results-serving --seed 0 --chunk-admission \
    --log /workspace/results-serving/mw.log 2>&1 | tee /workspace/results-serving/mw.log
```

`--chunk-admission` admits the prompts of a compressed model one chunk at a time. Leave it out to use SGLang's default admission, and always leave it out with `--arm dense`. `--arm memagent --config configs/qwen3_4b_rl_memagent_160k.yaml` serves text-compaction conversations at the same lengths. The lengths, loads and token counts above are only examples.

## Results

Accuracy (%) of Qwen3-4B-Thinking-2507 after RLVR on prompts of up to 160K tokens, averaged over three seeds. *Capped* is the share of answers that hit the token limit, averaged over the six tasks. On average, RefMem and full memory are not significantly different (paired bootstrap, p = 0.2), while DMS and text compaction score lower.

| Memory | MRCR | LongBench v2 | CorpusQA | DocMath | FRAMES | LongBench v1 QA | **Average** | Capped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 49.3 | 44.7 | 57.0 | 62.6 | 65.6 | 61.4 | **56.8** | 0.3 |
| **RefMem** | 45.6 | 45.9 | 56.6 | 62.7 | 64.0 | 61.3 | **56.0** | 0.6 |
| DMS | 43.2 | 42.5 | 55.1 | 62.4 | 62.5 | 60.2 | **54.3** | 0.3 |
| Text compaction (MemAgent-style) | 41.0 | 40.4 | 34.8 | 60.7 | 62.1 | 59.4 | **49.7** | 0.0 |

The cost of each kind of memory on one H200 (141 GiB). *Longest training prompt* is the longest prompt that fits in one training step. *Requests at once* is how many CorpusQA requests (93K-token prompts) SGLang decodes together, and *tokens per second* is the output throughput averaged over the six tasks.

| Memory | Longest training prompt | Requests at once | Tokens per second |
|---|---:|---:|---:|
| Full | 163K | 9 | 365 |
| **RefMem** | 479K | 56 | 791 |
| DMS | 548K | 61 | 786 |

![Peak training memory, training step time, requests held at once and decoding time, by context length](assets/cost-by-length.svg)

## Testing

```bash
cd atom
pip install -e ".[test]"                 # pytest, pytest-xdist
pytest -n 4                              # unit tests, without the slow ones
pytest -m slow -n 4                      # slow tests (training steps, RL iterations, whole scripts)
pytest tests/test_gate_only.py -v        # one file
```

Tests that need a GPU are marked `gpu` and are skipped without CUDA. Run them with `pytest -m gpu` on a GPU machine. The slow test `tests/test_rl_loop_end_to_end.py` runs `scripts/rl_loop.sh` end to end with a tiny model on a CPU.

## Repository structure

```
atom/
├── atom/                        # the core library, shared by all models
│   ├── core.py                 # eviction state, gate preparation, memory-reads loss, layer runner
│   ├── attention.py            # attention for training (FlexAttention) and evaluation, RefMem's windows
│   ├── attention_prefill.py    # exact prefill with eviction masking
│   ├── tiled_attention.py      # tiled attention kernels for chunked training
│   ├── cache.py                # KV caches for inference (Hugging Face wrapper, a length per head)
│   ├── cache_paged.py          # paged cache
│   ├── cache_multi_window.py   # RefMem's inference cache
│   ├── chunked_training.py     # long-context training in chunks, with memory carried across them
│   ├── rope.py                 # RoPE scaling (YaRN)
│   ├── sampling.py             # sampling for the built-in sampler
│   ├── memory_stats.py         # counts of RefMem's memory events
│   ├── extend_profile.py       # step profiling and dataset-cache tokenisation
│   ├── rollout_targets.py      # sampler log-probabilities and advantages for RL
│   ├── engine/                 # paged memory independent of the serving engine (pool, decode, prefill, sharing, Triton kernels)
│   ├── third_party/golongrl/   # GoLongRL's rule-based rewards (ported, see NOTICE)
│   ├── training/               # engine.py (distillation, schedule, metrics), data.py (datasets, blending)
│   └── eval/                   # long-context benchmarks (golong tasks, golong_sglang runner, golong_judge)
├── models/qwen3/               # Qwen3 config, modelling, training and export
├── sglang_atom/                # SGLang plugin (model, attention backend, memory accounting, prefix cache, server)
├── configs/                    # one YAML per experiment (keys under `dms:` become model arguments `dms_<key>`)
├── scripts/                    # train.sh, the RL loop (rl_loop.sh and the rl_*.py scripts it runs)
│                               # and measurement tools (train_step_profile.py, evidence_probe.py,
│                               # exact_gradient_check.py)
└── tests/                      # pytest suite
```

## Contributing

Open a pull request from your own branch, after making sure that `pytest -n 4` passes. [AGENTS.md](AGENTS.md) describes the conventions for branches, tests, names, pinned dependencies, launchers and licence headers, and [EXTENDING.md](EXTENDING.md) explains how to add a model, a dataset or a prompt pool.

## Licence and citation

Apache-2.0 (see `LICENSE`), copyright Imperial College London. `NOTICE` lists the projects this code builds on or borrows from, with their licences.

```bibtex
@article{adilazuarda2026training,
  title={Training at Long Context via an Adaptive-Size Refreshable Memory},
  author={Farid Adilazuarda and Piotr Nawrot and Edoardo M. Ponti},
  journal={arXiv preprint arXiv:2612.10052},
  year={2026},
  url={https://arxiv.org/abs/2612.10052}
}
```

Please also cite DMS, the one-shot eviction method this library builds on.

```bibtex
@inproceedings{
  lancucki2025inferencetime,
  title={Inference-Time Hyper-Scaling with {KV} Cache Compression},
  author={Adrian {\L}a{\'n}cucki and Konrad Staniszewski and Piotr Nawrot and Edoardo Ponti},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
  year={2025},
  url={https://openreview.net/forum?id=8ZiElzQxf1}
}
```
