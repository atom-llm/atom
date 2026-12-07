#!/bin/bash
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

# The policy-gradient extend loop on one machine with GPUs (scripts/rl_rollout.py,
# scripts/rl_sglang.py, scripts/rl_memagent.py, scripts/rl_persistent.py,
# atom/rollout_targets.py; the config's rl block).
#
#   bash scripts/rl_loop.sh pool        the prompt pool of CONFIG (scripts/rl_data.py golongrl), CPU
#   bash scripts/rl_loop.sh staged      the loop, sampling and training as separate stages
#   bash scripts/rl_loop.sh colocated   the loop with the trainer kept alive beside one SGLang
#                                       service per GPU (rl.sampler sglang)
#
# staged. Iteration k: (1) the sampling model: the bf16 export of the config's start
# model (k = 0) or of checkpoint-<steps x k> (with LoRA, the base plus its adapter,
# applied as a separate path as the trainer does); (2) the sampling: rl.sampler atom,
# rounds of one process per GPU (the arm's own memory, the processes claiming the
# round's batches as they free up), each followed by build (exit 3 = fewer informative
# groups than rl.groups: the next round, at most rl.max_rounds); rl.sampler sglang, one
# SGLang process per GPU, the iteration's prompts streamed in pool order beside the
# rewarder, the prompts past DAPO's selection aborted, then one build; a config with a
# memagent block, its conversations streamed the same way by scripts/rl_memagent.py,
# each process rewarding its own prompts; (3) the iteration's training config and one
# pass over its rows (resume). At the top of every pass: a loadable student of each
# finished iteration in rl.keep_iterations under <big>/keep, and cleanup of the rows
# and caches of iterations two or more behind. Every stage resumes from disk: run the
# same command again. Every iteration's first optimizer step must show the sampler's
# and the trainer's log-probs agree (pg ratio mean within .05 of 1, mean |log-prob gap|
# below .1); otherwise the loop stops and leaves FIRST_STEP_FAILED in the iteration
# directory, which refuses every later pass until removed. Every rl.diagnostic_every
# iterations the exact-vs-detached gradient check (scripts/exact_gradient_check.py)
# runs on rl.diagnostic_rows of the iteration's rows.
#   STAGE=loop   (default) the run
#   STAGE=pilot  the sampler's engine check (rl.sampler sglang), then the sampling and
#                the build of the next iteration only; a later STAGE=loop trains on
#                those rows
#   STAGE=rows   (rl.sampler sglang, rl.rows; the data of chunked_training.retrofit)
#                the start model's own answers to rl.max_rounds x rl.prompts_per_round
#                pool prompts from rl.first_prompt, every one a row of rl.rows
#
# colocated. One SGLang sampler service per GPU (scripts/rl_sglang.py serve) and the
# trainer (scripts/rl_persistent.py) on the same GPUs, alternating; the update, the
# run's name and its directories are the staged loop's, so either continues the
# other's run. The GPUs' used memory is logged every 0.5 s (nvidia-smi).
#   1. the start policy exported under the hand-off directory and the services started
#      on it; each releases its memory: "SERVICES RELEASED used GiB [...]"
#   2. the fit (skipped once passed for the run): one optimizer step of the trainer on
#      worst-case rows beside the released services, then each service's sampling probe
#      beside the trainer's resident state: "FIT train|probe peak used GiB [...]",
#      "FIT PASS|FAIL (margin MARGIN_GIB)"; a FAIL stops before the run. FIT_ROWS: the
#      sampled rows whose text fills the worst-case rows (an arm with an eviction policy)
#   3. STAGE=loop: the run, then "MEMORY sample|train peak used GiB [...]"
#   STAGE=fit (default) stops after 2.
#
# Environment (every one optional):
#   CONFIG      the training config (default: the RefMem arm's; colocated: the dense arm's)
#   GPUS        the processes (default 4); CUDA_VISIBLE_DEVICES names the devices
#   RL_ROOT     rows, statistics and logs go under $RL_ROOT/<run> (default outputs/rl)
#   RL_BIG      checkpoints, exports and kept students under $RL_BIG/<run> (default $RL_ROOT)
#   RUN_TAG     <run> is the config's hf_trainer.run_name, with -$RUN_TAG when set
#   JOB         this start's name in log files (default: $SLURM_JOB_ID when set, else local)
#   TRAIN_ENV   a command prefix that runs its arguments in the training environment
#   SGLANG_ENV  the same for the SGLang environment (rl.sampler sglang)
#               (both default to this shell's environment; a prefix keeps the working
#               directory, passes standard input and sees the same paths)
#   WANDB       1 (default) reports to Weights & Biases (run id <run>, resumed; log in
#               first), 0 does not; WANDB_ENTITY, WANDB_PROJECT (default atom)
#   MARGIN_GIB  colocated: the memory each GPU must keep free in the fit (default 4)
#   HANDOFF_ROOT  colocated: where the weights for the services go (default /dev/shm)
#
# Not done here: installing the package (pip install -e ".[golongrl]" in the training
# environment; rl.sampler sglang: SGLang's own environment, with the golongrl extra's
# packages for a memagent config), fetching the base model into the Hugging Face
# cache (the loop runs with HF_HUB_OFFLINE=1), thread and cache-directory settings.
# One staged run per checkout at a time: the trainer's dataset cache is a link in the
# checkout (atom/training/datasets_cache) that each iteration points at its own directory.
set -euo pipefail
cd "$(dirname "$0")/.."
ATOM="$PWD"
MODE="${1:-}"
case "$MODE" in pool|staged|colocated) ;; *) echo "usage: bash scripts/rl_loop.sh pool|staged|colocated  (CONFIG, STAGE, GPUS, ... in the environment)"; exit 1;; esac
GPUS="${GPUS:-4}" JOB="${JOB:-${SLURM_JOB_ID:-local}}" WANDB="${WANDB:-1}"
RL_ROOT="${RL_ROOT:-$ATOM/outputs/rl}"; RL_BIG="${RL_BIG:-$RL_ROOT}"
TRAIN_ENV="${TRAIN_ENV:-}" SGLANG_ENV="${SGLANG_ENV:-}"

train() {  # a command in the training environment
  $TRAIN_ENV env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$@"
}
sglang() {  # GPU index, a command in the SGLang environment
  local gpu="$1"; shift
  $SGLANG_ENV env -u PYTORCH_CUDA_ALLOC_CONF HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    CUDA_VISIBLE_DEVICES="${DEVS[$gpu]}" PYTHONPATH="$ATOM${PYTHONPATH:+:$PYTHONPATH}" "$@"
}
wandb_vars() {  # WANDB_VARS: the run's Weights & Biases variables for env, its files under $1
  WANDB_VARS=(-u WANDB_RUN_ID)
  [ "$WANDB" = 1 ] || return 0
  WANDB_VARS=(WANDB_PROJECT="${WANDB_PROJECT:-atom}" WANDB_RUN_ID="$RUN" WANDB_RESUME=allow WANDB_DIR="$1")
  [ -z "${WANDB_ENTITY:-}" ] || WANDB_VARS+=(WANDB_ENTITY="$WANDB_ENTITY")
}

if [ "$MODE" = pool ]; then
  CONFIG="${CONFIG:-configs/qwen3_4b_rl_mw_160k.yaml}"
  echo "=== RL DATA golongrl config $CONFIG ==="
  test -f "$CONFIG" || { echo "FATAL $CONFIG missing"; exit 1; }
  train python scripts/rl_data.py golongrl --config "$CONFIG" --workers 8
  echo "RL DATA golongrl DONE"
  exit 0
fi

IFS=, read -ra DEVS <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((GPUS - 1)))}"
[ "${#DEVS[@]}" -ge "$GPUS" ] || { echo "FATAL ${#DEVS[@]} visible GPUs < GPUS=$GPUS"; exit 1; }
ENVFILE="$RL_ROOT/.env-$JOB-$$"  # this start's own: starts of several configs may share RL_ROOT and JOB
mkdir -p "$RL_ROOT"

if [ "$MODE" = staged ]; then
  CONFIG="${CONFIG:-configs/qwen3_4b_rl_mw_160k.yaml}" STAGE="${STAGE:-loop}"
  case "$STAGE" in loop|pilot|rows) ;; *) echo "FATAL STAGE=$STAGE"; exit 1;; esac
  echo "=== RL $STAGE config $CONFIG gpus $GPUS ==="
  test -f "$CONFIG" || { echo "FATAL $CONFIG missing"; exit 1; }

  # the config's values, checked once
  train env CONFIG="$CONFIG" ENVFILE="$ENVFILE" GPUS="$GPUS" STAGE="$STAGE" python - <<'PY'
import os, shlex, sys, tomllib, yaml
sys.path.insert(0, "scripts")
import rl_rollout
cfg = yaml.safe_load(open(os.environ["CONFIG"]))
rl = rl_rollout.rl_settings(cfg)
gpus = int(os.environ["GPUS"])
assert rl["global_batch"] % gpus == 0, (rl["global_batch"], gpus)
from huggingface_hub import try_to_load_from_cache
base = rl["base_model"]
for name in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"):
    assert isinstance(try_to_load_from_cache(base, name), str), f"{base} {name} is not in the HF cache"
steps = rl["groups"] * rl["samples_per_prompt"] // rl["global_batch"]
assert cfg["hf_trainer"]["save_steps"] == steps, ("save_steps must be one iteration", cfg["hf_trainer"]["save_steps"], steps)
values = {"RUN_NAME": cfg["hf_trainer"]["run_name"], "ARM": rl["arm"], "STEPS": steps, "ITERS": rl["iterations"], "ROUNDS": rl["max_rounds"],
          "START": cfg["model"]["name"], "POOL": rl["pool"], "SEED": rl["seed"],
          "KEEP": ",".join(str(k) for k in rl["keep_iterations"]),
          "DIAG_EVERY": int(rl.get("diagnostic_every", 0)), "DIAG_ROWS": int(rl.get("diagnostic_rows", 8)),
          "SAMPLER": rl["sampler"], "LORA": int(cfg["chunked_training"].get("lora_enabled", True)),
          "ROLLOUT": "scripts/rl_memagent.py" if "memagent" in cfg else "scripts/rl_rollout.py",
          "REWARD_PACKAGES": ",".join(tomllib.load(open("pyproject.toml", "rb"))["project"]["optional-dependencies"]["golongrl"]),
          "REWARD": rl.get("reward") or "default", "FIRST": int(rl.get("first_prompt", 0)), "ROWS": rl.get("rows") or "", "BASE": base}
open(os.environ["ENVFILE"], "w").write("".join(f"{k}={shlex.quote(str(v))}\n" for k, v in values.items()))
print("config:", values)
PY
  # shellcheck disable=SC1090
  source "$ENVFILE"; rm -f "$ENVFILE"
  RUN="${RUN_NAME}${RUN_TAG:+-$RUN_TAG}"
  RUNROOT="$RL_ROOT/$RUN"; BIG="$RL_BIG/$RUN"; OUTDIR="$BIG/outputs"
  mkdir -p "$RUNROOT" "$OUTDIR"
  train test -s "$POOL" || { echo "FATAL pool missing: $POOL (bash scripts/rl_loop.sh pool first)"; exit 1; }
  # the rule rewards' packages (the package's golongrl extra), where the rewards run
  REWARD_CHECK="import importlib; [importlib.import_module(m) for m in ('jieba', 'rouge', 'pytrec_eval', 'math_verify')]"
  if [ "$REWARD" = golongrl ]; then
    if [ "$ROLLOUT" = scripts/rl_memagent.py ]; then sglang 0 python3 -c "$REWARD_CHECK"; else train python -c "$REWARD_CHECK"; fi \
      || { echo "FATAL the rule rewards' packages are missing (${REWARD_PACKAGES//,/ })"; exit 1; }
  fi
  # the trainer's dataset cache is the iteration's (the cleanup below removes it with the iteration)
  CACHE_LINK="$ATOM/atom/training/datasets_cache"
  [ ! -e "$CACHE_LINK" ] || [ -L "$CACHE_LINK" ] || { echo "FATAL $CACHE_LINK is a directory: the loop links each iteration's cache there; move it away"; exit 1; }

  latest_step() {
    local last=0 d n
    for d in "$OUTDIR"/checkpoint-*; do
      [ -d "$d" ] || continue
      n="${d##*checkpoint-}"; [[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -gt "$last" ] && last="$n"
    done
    echo "$last"
  }

  sample_round() {  # iteration dir, model dir, cursor, round: the repo's sampler (rl.sampler atom), a process per GPU
    local it="$1" model="$2" cursor="$3" round="$4" pids=() i rc=0
    # the processes claim batches of the round; claims left by an earlier, interrupted start are void
    rm -f "$it"/claim-r"$round"-b*
    for ((i = 0; i < GPUS; i++)); do
      train env HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES="${DEVS[$i]}" \
        python scripts/rl_rollout.py sample --config "$CONFIG" --model "$model" --iter-dir "$it" --cursor "$cursor" --round "$round" --shard "$i" --num-shards "$GPUS" \
        > "$it/sample-r$round-s$i.log" 2>&1 &
      pids+=($!)
    done
    for i in "${!pids[@]}"; do wait "${pids[$i]}" || { rc=1; echo "sample shard $i failed: $it/sample-r$round-s$i.log"; }; done
    return $rc
  }
  sample_stream() {  # rl.sampler sglang: the iteration streamed, every round it needs (the round argument unused)
    local it="$1" model="$2" cursor="$3" launch="$JOB-$(date +%s)" pids=() i rc=0 rpid
    # an earlier, interrupted start's claims are void; its finished prompts stay sampled
    rm -rf "$it/claims" "$it/SAMPLED"
    train env HF_HUB_OFFLINE=1 python scripts/rl_rollout.py reward --config "$CONFIG" --iter-dir "$it" --launch "$launch" \
      > "$it/reward-$launch.log" 2>&1 &
    rpid=$!
    for ((i = 0; i < GPUS; i++)); do
      sglang "$i" python3 scripts/rl_rollout.py sample --config "$CONFIG" --model "$model" --iter-dir "$it" --cursor "$cursor" --shard "$i" --num-shards "$GPUS" --launch "$launch" \
        > "$it/sample-s$i-$launch.log" 2>&1 &
      pids+=($!)
    done
    for i in "${!pids[@]}"; do wait "${pids[$i]}" || { rc=1; echo "sample shard $i failed: $it/sample-s$i-$launch.log"; }; done
    touch "$it/SAMPLED"
    wait "$rpid" || { rc=1; echo "rewarder failed: $it/reward-$launch.log"; }
    return $rc
  }
  sample_memagent() {  # the iteration's conversations streamed through SGLang, a process per GPU rewarding its own prompts
    local it="$1" model="$2" cursor="$3" launch="$JOB-$(date +%s)" pids=() i rc=0
    rm -rf "$it/claims"  # an earlier, interrupted start's claims are void; its finished prompts stay sampled
    for ((i = 0; i < GPUS; i++)); do
      sglang "$i" python3 scripts/rl_memagent.py sample --config "$CONFIG" --model "$model" --iter-dir "$it" --cursor "$cursor" --shard "$i" --num-shards "$GPUS" --launch "$launch" \
        > "$it/sample-s$i-$launch.log" 2>&1 &
      pids+=($!)
    done
    for i in "${!pids[@]}"; do wait "${pids[$i]}" || { rc=1; echo "sample shard $i failed: $it/sample-s$i-$launch.log"; }; done
    return $rc
  }
  SAMPLE=sample_round; PASSES="$ROUNDS"
  if [ "$SAMPLER" = sglang ]; then SAMPLE=sample_stream; PASSES=1; fi  # a stream samples the rounds it needs at once
  if [ "$ROLLOUT" = scripts/rl_memagent.py ]; then SAMPLE=sample_memagent; fi

  while :; do
    LAST=$(latest_step)
    [ $((LAST % STEPS)) -eq 0 ] || { echo "FATAL latest checkpoint $LAST is not a whole iteration of $STEPS steps"; exit 1; }
    K=$((LAST / STEPS))
    for f in "$RUNROOT"/iter-*/FIRST_STEP_FAILED; do
      [ -e "$f" ] && { echo "FATAL $f: the sampler and the trainer disagreed; the checkpoints after it trained on those rollouts"; cat "$f"; exit 1; }
    done
    for j in ${KEEP//,/ }; do
      [ "$j" -le "$K" ] || continue
      KEPT="$BIG/keep/student-iter$(printf %04d "$j")"
      [ -d "$KEPT" ] && continue
      CK="$OUTDIR/checkpoint-$((STEPS * j))"
      [ -d "$CK" ] || { echo "FATAL the kept student of iteration $j is lost: $CK no longer exists"; exit 1; }
      mkdir -p "$BIG/keep"
      train env ATOM_DISABLE_CORE_COMPILE=1 HF_HUB_OFFLINE=1 \
        python -m models.qwen3.extract --config "$CONFIG" --checkpoint "$CK" --output "$KEPT" $([ "$LORA" = 1 ] && echo --keep_adapter || true)
      echo "KEPT iteration $j: $KEPT"
    done
    for d in "$RUNROOT"/iter-*; do
      [ -d "$d" ] || continue
      n=$((10#${d##*iter-}))
      [ "$n" -le $((K - 2)) ] && rm -rf "$d/rows.jsonl" "$d/targets" "$d"/samples-r*-s*.jsonl "$d/datasets_cache" "$d/hf_datasets_cache"
    done
    [ "$K" -lt "$ITERS" ] || { echo "RL LOOP DONE: $K iterations, checkpoint-$LAST"; break; }
    IT=$(printf "%s/iter-%04d" "$RUNROOT" "$K"); mkdir -p "$IT"
    PREV=$(printf "%s/iter-%04d" "$RUNROOT" $((K - 1)))
    CURSOR="$FIRST"; [ "$K" -eq 0 ] || CURSOR=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['cursor_next'])" "$PREV/stats.json")
    echo "=== ITERATION $K (checkpoint-$LAST, cursor $CURSOR) $(date -u +%FT%TZ) ==="
    MODEL="$BIG/sampler-$(printf %04d "$K")"
    if [ ! -s "$IT/rows.jsonl" ]; then
      if [ ! -d "$MODEL" ]; then
        SOURCE=(--model "$START")
        [ "$K" -eq 0 ] || SOURCE=(--checkpoint "$OUTDIR/checkpoint-$LAST")
        train env HF_HUB_OFFLINE=1 python scripts/rl_rollout.py export --config "$CONFIG" "${SOURCE[@]}" --out "$MODEL"
      fi
      if [ "$STAGE" != loop ] && [ "$SAMPLER" = sglang ] && [ "$ROLLOUT" = scripts/rl_rollout.py ]; then
        # the sampler's engine on one GPU first (stop tokens, an abort, a weight reload): its PASS / FAIL lines
        sglang 0 python3 scripts/rl_sglang.py check --config "$CONFIG" --model "$MODEL" > "$IT/sglang-check.log" 2>&1 \
          || { tail -30 "$IT/sglang-check.log"; echo "FATAL SGLang check: $IT/sglang-check.log"; exit 1; }
        grep -a "SGLANG CHECK" "$IT/sglang-check.log" || true
      fi
      if [ "$STAGE" = rows ]; then
        [ "$SAMPLER" = sglang ] && [ -n "$ROWS" ] || { echo "FATAL STAGE=rows needs rl.sampler sglang and rl.rows"; exit 1; }
        $SAMPLE "$IT" "$MODEL" "$CURSOR" 0 || { echo "FATAL sampling the rows"; exit 1; }
        train python scripts/rl_rollout.py rows --config "$CONFIG" --iter-dir "$IT" --cursor "$CURSOR" --out "$ROWS"
        rm -rf "$MODEL"
        break
      fi
      BUILT=0
      for ((R = 0; R < PASSES; R++)); do
        $SAMPLE "$IT" "$MODEL" "$CURSOR" "$R" || { echo "FATAL sampling iteration $K round $R"; exit 1; }
        wandb_vars "$IT"
        set +e
        train env "${WANDB_VARS[@]}" \
          python "$ROLLOUT" build --config "$CONFIG" --iter-dir "$IT" --cursor "$CURSOR" --wandb-step "$LAST" --multiple "$GPUS"
        RC=$?; set -e
        if [ "$RC" -eq 0 ]; then BUILT=1; break; fi
        [ "$RC" -eq 3 ] || { echo "FATAL build iteration $K rc $RC"; exit 1; }
      done
      [ "$BUILT" -eq 1 ] || { echo "FATAL iteration $K: too few informative groups after $ROUNDS rounds"; exit 1; }
    fi
    if [ "$STAGE" = pilot ]; then
      python3 -c "import json, sys; s = json.load(open(sys.argv[1])); print('PILOT', {k: s.get(k) for k in ('rounds', 'informative', 'sampled_prompts', 'aborted', 'reward_mean', 'capped_frac', 'completion_tokens_mean')})" "$IT/stats.json"
      echo "PILOT DONE iteration $K: $IT/stats.json"
      break
    fi
    rm -rf "$MODEL"
    # the compiled eviction core (the atom.core default; ATOM_DISABLE_CORE_COMPILE=1 in the
    # environment selects eager): the sweep and the reverse pass of the exact carry gradient share
    # the graph of the retention maths and the first step asserts that the reverse reproduces the
    # sweep (dms_exact_kv_mismatch 0)
    mkdir -p "$IT/datasets_cache" && ln -sfn "$IT/datasets_cache" "$CACHE_LINK"
    CFG="$IT/train-config.yaml"
    wandb_vars "$IT"
    TRAINING=(train env "${WANDB_VARS[@]}" HF_HUB_OFFLINE=1 HF_DATASETS_CACHE="$IT/hf_datasets_cache")
    "${TRAINING[@]}" python "$ROLLOUT" config --config "$CONFIG" --iter-dir "$IT" --iteration "$K" --gpus "$GPUS" --out "$CFG" --output-dir "$OUTDIR" $([ "$WANDB" = 1 ] && echo --wandb || true)
    "${TRAINING[@]}" python -m models.qwen3.train --config "$CFG" --prepare-dataset-only > "$IT/data-prep.log" 2>&1 || { tail -40 "$IT/data-prep.log"; echo "FATAL data prep"; exit 1; }
    "${TRAINING[@]}" accelerate launch --num_processes "$GPUS" --num_machines 1 -m models.qwen3.train --config "$CFG" > "$IT/train.log" 2>&1 || { tail -60 "$IT/train.log"; echo "FATAL training"; exit 1; }
    train python - "$OUTDIR" "$K" "$STEPS" "$IT" <<'PY'
import json, math, sys
out, k, steps, it = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
state = json.load(open(f"{out}/checkpoint-{steps * (k + 1)}/trainer_state.json"))
logs = [h for h in state["log_history"] if steps * k < h.get("step", -1) <= steps * (k + 1) and "loss" in h]
assert len(logs) == steps, ("logged steps", len(logs), steps)
bad = [h["step"] for h in logs if not all(math.isfinite(v) for v in h.values() if isinstance(v, float))]
assert not bad, ("non-finite metrics at steps", bad)
def mean(key):
    return sum(h[key] for h in logs) / len(logs)
first_step, last_step = logs[0]["step"], logs[-1]["step"]
ratio, clip, gap, ent = mean("gl_pg_ratio_mean"), mean("gl_pg_clip_frac"), mean("gl_pg_logp_mismatch"), mean("gl_token_entropy")
print(f"ITERATION {k} TRAINED steps {first_step}-{last_step} pg_ratio {ratio:.4f} clip {clip:.4f} logp_gap {gap:.4f} entropy {ent:.4f}")
r1, g1 = logs[0]["gl_pg_ratio_mean"], logs[0]["gl_pg_logp_mismatch"]
ok = abs(r1 - 1) < 0.05 and g1 < 0.1
line = f"FIRST STEP of iteration {k} (step {first_step}) sampler vs trainer: ratio {r1:.4f} gap {g1:.4f}"
print(line, "PASS" if ok else "FAIL")
if not ok:
    open(f"{it}/FIRST_STEP_FAILED", "w").write(line + "\n")
    sys.exit(4)
PY
    if [ "$DIAG_EVERY" -gt 0 ] && [ $(((K + 1) % DIAG_EVERY)) -eq 0 ]; then
      CK="$OUTDIR/checkpoint-$((STEPS * (K + 1)))"
      "${TRAINING[@]}" env CUDA_VISIBLE_DEVICES="${DEVS[0]}" \
        python scripts/exact_gradient_check.py --config "$IT/train-config.yaml" --checkpoint "$CK" --rows "$DIAG_ROWS" --out "$IT/gradcheck.json" --wandb-step "$((STEPS * (K + 1)))" > "$IT/gradcheck.log" 2>&1 \
        || { tail -30 "$IT/gradcheck.log"; echo "WARN gradient diagnostic of iteration $K failed"; }
      grep -a "^RESULT gradcheck" "$IT/gradcheck.log" || true
    fi
  done
  exit 0
fi

# colocated
CONFIG="${CONFIG:-configs/qwen3_4b_rl_dense_160k.yaml}" STAGE="${STAGE:-fit}" MARGIN_GIB="${MARGIN_GIB:-4}"
case "$STAGE" in fit|loop) ;; *) echo "FATAL STAGE=$STAGE"; exit 1;; esac
echo "=== RL colocated $STAGE config $CONFIG gpus $GPUS ==="
test -f "$CONFIG" || { echo "FATAL $CONFIG missing"; exit 1; }

train env CONFIG="$CONFIG" ENVFILE="$ENVFILE" GPUS="$GPUS" STAGE="$STAGE" python - <<'PY'
import os, shlex, sys, yaml
sys.path.insert(0, "scripts")
import rl_rollout
cfg = yaml.safe_load(open(os.environ["CONFIG"]))
rl = rl_rollout.rl_settings(cfg)
assert rl["sampler"] == "sglang", "the colocated loop samples through SGLang (rl.sampler sglang)"
assert rl["global_batch"] % int(os.environ["GPUS"]) == 0, (rl["global_batch"], os.environ["GPUS"])
from huggingface_hub import try_to_load_from_cache
base = rl["base_model"]
for name in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"):
    assert isinstance(try_to_load_from_cache(base, name), str), f"{base} {name} is not in the HF cache"
values = {"RUN_NAME": cfg["hf_trainer"]["run_name"], "START": cfg["model"]["name"], "POOL": rl["pool"],
          "REWARD": rl.get("reward") or "default", "FRACTION": rl["sglang_mem_fraction_colocated"],
          "READ_ONCE": int(rl["sglang_read_once_colocated"]), "FUSED": int(rl["sglang_fused"])}
open(os.environ["ENVFILE"], "w").write("".join(f"{k}={shlex.quote(str(v))}\n" for k, v in values.items()))
print("config:", values)
PY
# shellcheck disable=SC1090
source "$ENVFILE"; rm -f "$ENVFILE"
RUN="${RUN_NAME}${RUN_TAG:+-$RUN_TAG}"
RUNROOT="$RL_ROOT/$RUN"; BIG="$RL_BIG/$RUN"; OUTDIR="$BIG/outputs"
mkdir -p "$RUNROOT" "$OUTDIR"
train test -s "$POOL" || { echo "FATAL pool missing: $POOL (bash scripts/rl_loop.sh pool first)"; exit 1; }
[ "$REWARD" != golongrl ] || train python -c "import importlib; [importlib.import_module(m) for m in ('jieba', 'rouge', 'pytrec_eval', 'math_verify')]" \
  || { echo "FATAL the rule rewards' packages are missing (pip install -e \".[golongrl]\")"; exit 1; }
HANDOFF="${HANDOFF_ROOT:-/dev/shm}/atom-$RUN-$JOB"  # the weights for the services, in node memory
mkdir -p "$HANDOFF" 2>/dev/null || true
train touch "$HANDOFF/probe" 2>/dev/null || true
if [ ! -e "$HANDOFF/probe" ]; then  # no node memory the training environment shares: the hand-off through the run's directory
  rm -rf "$HANDOFF" 2>/dev/null || true; HANDOFF="$RUNROOT/handoff-$JOB"; mkdir -p "$HANDOFF"
  echo "NOTE ${HANDOFF_ROOT:-/dev/shm} is not shared with the training environment: the weights go through $HANDOFF"
fi
rm -f "$HANDOFF/probe"
MEMLOG="$RUNROOT/gpu-memory-$JOB.log"
SERVICES=()

stop_all() {
  touch "$RUNROOT/STOP"
  for p in ${SERVICES[@]+"${SERVICES[@]}"}; do
    for _ in $(seq 120); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
    kill "$p" 2>/dev/null || true
  done
  [ -z "${MONITOR:-}" ] || kill "$MONITOR" 2>/dev/null || true
  rm -rf "$HANDOFF"
}
trap stop_all EXIT

GPULIST="$(IFS=,; echo "${DEVS[*]:0:$GPUS}")"
gib() {  # the GPUs' memory.used or memory.total now, GiB
  nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits -i "$GPULIST" | awk '{printf "%.1f ", $1 / 1024}'
}
peaks() {  # the GPUs' peak used memory (GiB) in the memory log between two times
  python3 - "$MEMLOG" "$1" "$2" <<'PY'
import sys
path, lo, hi = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
peak = None
for line in open(path):
    t, *used = line.split()
    if lo <= float(t) <= hi and used:
        used = [int(u) / 1024 for u in used]
        peak = used if peak is None else [max(a, b) for a, b in zip(peak, used)]
print(" ".join(f"{p:.1f}" for p in (peak or [])))
PY
}
TOTAL="$(gib memory.total)"
(while :; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPULIST" | tr '\n' ' ')"; sleep 0.5; done) >> "$MEMLOG" 2>/dev/null &
MONITOR=$!

# hand-shake files of an earlier start: an iteration not built is sampled again (its finished prompts kept)
for d in "$RUNROOT"/iter-*; do
  [ -d "$d" ] && [ ! -e "$d/BUILT" ] && rm -rf "$d/WEIGHTS" "$d"/SAMPLED* "$d"/FAILED* "$d/claims" "$d/DATA"
done
rm -f "$RUNROOT/STOP" "$RUNROOT"/READY-s*

# 1. the services on the start policy, each releasing its memory
train env HF_HUB_OFFLINE=1 python scripts/rl_rollout.py export --config "$CONFIG" --model "$START" --out "$HANDOFF/start"
for ((i = 0; i < GPUS; i++)); do
  sglang "$i" python3 scripts/rl_sglang.py serve --config "$CONFIG" --run-root "$RUNROOT" --model "$HANDOFF/start" --shard "$i" \
    > "$RUNROOT/serve-s$i-$JOB.log" 2>&1 &
  SERVICES+=($!)
done
until [ "$(ls "$RUNROOT"/READY-s* 2>/dev/null | wc -l)" -ge "$GPUS" ]; do
  for i in "${!SERVICES[@]}"; do
    kill -0 "${SERVICES[$i]}" 2>/dev/null || { tail -30 "$RUNROOT/serve-s$i-$JOB.log"; echo "FATAL sampler service $i died: $RUNROOT/serve-s$i-$JOB.log"; exit 1; }
  done
  sleep 5
done
sleep 2
echo "SERVICES RELEASED used GiB $(gib memory.used)of $TOTAL(memory fraction $FRACTION, read once $READ_ONCE, fused $FUSED)"
grep -ah "SERVE shard" "$RUNROOT"/serve-s*-"$JOB".log || true

TRAIN=(env HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false accelerate launch --num_processes "$GPUS" --num_machines 1 scripts/rl_persistent.py
       --config "$CONFIG" --run-root "$RUNROOT" --output-dir "$OUTDIR" --handoff "$HANDOFF" --keep-dir "$BIG/keep")

# 2. the trainer's worst-case step beside the released services, then the services' sampling probe
#    beside the trainer's resident state
if [ ! -e "$RUNROOT/FIT_PASS" ]; then
  rm -f "$RUNROOT/fit/phases.log"
  set +e
  train env -u WANDB_RUN_ID "${TRAIN[@]}" --fit --probe-model "$HANDOFF/start" ${FIT_ROWS:+--fit-rows "$FIT_ROWS"} > "$RUNROOT/fit-$JOB.log" 2>&1
  rc=$?; set -e
  sleep 1
  grep -a "^FIT rank" "$RUNROOT/fit-$JOB.log" || tail -30 "$RUNROOT/fit-$JOB.log"
  grep -a "^PROFILE" "$RUNROOT/fit-$JOB.log" || true
  grep -ah "SERVE shard .*probe" "$RUNROOT"/serve-s*-"$JOB".log || true
  grep -ah "^ATOM MEMORY" "$RUNROOT"/serve-s*-"$JOB".log || true  # each service's rounds (sglang_atom.plugin.memory_report)
  verdict=PASS
  for phase in train probe; do
    window=$(python3 -c "import sys; m = dict((p, t) for t, p in (l.split() for l in open(sys.argv[1]))); \
print(m.get(sys.argv[2], ''), m.get({'train': 'probe', 'probe': 'end'}[sys.argv[2]], ''))" "$RUNROOT/fit/phases.log" "$phase" 2>/dev/null || true)
    # shellcheck disable=SC2086
    set -- $window
    peak=""
    if [ "$#" -eq 2 ]; then
      end=$((${2%.*} + 1))  # the memory log's whole seconds: through the second after the phase ends
      # the training's window stops a second short of the probe mark, when the services take their memory back
      [ "$phase" = probe ] || end=$((${2%.*} - 1 > ${1%.*} ? ${2%.*} - 1 : ${1%.*}))
      peak="$(peaks "${1%.*}" "$end")"
    fi
    ok=$(python3 -c "import sys; p, t = [float(x) for x in sys.argv[1].split()], [float(x) for x in sys.argv[2].split()]; \
print('PASS' if p and all(a <= b - float(sys.argv[3]) for a, b in zip(p, t)) else 'FAIL')" "$peak" "$TOTAL" "$MARGIN_GIB")
    [ "$ok" = PASS ] || verdict=FAIL
    echo "FIT $phase peak used GiB ${peak:-none} of $TOTAL: $ok"
    [ "$phase" != probe ] || [ -z "$peak" ] || python3 -c "import sys; print('FIT headroom while sampling GiB', ' '.join(f'{float(t) - float(p):.1f}' for p, t in zip(sys.argv[1].split(), sys.argv[2].split())), '(memory fraction', sys.argv[3] + ')')" "$peak" "$TOTAL" "$FRACTION"
  done
  [ "$rc" -eq 0 ] || verdict=FAIL
  echo "FIT $verdict (margin $MARGIN_GIB GiB, the fit's exit $rc): $RUNROOT/fit-$JOB.log"
  [ "$verdict" = PASS ] || { echo "FATAL the colocation does not fit (the trainer's step beside the released services, or the services' sampling beside the trainer)"; exit 1; }
  touch "$RUNROOT/FIT_PASS"
fi
rm -rf "$HANDOFF/start"
if [ "$STAGE" = fit ]; then echo "FIT DONE"; exit 0; fi

# 3. the run
began=$(date +%s)
wandb_vars "$RUNROOT"
set +e
train env "${WANDB_VARS[@]}" "${TRAIN[@]}" $([ "$WANDB" = 1 ] && echo --wandb || true) > "$RUNROOT/train-$JOB.log" 2>&1
rc=$?; set -e
grep -a "^=== ITERATION\|^ITERATION\|^FIRST STEP\|^SAMPLED\|^KEEP\|^KEPT\|^RL LOOP DONE\|^FATAL" "$RUNROOT/train-$JOB.log" || true
# the GPUs' peak used memory while the services sample (the trainer resident) and while it trains
python3 - "$RUNROOT/phases.log" "$MEMLOG" "$began" "$TOTAL" "$FRACTION" <<'PY' || true
import sys
phases, memlog, began, total, fraction = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4].split(), sys.argv[5]
marks = [(float(t), p) for t, p, _k in (line.split() for line in open(phases)) if float(t) >= began]
spans = [(a, b, p) for (a, p), (b, _) in zip(marks, marks[1:]) if p in ("sample", "train")]
peak = {"sample": None, "train": None}
for line in open(memlog):
    t, *used = line.split()
    for a, b, p in spans:
        if a <= float(t) <= b and used:
            used_gib = [int(u) / 1024 for u in used]
            peak[p] = used_gib if peak[p] is None else [max(x, y) for x, y in zip(peak[p], used_gib)]
for p, v in peak.items():
    print(f"MEMORY {p} peak used GiB", " ".join(f"{x:.1f}" for x in v) if v else "none", "of", " ".join(total))
if peak["sample"]:
    print("MEMORY headroom while sampling GiB", " ".join(f"{float(t) - x:.1f}" for x, t in zip(peak["sample"], total)),
          f"(memory fraction {fraction})")
PY
[ "$rc" -eq 0 ] || { tail -40 "$RUNROOT/train-$JOB.log"; echo "FATAL the colocated loop exited $rc: $RUNROOT/train-$JOB.log"; exit "$rc"; }
