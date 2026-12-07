# Agent and contributor guide

This file contains the conventions of this repository, for developers and coding agents. You can find details about the library, setup and every command in `README.md`; how the code fits together and how to extend it in `EXTENDING.md`; the evaluation protocol in `atom/atom/eval/EVAL_GUIDE.md`.

## Orientation

- All commands run from `atom/` (the directory with `pyproject.toml`). The README's "Repository structure" is the file map.
- Names: `mw` is multi-window eviction (refreshable memory, RefMem), `sw` is one-shot eviction ("single window", not sliding window), `dense` is no eviction, `fw` is the fixed-policy model of the training-free baselines (not trained), `memagent` is text compaction (MemAgent-style).
- The stages: retrofit at 32K (`configs/qwen3_4b_{mw,sw}_c32768_*`), retrofit continued at 160K (`configs/qwen3_4b_{mw,sw}_c163840_law*`), RL at 160K (`configs/qwen3_4b_rl_*`).
- Most training and evaluation code needs a GPU and the NVIDIA PyTorch container listed in the README. The test suite runs on a CPU.

```bash
pip install -e ".[test]"
pytest -n 4            # default tier (minutes on a laptop CPU)
pytest -m slow -n 4    # training steps, RL iterations, scripts end to end
```

## Conventions

- **Branches.** Work on a branch of your own and open a pull request.
- **Tests travel with the change.** New behaviour should be paired with a test in the tier that fits it best.
- **Gate convention.** A positive gate logit means evict, a negative one keep.
- **Names.** `dms_` config keys, parameter names and saved model names are kept as they are: trained checkpoints are loaded using them.
- **Pinned dependencies.** `transformers`, `datasets`, `accelerate` and `peft` are pinned in `pyproject.toml`. The modelling code subclasses their classes, so a version bump is a change of its own.
- **Launchers.** A launcher for a scheduler or a container goes around `scripts/train.sh` and `scripts/rl_loop.sh` (`TRAIN_ENV`, `SGLANG_ENV`), not into them.
- **Licence headers.** New files should carry the Apache-2.0 header used across the tree. Code ported from another project should keep its notice and be listed in `NOTICE`.

## Where to start for common tasks

- A new model family, dataset or prompt pool: `EXTENDING.md`.
- A new evaluation task: `atom/atom/eval/EVAL_GUIDE.md`.
