# Evaluation guide

This guide explains what the long-context evaluation measures and the main choices behind it. The commands to run it are in the README, under "Evaluation".

## Tasks

| Task | Benchmark | Score |
|---|---|---|
| `golong_docmath` | DocMath-Eval testmini, 4 subsets (800 items) | rule-based match or judge (whichever is higher) |
| `golong_lbv2` | LongBench v2 (503) | the letter after the first `ANSWER:` |
| `golong_frames` | FRAMES (824) | rule-based match or judge (whichever is higher) |
| `golong_mrcr` | MRCR up to 128K tokens (1,500) | text similarity to the reference answer |
| `golong_corpusqa` | CorpusQA 128K (329) | judge |
| `golong_lbv1qa` | LongBench v1 QA, 5 subsets (1,000) | judge, averaged per subset |
| `golong_mrcr_128k_512k` | MRCR from 128K to 512K tokens | text similarity to the reference answer |
| `golong_mrcr_512k_1m` | MRCR from 512K to 1M tokens | text similarity to the reference answer |

The prompts, input cuts, answer extraction and scorers follow [GoLongRL (arXiv:2605.19577)](https://arxiv.org/abs/2605.19577), whose RL training showed clear gains on these tasks.

## Settings

- **Sampling.** Temperature 0.7, top-p 0.95, and the model's own top-k (20 for Qwen3, and 20 if the model sets none).
- **Length.** An answer can have up to 51,200 new tokens, and the prompt and answer together at most 182,272 tokens. The two long MRCR tasks raise this to 524,288 and 1,048,576 tokens by extending the context with YaRN (factors 2 and 4 over 262,144 tokens), so each one runs as a separate job.
- **Long prompts.** DocMath and LongBench v2 keep at most 131,000 tokens of the prompt, cutting text from the middle, and MRCR cuts long conversations in the same way. If a prompt still leaves less room than the answer budget, the answer gets the room that is left.
- **Data.** The datasets are downloaded at fixed versions and checked against sha256 hashes, so every run sees the same items. They are kept as released: 30 of the 824 FRAMES items have no context.

## Results

Each model, task and seed gets one JSON file. `overall.golong` contains the score, `predictions` the score of each item, and `<result>.tokens.npz` the generated token ids. It is advisable to report the capped share next to every accuracy, i.e., the share of answers that reached the token limit.

## Judge

DocMath, FRAMES, CorpusQA and LongBench v1 QA need an LLM judge, which runs after generation (`atom.eval.golong_judge`). Until then, their result files hold only a rule-based part of the score, or no score at all. The judge can be any model behind an OpenAI-compatible endpoint (`--model`, `--base-url`), where the default is a Gemini model. It runs at temperature 0 with up to 16,384 output tokens, so a judge that reasons first still has room for its verdict. A verdict cut off at that limit counts as unjudged, not as wrong. For FRAMES, the judge sees the whole prompt, including the documents.

## Serving

`atom.eval.golong_sglang` runs the full-memory model on standard SGLang and the compressed models through the `sglang_atom` plugin. All the requests of a task are sent at once, and SGLang automagically determines the batch size. Besides the scores, each result file records the request latencies, the largest decoding batch and, for compressed models, the KV memory in use and the memory reads during decoding. With `--serving-lengths` in place of `--tasks`, it measures speed and memory at fixed prompt lengths and loads instead (see the README).
