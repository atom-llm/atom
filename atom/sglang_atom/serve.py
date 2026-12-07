# SPDX-FileCopyrightText: Copyright (c) 2026 Imperial College London. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An OpenAI-compatible SGLang server for a RefMem (--arm mw) or DMS (--arm sw) model on the plugin's
memory, with the evaluation's engine (atom.eval.golong_sglang.engine_kwargs) and prompts admitted by
chunk (sglang_atom.allocator). Sampling defaults come from the model's generation_config.json. From
atom/, in the SGLang environment:

    PYTHONPATH=. python -m sglang_atom.serve --model atom-llm/atom-Qwen3-4B-Thinking-2507-refmem --arm mw

A model without eviction needs no plugin: python -m sglang.launch_server --model-path <model>.
"""
import argparse
import os
from types import SimpleNamespace


def server_kwargs(args) -> dict:
    """ServerArgs keywords: the evaluation's engine for the arm, served at host:port."""
    import torch

    from atom.eval.golong_sglang import engine_kwargs

    run = SimpleNamespace(max_running=None, prefill_chunk=8192, mem_fraction=0.85, seed=None, rope={},
                          chunk_admission=True)
    kwargs = engine_kwargs(args.arm, args.model, run, torch.cuda.is_available())
    return {**kwargs, "host": args.host, "port": args.port, "log_level": "info"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="a model directory or Hub name")
    parser.add_argument("--arm", required=True, choices=("mw", "sw"), help="mw: RefMem, sw: DMS")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    args = parser.parse_args(argv)
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils import kill_process_tree

    from sglang_atom import plugin

    load_plugins()
    plugin.environment()
    plugin.install()
    server_args = ServerArgs(**server_kwargs(args))
    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
