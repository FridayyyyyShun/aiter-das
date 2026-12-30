# SPDX-License-Identifier: Apache-2.0
"""Fused DeepSeek-V4.1 Draft / Markov sampling ops for Hygon DCU (gfx938)."""

from __future__ import annotations

import importlib.util
import os
import sys
from functools import lru_cache
from typing import Optional

import torch

_JIT_SO_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "jit",
    "module_dsv41_draft_opt.so",
)


@lru_cache(maxsize=1)
def _load_ext():
    name = "module_dsv41_draft_opt"
    if name in sys.modules:
        return sys.modules[name]
    if os.path.exists(_JIT_SO_PATH):
        spec = importlib.util.spec_from_file_location(name, _JIT_SO_PATH)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod
    from ..jit import core

    try:
        return core.get_module(name)
    except ModuleNotFoundError:
        d_args = core.get_args_of_build(name)
        core.build_module(
            md_name=name,
            srcs=d_args["srcs"],
            flags_extra_cc=d_args["flags_extra_cc"],
            flags_extra_hip=d_args["flags_extra_hip"],
            blob_gen_cmd=d_args["blob_gen_cmd"],
            extra_include=d_args["extra_include"],
            extra_ldflags=d_args["extra_ldflags"],
            verbose=d_args["verbose"],
            is_python_module=d_args["is_python_module"],
            is_standalone=d_args["is_standalone"],
            torch_exclude=d_args["torch_exclude"],
            hipify=d_args.get("hipify", False),
            prefer_hipcc=d_args.get("prefer_hipcc", False),
        )
        return core.get_module(name)


def fast_markov_sample_partial(
    bias: Optional[torch.Tensor],
    x: torch.Tensor,
    temperatures: torch.Tensor,
    offset: torch.Tensor,
    store: Optional[torch.Tensor],
    width: int,
    vocab_start: int,
    key_seed: int,
    step: int,
    round_code: int,
    select: bool,
    sample: bool,
) -> torch.Tensor:
    """Vectorized HIP partial reduction for DSpark Markov sampling (Philox4x32-10 Gumbel-max / argmax)."""
    return _load_ext().fast_markov_sample_partial(
        bias,
        x,
        temperatures,
        offset,
        store,
        int(width),
        int(vocab_start),
        int(key_seed) & 0xFFFFFFFFFFFFFFFF,
        int(step),
        int(round_code),
        bool(select),
        bool(sample),
    )
