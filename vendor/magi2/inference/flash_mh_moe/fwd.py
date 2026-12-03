# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
# Apache-2.0.
"""Flash-MH-MoE forward — fused Triton kernel with deterministic scatter."""

from __future__ import annotations

import os

import torch


def _is_deterministic() -> bool:
    return os.environ.get("MAGI2_DETERMINISTIC", "0") == "1"


def flash_mh_moe_fwd(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    head_offset: int = 0,
    num_heads: int | None = None,
    out: torch.Tensor | None = None,
    deterministic: bool | None = None,
) -> torch.Tensor:
    """Flash-MH-MoE forward: gather → gate/up GEMM → SwiGLU7 → down GEMM → scatter.

    When ``MAGI2_DETERMINISTIC=1``, uses sequential scatter for bit-exact reproducibility.

    ``head_offset`` / ``num_heads`` / ``out`` let the caller run one head of experts
    at a time into a shared buffer, so the bf16 dequant of a whole layer (about 6 GB)
    never has to exist at once.
    """
    from .triton import mh_moe_fwd_func

    return mh_moe_fwd_func(
        x=x,
        gather_ids=gather_ids,
        probs=probs,
        expert_offsets=expert_offsets,
        W_gate=W_gate,
        W_up=W_up,
        W_down=W_down,
        deterministic=_is_deterministic() if deterministic is None else deterministic,
        head_offset=head_offset,
        num_heads=num_heads,
        out=out,
    )
