"""Pick MoE and attention chunking from the card size, or from a node override.

Nothing here caps the allocator at 16 GB. A bigger card used to sit half empty
because every card ran the 16 GB recipe: one head of experts at a time, and
chunked attention past 16384 tokens. A smaller card ran that same recipe and
spilled into shared memory.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import torch

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class VRAMProfile:
    name: str
    moe_heads: int  # 1 = one head at a time; 0 = the whole layer
    attn_chunk_tokens: int
    cache_ratio: float
    tight: bool


# Ordered from smallest. A 16 GB card must keep the numbers it already runs with.
_PRESETS: dict[str, VRAMProfile] = {
    "8 GB": VRAMProfile("8 GB", moe_heads=1, attn_chunk_tokens=8192, cache_ratio=0.62, tight=True),
    "12 GB": VRAMProfile("12 GB", moe_heads=1, attn_chunk_tokens=12288, cache_ratio=0.72, tight=True),
    "16 GB": VRAMProfile("16 GB", moe_heads=1, attn_chunk_tokens=16384, cache_ratio=0.70, tight=False),
    "24 GB": VRAMProfile("24 GB", moe_heads=0, attn_chunk_tokens=32768, cache_ratio=0.88, tight=False),
    "32 GB": VRAMProfile("32 GB", moe_heads=0, attn_chunk_tokens=65536, cache_ratio=0.90, tight=False),
    "48 GB": VRAMProfile("48 GB", moe_heads=0, attn_chunk_tokens=131072, cache_ratio=0.92, tight=False),
}

_OVERRIDE: str | None = None
_CACHED: VRAMProfile | None = None
_LOGGED = False
# Per-node console chatter. Off unless that node's verbose toggle is on.
# MAGI2_VERBOSE=1 turns every channel on.
_CHANNELS: dict[str, bool] = {}


def set_verbose(channel: str, enabled: bool) -> None:
    _CHANNELS[channel] = bool(enabled)


def info_enabled(channel: str = "runtime") -> bool:
    if os.environ.get("MAGI2_VERBOSE", "0") == "1":
        return True
    return bool(_CHANNELS.get(channel, False))


def set_budget(name: str | None) -> None:
    """``auto`` or None follows the card. A preset name forces that recipe."""
    global _OVERRIDE, _CACHED, _LOGGED
    choice = (name or "auto").strip()
    if choice.lower() == "auto":
        choice = ""
    if choice and choice not in _PRESETS:
        raise ValueError(f"MAGI-2 VRAM budget must be auto or one of {', '.join(_PRESETS)}, got {choice!r}")
    new = choice or None
    if new == _OVERRIDE and _CACHED is not None:
        return
    _OVERRIDE = new
    _CACHED = None
    _LOGGED = False


def card_gib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 2**30


def _preset_for_gib(gib: float) -> str:
    if gib <= 9.5:
        return "8 GB"
    if gib <= 13.5:  # 11 GB and 12 GB cards
        return "12 GB"
    if gib <= 20.0:
        return "16 GB"
    if gib <= 28.0:
        return "24 GB"
    if gib <= 40.0:
        return "32 GB"
    return "48 GB"


def profile() -> VRAMProfile:
    global _CACHED, _LOGGED
    if _CACHED is None:
        env = os.environ.get("MAGI2_VRAM", "").strip()
        name = _OVERRIDE or (env if env and env.lower() != "auto" else "")
        if not name:
            name = _preset_for_gib(card_gib()) if torch.cuda.is_available() else "16 GB"
        _CACHED = _PRESETS[name]
    if info_enabled("runtime") and not _LOGGED:
        _LOGGED = True
        chosen = _CACHED
        gib = card_gib()
        moe = "whole layer" if chosen.moe_heads == 0 else "one head at a time"
        log.info(
            "[MAGI-2] VRAM profile %s (card %.1f GiB): MoE %s, attention chunks past %d tokens",
            chosen.name, gib, moe, chosen.attn_chunk_tokens,
        )
        if chosen.tight:
            log.info(
                "[MAGI-2] under 16 GiB the weights still stream one layer, and a long 864x480 clip "
                "can still run out or spill into shared memory. Use a shorter, smaller frame."
            )
        elif chosen.moe_heads == 0:
            log.info(
                "[MAGI-2] the NVFP4 stack is ~67 GiB, so it still streams one layer. "
                "The extra memory is used for a full-layer MoE and fused attention."
            )
    return _CACHED
