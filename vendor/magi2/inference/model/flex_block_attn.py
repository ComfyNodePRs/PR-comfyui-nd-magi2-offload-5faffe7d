# Copyright (c) 2025 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Range-masked attention that never materialises the score matrix.

MagiAttention's ``flex_flash_attn_func`` takes (q_range, k_range) pairs: a query
token attends to the union of the k ranges paired with every q range that covers
it. The Hopper kernel is sm_90-only. PyTorch ``flex_attention`` was the fallback,
but on PyTorch 2.14 (the ComfyUI build here) both the eager op and the compiled
higher-order op dispatch to ``sdpa_dense`` and allocate ``heads * S * S`` in
fp32. At 133k tokens and 8 KV heads that request is 530 GiB, so 720p dies on
the first layer.

This path splits the queries at every range boundary and, for each piece, runs
online softmax over only the key tokens those ranges allow. The score block is
a few dozen megabytes. The result matches the dense union, including GQA.
"""

from __future__ import annotations

import contextvars
import inspect
import logging
import os
from typing import Optional, Tuple

import torch

_TILE = 128
_cache: dict = {}
_REFINER_ATTN = contextvars.ContextVar("magi2_refiner_attn", default=None)
_FAST_NOTE = False
_FAIL_NOTE = False
log = logging.getLogger(__name__)

# Comfy's wrap_attn keeps these names. Math / split backends build the score
# matrix, so they are not used on a refiner window.
_FAST_ATTN_NAMES = {
    "attention_sage",
    "attention3_sage",
    "attention_comfy_kitchen_int8",
    "attention_comfy_kitchen_sol",
    "attention_flash",
    "attention_xformers",
    "attention_pytorch",
}


def use_refiner_attention(fn):
    """Remember Model Attention Backend / KJ sage for the refiner forward."""
    return _REFINER_ATTN.set(fn)


def reset_refiner_attention(token) -> None:
    _REFINER_ATTN.reset(token)


def _want_flex_compile() -> bool:
    return False


def _flex():
    raise RuntimeError(
        "flex_attention on PyTorch 2.14 materialises a dense QK matrix "
        "(8 heads at 133k tokens is a 530 GiB allocation). "
        "The refiner uses range_flex_attn instead."
    )


def _kernel_options() -> dict:
    opts = os.environ.get("MAGI2_FLEX_KERNEL_OPTIONS")  # e.g. "64,64,2,4"
    bm, bn, stages, warps = (int(v) for v in opts.split(",")) if opts else (64, 64, 2, 4)
    return {"BLOCK_M": bm, "BLOCK_N": bn, "num_stages": stages, "num_warps": warps}


@torch.no_grad()
def build_range_block_mask(
    q_ranges: torch.Tensor, k_ranges: torch.Tensor, seqlen_q: int, seqlen_k: int
):
    from torch.nn.attention.flex_attention import BlockMask
    device = q_ranges.device
    q_ranges = q_ranges.to(device=device, dtype=torch.int64)
    k_ranges = k_ranges.to(device=device, dtype=torch.int64)

    # 1. Segments: cut both sequences at every range endpoint (shared index
    #    space; q and k are the same token sequence for self-attention).
    seqlen = max(seqlen_q, seqlen_k)
    bounds = torch.unique(
        torch.cat([q_ranges.flatten(), k_ranges.flatten(),
                   torch.tensor([0, seqlen], device=device)])
    )
    num_seg = bounds.numel() - 1
    token_seg = (
        torch.searchsorted(bounds, torch.arange(seqlen, device=device), right=True) - 1
    ).to(torch.int32)

    # 2. allowed[seg_q, seg_k]. Each range is a run of segments [lo, hi).
    q_lo = torch.searchsorted(bounds, q_ranges[:, 0])
    q_hi = torch.searchsorted(bounds, q_ranges[:, 1])
    k_lo = torch.searchsorted(bounds, k_ranges[:, 0])
    k_hi = torch.searchsorted(bounds, k_ranges[:, 1])
    allowed = torch.zeros(num_seg, num_seg, dtype=torch.bool, device=device)
    single = ((q_hi - q_lo) == 1) & ((k_hi - k_lo) == 1)
    allowed[q_lo[single], k_lo[single]] = True
    for i in torch.nonzero(~single).flatten().tolist():  # few wide ranges
        allowed[q_lo[i]:q_hi[i], k_lo[i]:k_hi[i]] = True

    # 3. Tile-level sparsity: tile t touches segments token_seg[t*T : (t+1)*T].
    def tile_seg_incidence(n_tokens: int) -> torch.Tensor:
        n_tiles = (n_tokens + _TILE - 1) // _TILE
        first = token_seg[torch.arange(n_tiles, device=device) * _TILE].long()
        last = token_seg[(torch.arange(n_tiles, device=device) * _TILE + _TILE - 1)
                         .clamp_max(n_tokens - 1)].long()
        inc = torch.zeros(n_tiles, num_seg, dtype=torch.float32, device=device)
        span = (last - first + 1).max().item()
        for off in range(span):  # a tile spans only a few segments
            seg = first + off
            ok = seg <= last
            inc[torch.nonzero(ok).flatten(), seg[ok]] = 1.0
        return inc

    inc_q = tile_seg_incidence(seqlen_q)
    inc_k = tile_seg_incidence(seqlen_k)
    tile_allowed = (inc_q @ allowed.float() @ inc_k.T) > 0  # [nq_tiles, nk_tiles]
    del inc_q, inc_k

    kv_num_blocks = tile_allowed.sum(dim=1, dtype=torch.int32)
    # Allowed tile columns first (stable order), padded with arbitrary indices.
    kv_indices = torch.argsort(~tile_allowed, dim=1, stable=True).to(torch.int32)

    def mask_mod(b, h, q_idx, kv_idx):
        return allowed[token_seg[q_idx], token_seg[kv_idx]]

    return BlockMask.from_kv_blocks(
        kv_num_blocks[None, None],
        kv_indices[None, None],
        BLOCK_SIZE=_TILE,
        mask_mod=mask_mod,
        seq_lengths=(seqlen_q, seqlen_k),
    )


def _get_block_mask(q_ranges, k_ranges, seqlen_q, seqlen_k) -> BlockMask:
    key = (
        seqlen_q, seqlen_k, q_ranges.shape[0],
        int(q_ranges.long().sum()), int(k_ranges.long().sum()),
        int((q_ranges[:, 0].long() * k_ranges[:, 1].long()).sum() % (2**61)),
    )
    mask = _cache.get(key)
    if mask is None:
        _cache.clear()  # one live mask per clip/resolution is enough
        mask = build_range_block_mask(q_ranges, k_ranges, seqlen_q, seqlen_k)
        _cache[key] = mask
    return mask


def _merge_spans(spans: torch.Tensor) -> list:
    """Overlapping or touching [start, end) rows -> a disjoint sorted list.

    A key that sits in two ranges must be read once. Counting it twice changes
    the softmax.
    """
    if spans.numel() == 0:
        return []
    order = torch.argsort(spans[:, 0])
    spans = spans[order]
    merged = []
    cs, ce = int(spans[0, 0]), int(spans[0, 1])
    for start, end in spans[1:].tolist():
        start, end = int(start), int(end)
        if end <= start:
            continue
        if start <= ce:
            ce = max(ce, end)
        else:
            if ce > cs:
                merged.append((cs, ce))
            cs, ce = start, end
    if ce > cs:
        merged.append((cs, ce))
    return merged


def _cover_plan(q_ranges: torch.Tensor, k_ranges: torch.Tensor):
    """Atomic query pieces and the merged key spans each one may read.

    Endpoints of the q ranges cut the sequence. A pair covers a piece only when
    the piece sits entirely inside that pair's q range, which is the same union
    the dense mask would build. Computed once per clip and reused for every layer.
    """
    q = q_ranges.detach().to(device="cpu", dtype=torch.int64).contiguous()
    k = k_ranges.detach().to(device="cpu", dtype=torch.int64).contiguous()
    if q.numel() == 0:
        return [], [], []
    bounds = torch.unique(q.reshape(-1), sorted=True)
    lo = torch.searchsorted(bounds, q[:, 0].contiguous())
    hi = torch.searchsorted(bounds, q[:, 1].contiguous())
    buckets = [[] for _ in range(int(bounds.numel()) - 1)]
    for pair, (a, b) in enumerate(zip(lo.tolist(), hi.tolist())):
        for seg in range(int(a), int(b)):
            buckets[seg].append(pair)
    q_start, q_end, spans = [], [], []
    for seg, pairs in enumerate(buckets):
        if not pairs:
            continue
        qs, qe = int(bounds[seg]), int(bounds[seg + 1])
        if qe <= qs:
            continue
        q_start.append(qs)
        q_end.append(qe)
        spans.append(_merge_spans(k[pairs]))
    return q_start, q_end, spans


class _RangePlan:
    def __init__(self, q_start, q_end, spans):
        self.q_start = q_start
        self.q_end = q_end
        self.spans = spans


_PLAN_CACHE = {}
_ATTN_LOGGED = False


def _plan_key(q_ranges: torch.Tensor, k_ranges: torch.Tensor):
    q = q_ranges.detach()
    k = k_ranges.detach()
    if q.numel() == 0:
        return (0, 0)
    flat_q = q.to(dtype=torch.int64)
    flat_k = k.to(dtype=torch.int64)
    return (
        int(q.shape[0]),
        int(k.shape[0]),
        int(flat_q.sum()),
        int(flat_k.sum()),
        int(flat_q[0, 0]),
        int(flat_q[-1, 1]),
        int((flat_q[:, 0] * flat_k[:, 1]).sum() % (2**61)),
    )


def _get_plan(q_ranges, k_ranges):
    global _ATTN_LOGGED
    key = _plan_key(q_ranges, k_ranges)
    plan = _PLAN_CACHE.get(key)
    if plan is None:
        _PLAN_CACHE.clear()
        q_start, q_end, spans = _cover_plan(q_ranges, k_ranges)
        plan = _RangePlan(q_start, q_end, spans)
        _PLAN_CACHE[key] = plan
        if not _ATTN_LOGGED:
            _ATTN_LOGGED = True
            log.info(
                "[MAGI-2] refiner attention is block-range (%d query pieces, no dense QK).",
                len(q_start),
            )
    return plan


def _span_batches(spans, limit: int = 16384):
    """Groups of key spans whose token count stays under ``limit``.

    A single span longer than ``limit`` is cut, not yielded whole. The text
    tail is one span over the entire clip; concatenating it before the chunk
    loop allocated a second copy of every key on the card.
    """
    batch = []
    count = 0
    for start, end in spans:
        start, end = int(start), int(end)
        while start < end:
            room = limit - count
            if room <= 0:
                if batch:
                    yield batch
                batch, count = [], 0
                room = limit
            take = min(room, end - start)
            batch.append((start, start + take))
            count += take
            start += take
            if count >= limit:
                yield batch
                batch, count = [], 0
    if batch:
        yield batch


def _cat_spans(tensor: torch.Tensor, spans) -> torch.Tensor:
    if len(spans) == 1:
        start, end = spans[0]
        return tensor[start:end]
    return torch.cat([tensor[start:end] for start, end in spans], dim=0)


def _key_cap(device) -> int:
    """One fused launch. A block window is ~16k keys; the text tail is the whole clip."""
    raw = os.environ.get("MAGI2_REFINER_FUSED_KEYS", "").strip()
    if raw:
        return max(1, int(raw))
    total = 0
    if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        total = int(torch.cuda.get_device_properties(device).total_memory)
    gib = total / (1 << 30) if total else 16.0
    # 16 GB: the real window is ~16k keys. 64k let one launch reserve a
    # workspace big enough to pin Windows shared memory for the rest of the step.
    if gib <= 12:
        return 16384
    if gib <= 20:
        return 24576
    if gib <= 32:
        return 65536
    return 131072


def _attn_batch(device) -> int:
    """How many equal windows share one Sage / Kitchen launch.

    3242 blocks x 8 head groups x 30 layers is three quarters of a million
    launches. The windows of interior blocks are the same shape, so they
    stack on the batch axis. No padding: a mask would change the softmax.
    """
    raw = os.environ.get("MAGI2_REFINER_ATTN_BATCH", "").strip()
    if raw:
        return max(1, int(raw))
    total = 0
    if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        total = int(torch.cuda.get_device_properties(device).total_memory)
    gib = total / (1 << 30) if total else 16.0
    if gib <= 20:
        return 16
    return 32


def _note_fast(name: str) -> None:
    global _FAST_NOTE
    if _FAST_NOTE:
        return
    _FAST_NOTE = True
    log.info("[MAGI-2] refiner attention backend: %s", name)


def _note_fail(exc) -> None:
    global _FAIL_NOTE
    if _FAIL_NOTE:
        return
    _FAIL_NOTE = True
    log.warning("[MAGI-2] refiner attention override failed (%s); using SDPA", exc)


def _backend_label(fn) -> str:
    names = []
    cur = fn
    for _ in range(4):
        if cur is None or not callable(cur):
            break
        names.append(getattr(cur, "__name__", "") or "")
        cells = getattr(cur, "__closure__", None) or ()
        nxt = getattr(cur, "__wrapped__", None)
        if nxt is None:
            for cell in cells:
                try:
                    inner = cell.cell_contents
                except ValueError:
                    continue
                if callable(inner) and inner is not cur:
                    nxt = inner
                    break
        cur = nxt
    blob = " ".join(names).lower()
    if "kitchen" in blob or "int8" in blob or "sol_attn" in blob:
        return "comfy kitchen"
    if "sage" in blob:
        return "sageattention"
    if "flash" in blob:
        return "flash attention"
    if "xformers" in blob:
        return "xformers"
    if "pytorch" in blob:
        return "pytorch sdpa"
    return "comfy override (kitchen / sage / pytorch)"


_DISCARD_CACHE = {}


def _wants_discarded(fn) -> bool:
    """Comfy stores ``override(original, q, k, v, heads, **kwargs)``."""
    key = id(fn)
    cached = _DISCARD_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        _DISCARD_CACHE[key] = True
        return True
    if len(params) >= 2 and params[1].kind is inspect.Parameter.VAR_POSITIONAL:
        result = True
    else:
        names = [p.name for p in params if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        result = not (names and names[0] in ("q", "query"))
    _DISCARD_CACHE[key] = result
    return result


def _as_bhsd(out, qh):
    if out.shape == qh.shape:
        return out
    batch, heads, seq, dim = qh.shape
    if out.shape == (batch, seq, heads * dim):
        return out.view(batch, seq, heads, dim).transpose(1, 2).contiguous()
    if out.shape == (batch, seq, heads, dim):
        return out.transpose(1, 2).contiguous()
    return None


def _poison(exc) -> bool:
    message = str(exc).lower()
    return "out of memory" in message or "cuda error" in message


def _invoke(fn, qh, kh, vh, scale, gqa):
    heads = qh.shape[1]
    kwargs = dict(skip_reshape=True, skip_output_reshape=True, scale=scale, enable_gqa=gqa)
    first = ((None,),) if _wants_discarded(fn) else ((),)
    orders = (first, ((),) if first == ((None,),) else ((None,),))
    last = None
    for leads in orders:
        type_error = False
        for lead in leads:
            try:
                out = fn(*lead, qh, kh, vh, heads, **kwargs)
            except TypeError as exc:
                last = exc
                type_error = True
                continue
            except RuntimeError as exc:
                if _poison(exc):
                    raise
                last = exc
                type_error = False
                break
            laid = _as_bhsd(out, qh)
            if laid is not None:
                return laid
            last = RuntimeError(
                f"attention override returned {tuple(out.shape)}, expected {tuple(qh.shape)}"
            )
            type_error = False
            break
        if not type_error:
            break
    raise last if last is not None else RuntimeError("attention override failed")


def _repeat_kv(kh, vh, q_heads):
    kv = kh.shape[1]
    if kv == q_heads or kv == 0:
        return kh, vh
    if q_heads % kv != 0:
        raise RuntimeError(f"refiner attention GQA needs hq divisible by hkv, got {q_heads} and {kv}")
    ratio = q_heads // kv
    return kh.repeat_interleave(ratio, dim=1), vh.repeat_interleave(ratio, dim=1)


def _try_fn(fn, qh, kh, vh, scale):
    gqa = kh.shape[1] != qh.shape[1]
    try:
        return _invoke(fn, qh, kh, vh, scale, gqa)
    except RuntimeError as exc:
        if _poison(exc):
            raise
        if not gqa:
            _note_fail(exc)
            return None
    except Exception as exc:
        if not gqa:
            _note_fail(exc)
            return None
    kh2, vh2 = _repeat_kv(kh, vh, qh.shape[1])
    try:
        return _invoke(fn, qh, kh2, vh2, scale, False)
    except RuntimeError as exc:
        if _poison(exc):
            raise
        _note_fail(exc)
        return None
    except Exception as exc:
        _note_fail(exc)
        return None


def _comfy_fn():
    fn = _REFINER_ATTN.get()
    if fn is not None:
        return fn
    try:
        import comfy.ldm.modules.attention as attn
    except Exception:
        return None
    fn = getattr(attn, "optimized_attention", None)
    if getattr(fn, "__name__", "") not in _FAST_ATTN_NAMES:
        return None
    return fn


def _to_hnd(tensor):
    # [S, H, D] -> [1, H, S, D]
    return tensor.transpose(0, 1).unsqueeze(0).contiguous()


def _try_sdpa(qh, kh, vh, scale):
    gqa = kh.shape[1] != qh.shape[1]

    def _plain(query, key, value, use_gqa):
        extra = {"enable_gqa": True} if use_gqa else {}
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, dropout_p=0.0, is_causal=False, scale=scale, **extra,
        )

    def _run(query, key, value, use_gqa):
        if query.is_cuda:
            try:
                from torch.nn.attention import SDPBackend, sdpa_kernel
                backends = [b for name in ("CUDNN_ATTENTION", "EFFICIENT_ATTENTION")
                            if (b := getattr(SDPBackend, name, None)) is not None]
                if backends:
                    with sdpa_kernel(backends, set_priority=True):
                        return _plain(query, key, value, use_gqa)
            except Exception as exc:
                if _poison(exc):
                    raise
        return _plain(query, key, value, use_gqa)

    try:
        try:
            out = _run(qh, kh, vh, gqa)
        except TypeError:
            kh, vh = _repeat_kv(kh, vh, qh.shape[1])
            out = _run(qh, kh, vh, False)
    except RuntimeError as exc:
        if _poison(exc):
            raise
        return None
    except Exception:
        return None
    if out.shape != qh.shape:
        return None
    return out


def _sync_cuda(tensor) -> None:
    """Wait so the caching allocator can reuse this launch's workspace.

    A 408k clip is ~3200 windows. Each Sage / SDPA call owns a score workspace
    until its kernel finishes. Launching the next window before that reuses
    the block makes the pool grow by one workspace per window: ~8 MB times
    3200 is the ~26 GB of Windows shared GPU memory that sits there while the
    step bar is still at 0/5. One sync per launch keeps a single workspace.
    """
    if torch.is_tensor(tensor) and tensor.is_cuda:
        torch.cuda.synchronize(tensor.device)


def _oneshot_ok(sq: int, sk: int, heads: int) -> bool:
    """Reject a fused launch whose fp32 scores would not fit a 16 GB card."""
    if sq <= 0 or sk <= 0 or heads <= 0:
        return False
    return sq * sk * heads * 4 <= (512 << 20)


def _oneshot_hnd(qh, kh, vh, scale):
    """qh/kh/vh [B, H, S, D] -> out [B, H, Sq, D] or None."""
    fn = _comfy_fn()
    out = None
    if fn is not None:
        out = _try_fn(fn, qh, kh, vh, scale)
        if out is not None:
            _note_fast(_backend_label(fn))
    if out is None:
        out = _try_sdpa(qh, kh, vh, scale)
        if out is not None:
            _note_fast("pytorch sdpa")
    return out


def _oneshot(q, k, v, scale):
    """q/k/v [S, H, D] -> out [S, Hq, D] or None. Kitchen, Sage, else SDPA."""
    if q.shape[0] == 0 or k.shape[0] == 0:
        return torch.zeros_like(q)
    out = _oneshot_hnd(_to_hnd(q), _to_hnd(k), _to_hnd(v), scale)
    if out is None:
        return None
    return out[0].transpose(0, 1).contiguous().to(dtype=q.dtype)


def _lse_op(qh, kh, vh, scale):
    """Fused attention plus log-sum-exp. qh/kh/vh are [1, H, S, D] with equal heads."""
    attempts = (
        (
            torch.ops.aten._scaled_dot_product_efficient_attention,
            (qh, kh, vh, None, True, 0.0, False),
            {"scale": scale},
        ),
        (
            torch.ops.aten._scaled_dot_product_cudnn_attention,
            (qh, kh, vh, None, True, 0.0, False, False),
            {"scale": scale},
        ),
    )
    for op, args, kwargs in attempts:
        try:
            result = op(*args, **kwargs)
        except Exception as exc:
            if _poison(exc):
                raise
            continue
        out, lse = result[0], result[1]
        if out.shape != qh.shape:
            continue
        if lse.ndim == 4 and lse.shape[-1] == 1:
            lse = lse.squeeze(-1)
        if lse.ndim == 3:
            lse = lse[0]
        if lse.shape[-1] > qh.shape[2]:
            lse = lse[..., : qh.shape[2]]
        if lse.ndim == 2 and lse.shape[0] == qh.shape[1] and lse.shape[1] == qh.shape[2]:
            return out, lse
    return None


def _combine(out_a, lse_a, out_b, lse_b, dtype):
    if out_a is None:
        return out_b, lse_b
    new_max = torch.maximum(lse_a, lse_b)
    left = torch.exp(lse_a - new_max)
    right = torch.exp(lse_b - new_max)
    total = (left + right).clamp_min(1e-20)
    out = (
        out_a.float() * (left / total).unsqueeze(-1)
        + out_b.float() * (right / total).unsqueeze(-1)
    ).to(dtype=dtype)
    return out, new_max + torch.log(total)


def _chunked_sdpa(q, k, v, scale, chunk):
    """Split a long key axis and merge with the real log-sum-exp. None if no LSE kernel."""
    sq, hq, _ = q.shape
    if k.shape[1] != hq:
        k, v = k.repeat_interleave(hq // k.shape[1], dim=1), v.repeat_interleave(hq // v.shape[1], dim=1)
    qh = _to_hnd(q)
    acc_out = None
    acc_lse = None
    for k0 in range(0, k.shape[0], chunk):
        k1 = min(k0 + chunk, k.shape[0])
        pair = _lse_op(qh, _to_hnd(k[k0:k1]), _to_hnd(v[k0:k1]), scale)
        if pair is None:
            return None
        piece = pair[0][0].transpose(0, 1)
        piece_lse = pair[1].transpose(0, 1)
        acc_out, acc_lse = _combine(acc_out, acc_lse, piece, piece_lse, q.dtype)
        del piece, piece_lse
        _sync_cuda(q)
    if acc_out is None:
        return None
    _note_fast("pytorch sdpa, long keys")
    return acc_out, acc_lse


def _fast_spans(q, key, value, spans, scale):
    """Fused attention over the union of ``spans``. None means use the online loop."""
    sk = key.shape[0]
    clipped = []
    total = 0
    for start, end in spans:
        start = max(0, min(sk, int(start)))
        end = max(start, min(sk, int(end)))
        if end > start:
            clipped.append((start, end))
            total += end - start
    if not clipped:
        return (
            torch.zeros_like(q),
            torch.full((q.shape[0], q.shape[1]), float("-inf"), dtype=torch.float32, device=q.device),
        )
    cap = _key_cap(q.device)
    if total <= cap and _oneshot_ok(q.shape[0], total, q.shape[1]):
        try:
            out = _oneshot(q, _cat_spans(key, clipped), _cat_spans(value, clipped), scale)
        except RuntimeError as exc:
            if not _poison(exc):
                raise
            if q.is_cuda:
                torch.cuda.empty_cache()
            out = None
        if out is not None:
            return out, torch.zeros(q.shape[0], q.shape[1], dtype=torch.float32, device=q.device)
    chunk = min(cap, 32768)
    acc_out = None
    acc_lse = None
    try:
        for batch in _span_batches(clipped, limit=chunk):
            pair = _chunked_sdpa(
                q, _cat_spans(key, batch), _cat_spans(value, batch), scale, chunk,
            )
            if pair is None:
                return None
            acc_out, acc_lse = _combine(acc_out, acc_lse, pair[0], pair[1], q.dtype)
    except RuntimeError as exc:
        if not _poison(exc):
            raise
        if q.is_cuda:
            torch.cuda.empty_cache()
        return None
    return None if acc_out is None else (acc_out, acc_lse)


def _online_attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, k_chunk: int = 16384):
    """q [sq, hq, d], k/v [sk, hkv, d] -> (out [sq, hq, d], lse [sq, hq]).

    Keys are walked in chunks, so the score block stays a few dozen megabytes
    even when a text token attends to the whole clip. The matmul stays in the
    activation dtype (bf16 on the GPU); the running softmax is fp32. Query
    heads that share a KV head read that KV head once (GQA).
    """
    sq, hq, dim = q.shape
    sk, hkv, _ = k.shape
    out = torch.zeros(sq, hq, dim, dtype=q.dtype, device=q.device)
    lse = torch.full((sq, hq), float("-inf"), dtype=torch.float32, device=q.device)
    if sq == 0 or sk == 0 or hq == 0 or hkv == 0:
        return out, lse
    if hq % hkv != 0:
        raise RuntimeError(f"refiner attention GQA needs hq divisible by hkv, got {hq} and {hkv}")
    ratio = hq // hkv
    # One video block is 128 query tokens. A larger chunk would only matter if a
    # single range covered the whole clip, and that is the case we must not
    # turn into an S×S matrix.
    q_chunk = 128
    for q0 in range(0, sq, q_chunk):
        q1 = min(q0 + q_chunk, sq)
        q_h = q[q0:q1].permute(1, 0, 2)
        sqc = q1 - q0
        running_max = torch.full((hq, sqc), float("-inf"), device=q.device)
        normaliser = torch.zeros((hq, sqc), device=q.device)
        acc = torch.zeros((hq, sqc, dim), device=q.device)
        for k0 in range(0, sk, k_chunk):
            k1 = min(k0 + k_chunk, sk)
            kc = k[k0:k1].permute(1, 0, 2)
            vc = v[k0:k1].permute(1, 0, 2)
            if ratio != 1:
                kc = kc.repeat_interleave(ratio, dim=0)
                vc = vc.repeat_interleave(ratio, dim=0)
            scores = torch.matmul(q_h, kc.transpose(-1, -2)).float() * scale
            chunk_max = scores.amax(dim=-1)
            new_max = torch.maximum(running_max, chunk_max)
            alpha = torch.exp(running_max - new_max)
            weights = torch.exp(scores - new_max.unsqueeze(-1))
            del scores
            normaliser = normaliser * alpha + weights.sum(dim=-1)
            acc = acc * alpha.unsqueeze(-1) + torch.matmul(weights, vc.float())
            del weights, kc, vc
            running_max = new_max
            _sync_cuda(q)
        lse_c = running_max + torch.log(normaliser.clamp_min(1e-20))
        out_c = (acc / normaliser.clamp_min(1e-20).unsqueeze(-1)).to(dtype=q.dtype)
        out[q0:q1] = out_c.permute(1, 0, 2)
        lse[q0:q1] = lse_c.transpose(0, 1)
        del q_h, acc, normaliser, running_max
    return out, lse


def _online_attend_spans(q, key, value, spans, scale: float):
    """Attend ``q`` to the union of ``spans`` into ``key``/``value``."""
    sk = key.shape[0]
    clipped = []
    for start, end in spans:
        start = max(0, min(sk, int(start)))
        end = max(start, min(sk, int(end)))
        if end > start:
            clipped.append((start, end))
    if not clipped:
        return (
            torch.zeros_like(q),
            torch.full((q.shape[0], q.shape[1]), float("-inf"), dtype=torch.float32, device=q.device),
        )
    if len(clipped) == 1 or sum(end - start for start, end in clipped) <= 16384:
        return _online_attend(q, _cat_spans(key, clipped), _cat_spans(value, clipped), scale)
    # Several big spans (a text token over a long clip). Merge the partial
    # attentions with the same online rule, one batch of keys at a time.
    acc_out = None
    acc_lse = None
    for batch in _span_batches(clipped, limit=16384):
        piece, piece_lse = _online_attend(
            q, _cat_spans(key, batch), _cat_spans(value, batch), scale
        )
        if acc_out is None:
            acc_out, acc_lse = piece, piece_lse
            continue
        # piece is bf16, lse is [sq, hq]. Combine in fp32 the way a single
        # softmax over both key sets would.
        left = acc_lse
        right = piece_lse
        new_max = torch.maximum(left, right)
        left_se = torch.exp(left - new_max)
        right_se = torch.exp(right - new_max)
        total = (left_se + right_se).clamp_min(1e-20)
        acc_out = (
            acc_out.float() * (left_se / total).unsqueeze(-1)
            + piece.float() * (right_se / total).unsqueeze(-1)
        ).to(dtype=q.dtype)
        acc_lse = new_max + torch.log(total)
        del piece, piece_lse
    return acc_out, acc_lse


@torch.no_grad()
def range_flex_attn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    softmax_scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """query [Sq, Hq, D], key/value [Sk, Hkv, D] -> (out [Sq, Hq, D], lse [Sq, Hq] fp32)."""
    sq, hq, dim = query.shape
    scale = float(dim ** -0.5 if softmax_scale is None else softmax_scale)
    plan = _get_plan(q_ranges, k_ranges)
    out = torch.zeros_like(query)
    lse = torch.full((sq, hq), float("-inf"), dtype=torch.float32, device=query.device)
    # Neighbouring pieces that share one key union are one kernel, not one per block.
    group_s = group_e = None
    group_spans = None
    pieces = []
    for qs, qe, spans in zip(plan.q_start, plan.q_end, plan.spans):
        if qe <= qs or qs >= sq or not spans:
            continue
        qs = max(int(qs), 0)
        qe = min(int(qe), sq)
        span_key = tuple(spans)
        if group_spans == span_key and group_e == qs:
            group_e = qe
            continue
        if group_spans is not None:
            pieces.append((group_s, group_e, group_spans))
        group_s, group_e, group_spans = qs, qe, span_key
    if group_spans is not None:
        pieces.append((group_s, group_e, group_spans))

    def _clipped(spans):
        sk = key.shape[0]
        clipped = []
        total = 0
        for start, end in spans:
            start = max(0, min(sk, int(start)))
            end = max(start, min(sk, int(end)))
            if end > start:
                clipped.append((start, end))
                total += end - start
        return clipped, total

    def _store(qs, qe, piece, piece_lse):
        out[qs:qe] = piece
        lse[qs:qe] = piece_lse

    def _one(qs, qe, spans):
        fast = _fast_spans(query[qs:qe], key, value, spans, scale)
        if fast is None:
            piece, piece_lse = _online_attend_spans(query[qs:qe], key, value, spans, scale)
        else:
            piece, piece_lse = fast
        _store(qs, qe, piece, piece_lse)
        del piece, piece_lse
        _sync_cuda(query)

    def _batch(items):
        """items: (qs, qe, clipped) with the same query length and key length."""
        if not items:
            return
        if len(items) == 1:
            qs, qe, clipped = items[0]
            _one(qs, qe, clipped)
            return
        sq = items[0][1] - items[0][0]
        sk = sum(end - start for start, end in items[0][2])
        # fp32 scores for the whole stack. Halve until one launch fits, then
        # again if Sage / SDPA actually runs out of memory.
        if not _oneshot_ok(sq * len(items), sk, query.shape[1]):
            mid = len(items) // 2
            _batch(items[:mid])
            _batch(items[mid:])
            return
        ks, vs = [], []
        for _, _, clipped in items:
            ks.append(_cat_spans(key, clipped))
            vs.append(_cat_spans(value, clipped))
        q = torch.stack([query[qs:qe] for qs, qe, _ in items], dim=0)
        k = torch.stack(ks, dim=0)
        v = torch.stack(vs, dim=0)
        del ks, vs
        oom = False
        try:
            # [B, S, H, D] -> [B, H, S, D]
            attn = _oneshot_hnd(
                q.permute(0, 2, 1, 3).contiguous(),
                k.permute(0, 2, 1, 3).contiguous(),
                v.permute(0, 2, 1, 3).contiguous(),
                scale,
            )
        except RuntimeError as exc:
            if not _poison(exc):
                raise
            attn = None
            oom = True
            if query.is_cuda:
                torch.cuda.empty_cache()
        del q, k, v
        if attn is None:
            # A batch the kernel rejected is not cheaper at half the size.
            # An out-of-memory launch can be: try half, then one window.
            if oom and len(items) > 2:
                mid = len(items) // 2
                _batch(items[:mid])
                _batch(items[mid:])
            else:
                for qs, qe, clipped in items:
                    _one(qs, qe, clipped)
            return
        attn = attn.permute(0, 2, 1, 3).contiguous().to(dtype=query.dtype)
        for i, (qs, qe, _) in enumerate(items):
            _store(
                qs, qe, attn[i],
                torch.zeros(qe - qs, query.shape[1], dtype=torch.float32, device=query.device),
            )
        del attn
        _sync_cuda(query)

    cap = _key_cap(query.device)
    limit = _attn_batch(query.device)
    pending = []
    pending_meta = None

    def _flush():
        nonlocal pending, pending_meta
        if pending:
            _batch(pending)
        pending = []
        pending_meta = None

    from inference.utils.layer_offload import raise_if_interrupted

    for qs, qe, spans in pieces:
        raise_if_interrupted()
        clipped, total = _clipped(spans)
        if not clipped:
            continue
        meta = (qe - qs, total)
        if total <= cap and meta == pending_meta and len(pending) < limit:
            pending.append((qs, qe, clipped))
            continue
        _flush()
        if total <= cap:
            pending = [(qs, qe, clipped)]
            pending_meta = meta
        else:
            _one(qs, qe, clipped)
    _flush()
    return out, lse
