# Copyright (c) 2026 SandAI. All Rights Reserved.
# Apache-2.0.
"""Memory-bounded refiner forward (``MAGI2_REFINER_LOWMEM=1``).

The stock forward treats the whole clip as one sequence and materialises every
intermediate at full length: at 1080p (514,080 video tokens, hidden 4096) that
is 7.85 GiB per fp32 activation, 11.8 GiB for the fp32 qkv projection and
41.8 GiB for the fp32 MLP up-projection, which does not fit one 96 GB card.

Nothing here changes the maths. The same modules and the same attention op are
called; only the *extent* of each call changes:

* Per-token work (adapters, RMS norms, qkv / gate / proj linears, q/k norm,
  RoPE, the MLP, the final norm + projection) runs over slices of the
  modality-sorted sequence and writes into preallocated full-length buffers.
* Attention runs over groups of query heads with their matching KV heads
  (heads are independent; the q:kv group ratio is kept). On a 16 GB card, once
  the clip is long enough that every head plus the residual would spill, each
  group's projection is summed in RAM instead of a full-length GPU buffer.
* The residual stream is updated in place, in the dtype the stock code holds
  (bf16 until the first MLP add promotes it to fp32, then fp32). If both copies
  do not fit, the promotion goes through RAM so they are never on the card together.

Full-length tensors alive at the peak (1080p): residual fp32 7.85 GiB, q/out
bf16 3.93 GiB, k and v bf16 0.98 GiB each, gate fp32 0.06 GiB, RoPE table.

Tunables:
  MAGI2_REFINER_LOWMEM_TOKENS  tokens per slice for per-token work (default 16384)
  MAGI2_REFINER_LOWMEM_HEADS   query heads per attention call (default 8; 0 = all)
  MAGI2_REFINER_LOWMEM_LOG     1 = print peak memory and time per forward
"""

from __future__ import annotations

import logging
import os
import time
from typing import Iterator, List, Tuple

import torch

log = logging.getLogger(__name__)
_TIGHT_LOGGED = False


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


class _ChunkDispatcher:
    """Stands in for ModalityDispatcher on a slice that holds a single modality.

    ``dispatch`` hands the slice to its own expert and empty tensors to the
    others, so the unmodified MoE modules (norms, linears, LoRA) do exactly
    their per-expert computation on it.
    """

    def __init__(self, expert: int, num_modalities: int):
        self.expert = expert
        self.num_modalities = num_modalities

    def dispatch(self, x: torch.Tensor) -> List[torch.Tensor]:
        groups = [x[:0]] * self.num_modalities
        groups[self.expert] = x
        return groups

    def undispatch(self, *groups: torch.Tensor) -> torch.Tensor:
        return groups[self.expert]


def _slices(group_sizes: List[int], tokens: int) -> Iterator[Tuple[int, int, int]]:
    """(modality, start, end) over the modality-sorted sequence."""
    offset = 0
    for modality, size in enumerate(group_sizes):
        for a in range(offset, offset + size, tokens):
            yield modality, a, min(a + tokens, offset + size)
        offset += size


def _residual_add(hidden, promoted, a: int, b: int, update):
    """hidden[a:b] + update with the stock dtype promotion.

    Same dtype: in place. Otherwise (bf16 stream + fp32 update, once, at the
    first MLP) the sum goes into a new stream of the promoted dtype.
    """
    out_dtype = torch.promote_types(hidden.dtype, update.dtype)
    if out_dtype == hidden.dtype:
        hidden[a:b].add_(update)
        return promoted
    if promoted is None:
        promoted = torch.empty(hidden.shape, dtype=out_dtype, device=hidden.device)
    torch.add(hidden[a:b], update, out=promoted[a:b])
    return promoted


def _card_total(device) -> int:
    if device is None or getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.get_device_properties(device).total_memory)


def _small_card(device) -> bool:
    total = _card_total(device)
    return 0 < total <= 20 * (1 << 30)


def _release_cache(device) -> None:
    """Hand cached blocks back so Windows shared GPU memory does not stick.

    Task Manager counts the caching allocator, not just live tensors. A refiner
    layer that briefly reserved the whole card leaves that reservation in shared
    memory until empty_cache. Preview streaming does not do this every layer.
    """
    if not _small_card(device):
        return
    import gc
    gc.collect()
    torch.cuda.empty_cache()



def _off_card_attention(n_tok: int, hq: int, hd: int, hidden_dtype, device) -> bool:
    """The full-head attention buffer plus the residual does not fit this card.

    A re-encoded 5s clip is not the preview latent. Wan counts pixel frames, then
    the refiner doubles T, so 25 fps lands near 514k tokens and 30 fps past 600k.
    The fp32 residual of that clip plus every query head (bf16) is what spills.
    """
    flag = os.environ.get("MAGI2_REFINER_TIGHT", "").strip()
    if flag == "0":
        return False
    if flag == "1":
        return True
    total = _card_total(device)
    if total == 0:
        return False
    # 16 GB and under: a 5s upscale is already past the point where every query
    # head can sit next to the residual. 24 GB+ only takes this path when the
    # measured peak crosses 70% of the card.
    if total <= 19 * (1 << 30) and n_tok >= 180_000:
        return True
    elem = 4 if hidden_dtype == torch.float32 else 2
    hidden_b = n_tok * hq * hd * elem
    out_b = n_tok * hq * hd * 2
    peak = hidden_b + out_b + (2 << 30)
    if hidden_dtype != torch.float32:
        peak = max(peak, hidden_b + n_tok * hq * hd * 4 + (1 << 30))
    return peak > int(total * 0.70)


def _promote_via_cpu(hidden) -> bool:
    """bf16 residual and its fp32 copy together, which the first MLP allocates."""
    if hidden.dtype == torch.float32 or not getattr(hidden, "is_cuda", False):
        return False
    total = _card_total(hidden.device)
    if total == 0:
        return False
    bf16_b = hidden.numel() * hidden.element_size()
    return bf16_b + hidden.numel() * 4 + (1 << 30) > int(total * 0.72)


def _promote_hidden(hidden):
    device = hidden.device
    if _promote_via_cpu(hidden):
        cpu = hidden.detach().to("cpu")
        del hidden
        if getattr(device, "type", None) == "cuda":
            torch.cuda.empty_cache()
        promoted = cpu.to(device=device, dtype=torch.float32)
        del cpu
        return promoted
    _release_cache(device)
    return hidden


def _group_step(hq: int, hkv: int, heads: int, tight: bool) -> int:
    ratio = max(1, hq // max(hkv, 1))
    if heads <= 0 and not tight:
        return hq
    want = hq if heads <= 0 else min(heads, hq)
    if tight:
        want = min(want, ratio)  # one KV head: the live Q/out is a quarter of all heads
    want = max(ratio, (want // ratio) * ratio)
    return min(hq, want)


def _project_group(linear, x, h0: int, h1: int, hd: int, dispatcher):
    """Bias-free ``linear_proj`` on one head group, accumulated in fp32.

    The weight has no bias, so the sum of the column slices is the full
    projection. fp32 keeps the cross-group sum from rounding each group away
    before the others are added.
    """
    in0 = h0 * hd
    in1 = h1 * hd
    experts = int(getattr(linear, "num_experts", 1) or 1)
    if experts == 1 or dispatcher is None:
        return torch.matmul(x.float(), linear.weight[:, in0:in1].float().t())
    parts = dispatcher.dispatch(x)
    chunks = linear.weight.chunk(experts, dim=0)
    projected = []
    for part, chunk in zip(parts, chunks):
        weight = chunk[:, in0:in1]
        if part.shape[0] == 0:
            projected.append(part.new_empty((0, weight.shape[0]), dtype=torch.float32))
        else:
            projected.append(torch.matmul(part.float(), weight.float().t()))
    return dispatcher.undispatch(*projected)


def _attention_off_card(layer, hidden, cos_emb, sin_emb, perm, group_sizes, local_attn_handler,
                        tokens: int, heads: int):
    """Project each head group straight into a CPU accumulator.

    Nothing here keeps every query head on the GPU at once. The residual stays
    where it is; one group of Q/K/V is live, then its projection is added in RAM.
    """
    global _TIGHT_LOGGED
    from inference.model import magi2_refiner as R

    attn = layer.attention
    cfg = attn.config
    n_tok = hidden.shape[0]
    hq, hkv, hd = cfg.num_heads_q, cfg.num_heads_kv, cfg.head_dim
    dev = hidden.device
    bf16 = torch.bfloat16
    step = _group_step(hq, hkv, heads, tight=True)
    ratio = max(1, hq // max(hkv, 1))
    if not _TIGHT_LOGGED:
        _TIGHT_LOGGED = True
        log.info(
            "[MAGI-2] refiner clip is %d tokens. Attention runs one head group at a time; "
            "the projection is summed in RAM. On a 16 GiB card the weights stay in RAM too, "
            "one layer at a time.",
            n_tok,
        )

    g_all = (
        torch.empty(n_tok, hq, dtype=torch.float32, device=dev)
        if cfg.enable_attn_gating else None
    )
    # Permuted order, same layout as ``hidden``, so the residual add is a slice copy.
    acc = torch.zeros(n_tok, hq * hd, dtype=torch.float32, device="cpu")

    from inference.utils.layer_offload import raise_if_interrupted

    for h0 in range(0, hq, step):
        raise_if_interrupted()
        h1 = min(h0 + step, hq)
        kv0, kv1 = h0 // ratio, h1 // ratio
        qg = torch.empty(h1 - h0, n_tok, hd, dtype=bf16, device=dev)
        kg = torch.empty(kv1 - kv0, n_tok, hd, dtype=bf16, device=dev)
        vg = torch.empty(kv1 - kv0, n_tok, hd, dtype=bf16, device=dev)
        for modality, a, b in _slices(group_sizes, tokens):
            d = _ChunkDispatcher(modality, len(group_sizes))
            idx = perm[a:b]
            hn = attn.pre_norm(hidden[a:b], modality_dispatcher=d).to(bf16)
            if g_all is not None and h0 == 0:
                g_all[a:b] = attn.linear_g(hn, modality_dispatcher=d).to(torch.float32)
            qkv = attn.linear_qkv(hn, modality_dispatcher=d).to(torch.float32)
            del hn
            q, k, v = torch.split(qkv, [attn.q_size, attn.kv_size, attn.kv_size], dim=1)
            del qkv
            q = q.view(-1, hq, hd)[:, h0:h1]
            k = k.view(-1, hkv, hd)[:, kv0:kv1]
            v = v.view(-1, hkv, hd)[:, kv0:kv1]
            q = attn.q_norm(q, modality_dispatcher=d)
            k = attn.k_norm(k, modality_dispatcher=d)
            cos, sin = cos_emb[idx], sin_emb[idx]
            q = R.apply_rotary_emb(q.unsqueeze(0), cos, sin).squeeze(0)
            k = R.apply_rotary_emb(k.unsqueeze(0), cos, sin).squeeze(0)
            qg[:, idx] = q.transpose(0, 1).to(bf16)
            kg[:, idx] = k.transpose(0, 1).to(bf16)
            vg[:, idx] = v.transpose(0, 1).to(bf16)
            del q, k, v, cos, sin
        q_t = qg.transpose(0, 1)
        k_t = kg.transpose(0, 1)
        v_t = vg.transpose(0, 1)
        if cfg.use_local_attn:
            out, _ = R._magi2_op("flex_flash_attn_func")(
                q_t, k_t, v_t,
                local_attn_handler.q_ranges,
                local_attn_handler.k_ranges,
                local_attn_handler.attn_type_map,
                local_attn_handler.max_seqlen_q,
                bool(getattr(local_attn_handler, "auto_range_merge", False)),
            )
        else:
            out = R._magi2_op("flash_attn_func")(
                q_t.unsqueeze(0), k_t.unsqueeze(0), v_t.unsqueeze(0)
            ).squeeze(0)
        out_h = out.transpose(0, 1)
        del out, q_t, k_t, v_t, qg, kg, vg
        for modality, a, b in _slices(group_sizes, tokens):
            d = _ChunkDispatcher(modality, len(group_sizes))
            idx = perm[a:b]
            o = out_h[:, idx].transpose(0, 1)
            if g_all is not None:
                o = o * torch.sigmoid(g_all[a:b, h0:h1].unsqueeze(-1))
            o = o.reshape(-1, (h1 - h0) * hd).to(bf16)
            proj = _project_group(attn.linear_proj, o, h0, h1, hd, d)
            acc[a:b] += proj.detach().to("cpu")
            del o, proj
        del out_h

    del g_all
    # Round the summed projection to the residual dtype once. A fp32 update
    # would allocate a second full residual next to the bf16 one and spill.
    promoted = None
    for modality, a, b in _slices(group_sizes, tokens):
        d = _ChunkDispatcher(modality, len(group_sizes))
        update = acc[a:b].to(device=dev, dtype=hidden.dtype)
        if layer.post_norm:
            update = layer.attn_post_norm(update.to(bf16), modality_dispatcher=d)
        if update.dtype == hidden.dtype:
            hidden[a:b].add_(update)
        else:
            promoted = _residual_add(hidden, promoted, a, b, update)
        del update
    del acc
    if promoted is not None:
        hidden = promoted
    return hidden


def _layer_forward(layer, hidden, cos_emb, sin_emb, perm, group_sizes, local_attn_handler,
                   cp_split_sizes, tokens: int, heads: int):
    from inference.model import magi2_refiner as R

    attn = layer.attention
    cfg = attn.config
    n_tok = hidden.shape[0]
    hq, hkv, hd = cfg.num_heads_q, cfg.num_heads_kv, cfg.head_dim
    dev = hidden.device
    if _off_card_attention(n_tok, hq, hd, hidden.dtype, dev):
        hidden = _attention_off_card(
            layer, hidden, cos_emb, sin_emb, perm, group_sizes, local_attn_handler, tokens, heads,
        )
        hidden = _promote_hidden(hidden)
        return _mlp_forward(layer, hidden, group_sizes, tokens)

    bf16 = torch.bfloat16
    ratio = hq // hkv
    step = hq if heads <= 0 else max(ratio, (min(heads, hq) // ratio) * ratio)

    # Attended queries. K and V exist only for the group in hand, so a 1080p
    # clip does not hold the full q, k and v tensors at once.
    out_all = torch.empty(hq, n_tok, hd, dtype=bf16, device=dev)
    g_all = (
        torch.empty(n_tok, hq, dtype=torch.float32, device=dev)
        if cfg.enable_attn_gating else None
    )

    from inference.utils.layer_offload import raise_if_interrupted

    for h0 in range(0, hq, step):
        raise_if_interrupted()
        h1 = min(h0 + step, hq)
        kv0, kv1 = h0 // ratio, h1 // ratio
        qg = torch.empty(h1 - h0, n_tok, hd, dtype=bf16, device=dev)
        kg = torch.empty(kv1 - kv0, n_tok, hd, dtype=bf16, device=dev)
        vg = torch.empty(kv1 - kv0, n_tok, hd, dtype=bf16, device=dev)
        for modality, a, b in _slices(group_sizes, tokens):
            d = _ChunkDispatcher(modality, len(group_sizes))
            idx = perm[a:b]
            hn = attn.pre_norm(hidden[a:b], modality_dispatcher=d).to(bf16)
            if g_all is not None and h0 == 0:
                g_all[a:b] = attn.linear_g(hn, modality_dispatcher=d).to(torch.float32)
            qkv = attn.linear_qkv(hn, modality_dispatcher=d).to(torch.float32)
            del hn
            q, k, v = torch.split(qkv, [attn.q_size, attn.kv_size, attn.kv_size], dim=1)
            del qkv
            q = q.view(-1, hq, hd)[:, h0:h1]
            k = k.view(-1, hkv, hd)[:, kv0:kv1]
            v = v.view(-1, hkv, hd)[:, kv0:kv1]
            q = attn.q_norm(q, modality_dispatcher=d)
            k = attn.k_norm(k, modality_dispatcher=d)
            cos, sin = cos_emb[idx], sin_emb[idx]
            q = R.apply_rotary_emb(q.unsqueeze(0), cos, sin).squeeze(0)
            k = R.apply_rotary_emb(k.unsqueeze(0), cos, sin).squeeze(0)
            qg[:, idx] = q.transpose(0, 1).to(bf16)
            kg[:, idx] = k.transpose(0, 1).to(bf16)
            vg[:, idx] = v.transpose(0, 1).to(bf16)
            del q, k, v, cos, sin
        q_t = qg.transpose(0, 1)
        k_t = kg.transpose(0, 1)
        v_t = vg.transpose(0, 1)
        if cfg.use_local_attn:
            out, _ = R._magi2_op("flex_flash_attn_func")(
                q_t, k_t, v_t,
                local_attn_handler.q_ranges,
                local_attn_handler.k_ranges,
                local_attn_handler.attn_type_map,
                local_attn_handler.max_seqlen_q,
                bool(getattr(local_attn_handler, "auto_range_merge", False)),
            )
        else:
            out = R._magi2_op("flash_attn_func")(
                q_t.unsqueeze(0), k_t.unsqueeze(0), v_t.unsqueeze(0)
            ).squeeze(0)
        out_all[h0:h1] = out.transpose(0, 1)
        del out, q_t, k_t, v_t, qg, kg, vg

    # Project and add the attention residual for every token before the MLP.
    # The MLP promotes the residual to fp32; doing it while out_all is still
    # alive is what blows a 16 GB card at 1080p.
    promoted_attn = None
    for modality, a, b in _slices(group_sizes, tokens):
        d = _ChunkDispatcher(modality, len(group_sizes))
        idx = perm[a:b]
        o = out_all[:, idx].transpose(0, 1)
        if g_all is not None:
            o = o * torch.sigmoid(g_all[a:b].unsqueeze(-1))
        o = o.reshape(-1, hq * hd).to(bf16)
        o = attn.linear_proj(o, modality_dispatcher=d)
        if layer.post_norm:
            o = layer.attn_post_norm(o, modality_dispatcher=d)
        promoted_attn = _residual_add(hidden, promoted_attn, a, b, o)
        del o
    del out_all, g_all
    if promoted_attn is not None:
        hidden = promoted_attn
    # Attention's buffer and the fp32 residual do not share a block. On 16 GiB
    # that dead reservation is what spills into shared GPU memory and stays
    # there. Later layers are already fp32; still drop the buffer before the MLP.
    hidden = _promote_hidden(hidden)

    return _mlp_forward(layer, hidden, group_sizes, tokens)


def _mlp_forward(layer, hidden, group_sizes, tokens: int):
    promoted_mlp = None
    for modality, a, b in _slices(group_sizes, tokens):
        d = _ChunkDispatcher(modality, len(group_sizes))
        m = layer.mlp(hidden[a:b], d)
        if layer.post_norm:
            m = layer.mlp_post_norm(m, modality_dispatcher=d)
        promoted_mlp = _residual_add(hidden, promoted_mlp, a, b, m)
        del m
    if promoted_mlp is not None:
        hidden = promoted_mlp
    return hidden


def _budget():
    """Slice size and query heads per attention call. Env overrides the card."""
    tokens = os.environ.get("MAGI2_REFINER_LOWMEM_TOKENS", "").strip()
    heads = os.environ.get("MAGI2_REFINER_LOWMEM_HEADS", "").strip()
    try:
        from inference.utils.vram_budget import card_gib
        gib = card_gib()
    except Exception:
        gib = 16.0
    if gib <= 18:
        default_tokens, default_heads = 8192, 8
    elif gib <= 28:
        default_tokens, default_heads = 16384, 8
    else:
        default_tokens, default_heads = 32768, 0
    return (
        int(tokens) if tokens else default_tokens,
        int(heads) if heads else default_heads,
    )


def lowmem_forward(self, x, coords_mapping, modality_mapping, varlen_handler, local_attn_handler):
    """Drop-in for ``Transformer.forward``; eager, slice by slice."""
    from inference.infra.distributed import psm
    from inference.infra.parallelism.context_parallel import ulysses_scheduler
    from inference.model import magi2_refiner as R

    if psm.get_world_size("cp") > 1:
        # Context-parallel runs already hold 1/cp of the sequence per rank.
        return self._magi2_stock_forward(
            x, coords_mapping, modality_mapping, varlen_handler, local_attn_handler
        )

    tokens, heads = _budget()
    log = os.environ.get("MAGI2_REFINER_LOWMEM_LOG", "0") == "1"
    if log:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

    ulysses_scheduler().reset()
    x = ulysses_scheduler().dispatch(x)
    coords_mapping = ulysses_scheduler().dispatch(coords_mapping)
    modality_mapping = ulysses_scheduler().dispatch(modality_mapping)
    cp_split_sizes = ulysses_scheduler().cp_split_sizes

    dispatcher = R.ModalityDispatcher(modality_mapping, 3)
    perm = dispatcher.permute_mapping
    group_sizes = [int(s) for s in dispatcher.group_size.tolist()]
    n_tok = x.shape[0]
    cfg = self.config
    pre = self.pre_adapter
    post = self.post_adapter
    device = x.device

    from inference.utils.layer_offload import enabled, park_cuda_weights, raise_if_interrupted, weights_on

    if enabled() and _small_card(device):
        # ComfyUI fully loads this 13 GiB file ("full load: True", 0 MB free)
        # on a 16 GiB card. The clip's activations then have no dedicated
        # memory and every window's workspace sticks in Windows shared GPU
        # memory, so step 0 never ticks. Bigger cards already have room; do
        # not stream them.
        parked = park_cuda_weights(self)
        if parked >= (1 << 30):
            logging.getLogger(__name__).info(
                "[MAGI-2] refiner weights were resident (%.2f GiB). Moved back to RAM; "
                "one layer is copied to the GPU at a time.",
                parked / 2**30,
            )

    if not enabled():
        probe = self.block.layers[0].attention.linear_qkv.weight
        if probe.device != device:
            raise RuntimeError(
                "MAGI2_REFINER_LOWMEM=1 with layer offload off needs the refiner weights on the GPU "
                f"(found {probe.device})"
            )

    with weights_on(pre, device):
        rope = pre.rope(coords_mapping)
        sin_emb, cos_emb = rope.tensor_split(2, -1)
        embedders = (
            (pre.video_embedder, pre.config.video_in_channels),
            (pre.audio_embedder, pre.config.audio_in_channels),
            (pre.text_embedder, pre.config.text_in_channels),
        )
        hidden = torch.empty(n_tok, pre.config.hidden_size, dtype=cfg.params_dtype, device=device)
        for modality, a, b in _slices(group_sizes, tokens):
            embedder, channels = embedders[modality]
            hidden[a:b] = embedder(x[perm[a:b], :channels]).to(x.dtype)

    for layer in self.block.layers:
        raise_if_interrupted()
        with weights_on(layer, device):
            hidden = _layer_forward(
                layer, hidden, cos_emb, sin_emb, perm, group_sizes, local_attn_handler,
                cp_split_sizes, tokens, heads,
            )
        # Weights are back in RAM. Drop the reservation before the next layer copies in.
        _release_cache(device)

    with weights_on(post, device):
        x_out = torch.zeros(
            n_tok,
            max(post.config.video_in_channels, post.config.audio_in_channels),
            device=device,
            dtype=hidden.dtype,
        )
        heads_out = (
            (post.final_norm_video, post.final_linear_video, post.config.video_in_channels),
            (post.final_norm_audio, post.final_linear_audio, post.config.audio_in_channels),
        )
        for modality, a, b in _slices(group_sizes, tokens):
            if modality >= len(heads_out):
                continue
            norm, linear, channels = heads_out[modality]
            y = linear(norm(hidden[a:b].to(norm.weight.dtype)))
            x_out[perm[a:b], :channels] = y.to(x_out.dtype)
            del y
    del hidden

    x_out = ulysses_scheduler().undispatch(x_out)
    if log:
        torch.cuda.synchronize()
        print(
            f"[magi2 refiner lowmem] forward tokens={n_tok} slice={tokens} heads={heads} "
            f"time={time.perf_counter() - t0:.2f}s "
            f"peak_alloc={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB "
            f"peak_reserved={torch.cuda.max_memory_reserved() / 2**30:.2f}GiB",
            flush=True,
        )
    return x_out


def install(transformer_cls) -> None:
    """Route ``Transformer.forward`` to the low-memory path (stock one kept)."""
    if getattr(transformer_cls, "_magi2_stock_forward", None) is None:
        transformer_cls._magi2_stock_forward = transformer_cls.forward
        transformer_cls.forward = lowmem_forward
