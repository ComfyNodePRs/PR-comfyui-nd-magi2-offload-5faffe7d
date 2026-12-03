"""MAGI-2-preview as a ComfyUI model type.

Importing this module registers the model with ComfyUI core, without editing core:

* ``comfy.model_detection.detect_unet_config`` is wrapped so a state dict with the
  MAGI-2 key signature is recognised (everything else goes to the original function);
* a model config is added to ``comfy.supported_models.models``.

After that the stock **Load Diffusion Model** node returns a normal ``MODEL`` for
``magi2_preview_nvfp4_comfy.safetensors`` (made by the fork's
``scripts/convert_comfy_checkpoint.py``), ComfyUI's model management loads and unloads
it, and stock guiders and samplers drive it.

The denoiser is the MAGI-2 fork's own ``Transformer`` (NVFP4 expert storage, Triton
MoE kernel). It is built on the ``meta`` device and the checkpoint is assigned into
it, so nothing is copied or converted at load time. The latent is ComfyUI's joint
audio-video ``NestedTensor``: video ``[B, 48, T, H/16, W/16]`` in the raw Wan2.2 VAE
space and audio ``[B, 64, L]`` in the raw Stable Audio Open VAE space.

The fork's modules are plain ``torch.nn`` modules: the whole model must be on the GPU
to run. Low-VRAM partial loading is not supported.
"""

import logging
import math
import os
import weakref

import torch

import comfy.conds
import comfy.latent_formats
import comfy.model_base
import comfy.model_detection
import comfy.model_management
import comfy.model_patcher
import comfy.nested_tensor
import comfy.sd
import comfy.supported_models
import comfy.supported_models_base
import comfy.utils

from .fork_env import image_numerics, prepare_fork_import

IMAGE_MODEL = "magi2_preview"
REFINER_IMAGE_MODEL = "magi2_refiner"
REFINER_SIGNATURE_KEYS = (
    "block.layers.0.mlp.up_gate_proj.weight",
    "pre_adapter.video_embedder.weight",
    "pre_adapter.audio_embedder.weight",
    "post_adapter.final_linear_video.weight",
)
SIGNATURE_KEYS = (
    "block.layers.0.mhc_norm.weight",
    "pre_adapter.video_embedder.weight",
    "pre_adapter.audio_embedder.weight",
    "post_adapter.final_linear_audio.weight",
)
LAYOUT_SUFFIX = "moe_mlp.W_gate_bscale"  # present only in the converted (device-layout) file
EXPERT_BUFFERS = tuple(f"{n}{s}" for n in ("W_gate", "W_up", "W_down") for s in ("_bscale", "_scale"))

# Inference memory beyond the weights, measured at 540p (57.9k tokens per forward):
# 81.8 GiB peak with 67.5 GiB of weights. One layer's dequantised experts are 5.6 GiB.
BASE_INFERENCE_BYTES = 6.5 * 2**30
BYTES_PER_TOKEN = 150e3


# -----------------------------------------------------------------------------
# Loading and unloading: all on the GPU or all on disk
# -----------------------------------------------------------------------------


class FileBackedMixin:
    """For a module whose weights were assigned from a checkpoint's memory map.

    Moving it to the GPU copies the weights there as usual. Moving it back to
    the CPU does not copy 67 GiB into host RAM: the tensors are simply pointed
    at the memory map again. ``_magi2_released`` means that map was closed to
    free RAM; the next ``load`` reads the file again."""

    _magi2_source = None
    _magi2_released = False
    _magi2_ckpt_path = None

    def _apply(self, fn, recurse=True):
        source = self._magi2_source
        if source is not None and not self._magi2_released:
            target = fn(torch.empty(0)).device
            current = next(iter(self.parameters())).device
            if target.type == "cpu" and current.type != "cpu":
                self.load_state_dict(source, strict=False, assign=True)
                return self
        return super()._apply(fn, recurse)


_LOADING_CKPT = {"path": None}
_TRACKED = []  # weakrefs to MAGI2ModelPatcher; the graph owns the real ones


def _remember_ckpt(path):
    if isinstance(path, str) and path:
        _LOADING_CKPT["path"] = os.path.realpath(path)
        _LOADING_CKPT["fresh"] = True


def _take_ckpt():
    """Path of the file just opened by ``load_torch_file``, once."""
    if not _LOADING_CKPT.get("fresh"):
        return None
    _LOADING_CKPT["fresh"] = False
    return _LOADING_CKPT.get("path")


def _track(patcher):
    _TRACKED.append(weakref.ref(patcher))


def _alive_patchers():
    alive = []
    keep = []
    for ref in _TRACKED:
        obj = ref()
        if obj is not None:
            keep.append(ref)
            alive.append(obj)
    _TRACKED[:] = keep
    return alive


def _release_mmap(module):
    """Drop the file map behind ``module``. Returns bytes released, 0 if already
    released, -1 if it cannot be reloaded later."""
    if getattr(module, "_magi2_released", False):
        return 0
    path = getattr(module, "_magi2_ckpt_path", None)
    if not path or not os.path.isfile(path):
        return -1
    nbytes = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        if tensor is None or tensor.is_meta:
            continue
        try:
            nbytes += tensor.untyped_storage().nbytes()
        except Exception:
            nbytes += tensor.numel() * tensor.element_size()
    source = module._magi2_source
    module._magi2_source = None
    try:
        module.to("meta")
    except Exception:
        with torch.no_grad():
            for param in module.parameters():
                param.data = torch.empty(param.shape, dtype=param.dtype, device="meta")
            for buf in module.buffers():
                buf.data = torch.empty(buf.shape, dtype=buf.dtype, device="meta")
    module._magi2_released = True
    module._magi2_ckpt_path = path
    if isinstance(source, dict):
        source.clear()
    return nbytes


def _magi_modules():
    """Preview and refiner modules this process still holds.

    The graph keeps the real patchers. ``current_loaded_models`` is the other
    place ComfyUI can still point at a model after sampling.
    """
    patchers = _alive_patchers()
    loaded = getattr(comfy.model_management, "current_loaded_models", None) or ()
    for item in loaded:
        patcher = getattr(item, "model", None)
        if patcher is not None:
            patchers.append(patcher)
    seen = set()
    found = []
    for patcher in patchers:
        model = getattr(patcher, "model", None)
        module = getattr(model, "diffusion_model", None)
        if module is None or id(module) in seen:
            continue
        if isinstance(model, MAGI2Refiner):
            kind = "refiner"
        elif isinstance(model, MAGI2Preview):
            kind = "preview"
        else:
            continue
        seen.add(id(module))
        found.append((kind, module))
    return found


def _forget_loaded(released_ids):
    """Drop released models from ComfyUI's loaded list so the next run calls ``load``.

    Leaving them there skips ``load``, and a module moved to ``meta`` would then
    sample with empty weights.
    """
    loaded = getattr(comfy.model_management, "current_loaded_models", None)
    if not loaded or not released_ids:
        return
    kept = []
    for item in list(loaded):
        patcher = getattr(item, "model", None)
        module = getattr(getattr(patcher, "model", None), "diffusion_model", None)
        if module is not None and id(module) in released_ids:
            continue
        kept.append(item)
    loaded[:] = kept


def unload_magi_memory(free_ram=False, verbose=False):
    """Drop both MAGI-2 models off the GPU, including Windows shared GPU memory.

    The refiner checkpoint map (~13 GiB) is always closed. ``free_ram`` also
    closes the preview map (~67 GiB). The next run of a released model reads
    its file again.
    """
    import gc

    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()
    try:
        from inference.utils.layer_offload import park_cuda_weights
    except Exception:
        park_cuda_weights = None
    parked = 0
    freed = {"preview": 0, "refiner": 0}
    missed = {"preview": 0, "refiner": 0}
    released_ids = set()
    for kind, module in _magi_modules():
        if park_cuda_weights is not None:
            parked += int(park_cuda_weights(module) or 0)
        # The refiner is the one left behind after its sampler. Always unmap it.
        # The preview map is the 67 GiB file and stays until free_ram is on.
        if kind == "refiner" or free_ram:
            released = _release_mmap(module)
            if released < 0:
                missed[kind] += 1
            else:
                freed[kind] += max(0, released)
                released_ids.add(id(module))
    _forget_loaded(released_ids)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ipc_collect = getattr(torch.cuda, "ipc_collect", None)
        if ipc_collect is not None:
            ipc_collect()
    for kind, count in missed.items():
        if count:
            logging.warning(
                "[MAGI-2] %s weights are still in RAM: the checkpoint path was not recorded. "
                "Restart ComfyUI so the loader runs once under this version; the next unload can unmap them.",
                kind,
            )
    if verbose:
        logging.info(
            "[MAGI-2] unloaded refiner file map %.2f GiB, preview file map %.2f GiB, "
            "CUDA weights parked %.2f GiB.%s",
            freed["refiner"] / 2**30,
            freed["preview"] / 2**30,
            parked / 2**30,
            "" if free_ram else " Preview map stays in RAM (free_ram is off).",
        )
    return freed["preview"] + freed["refiner"]


class MAGI2ModelPatcher(comfy.model_patcher.ModelPatcher):
    """MAGI-2's modules are plain torch modules running custom kernels: they work
    fully on the GPU or not at all. This patcher never loads or unloads a part."""

    def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
        self._ensure_weights()
        # The weights need most of the card in one go. Hand PyTorch's cached blocks
        # (left by a previous load or by sampling) back first, or the allocator can
        # fail to fit them although enough memory is free in total.
        from .nodes_model import release_text_encoder

        release_text_encoder(only_gpu=True)  # a text encoder on the GPU ("gpu (low RAM)") leaves first
        comfy.model_management.soft_empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Layer streaming: keep the 67 GiB NVFP4 stack in CPU RAM. TransformerBlock
        # moves one layer to the GPU per forward. full_load to CUDA does not fit
        # on a 16 GB card.
        if os.environ.get("MAGI2_LAYER_OFFLOAD", "0") == "1":
            try:
                from inference.utils.vram_budget import info_enabled
                quiet = not info_enabled("runtime")
            except Exception:
                quiet = True
            if not quiet:
                logging.info("[MAGI-2 offload] keeping the denoiser on CPU; streaming one layer at a time")
            return super().load(
                torch.device("cpu"),
                lowvram_model_memory=0,
                force_patch_weights=force_patch_weights,
                full_load=True,
            )
        return super().load(device_to, lowvram_model_memory=0, force_patch_weights=force_patch_weights, full_load=True)

    def _ensure_weights(self):
        """Read the checkpoint back if a free-RAM unload closed its memory map."""
        module = self.model.diffusion_model
        if not getattr(module, "_magi2_released", False):
            return
        path = getattr(module, "_magi2_ckpt_path", None) or getattr(self, "_magi2_ckpt_path", None)
        if not path or not os.path.isfile(path):
            raise RuntimeError(
                "MAGI-2 weights were released from RAM and the checkpoint cannot be reopened "
                f"({path}). Load the diffusion model again."
            )
        sd = comfy.utils.load_torch_file(path)
        self.model.load_model_weights(sd)
        _take_ckpt()  # reload opened the file; don't attach that path to the next model
        module._magi2_released = False
        module._magi2_ckpt_path = os.path.realpath(path)
        self._magi2_ckpt_path = module._magi2_ckpt_path

    def clone(self):
        cloned = super().clone()
        if type(cloned) is not MAGI2ModelPatcher:
            cloned.__class__ = MAGI2ModelPatcher
        path = getattr(self, "_magi2_ckpt_path", None)
        if path:
            cloned._magi2_ckpt_path = path
            if getattr(cloned.model, "diffusion_model", None) is not None:
                cloned.model.diffusion_model._magi2_ckpt_path = path
        _track(cloned)
        return cloned

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        return 0  # nothing freed in part; the caller then unloads the whole model

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
        # LoRA and weight-diff patches apply to the floating-point weights (attention,
        # MLP linears, router, norms). The NVFP4 expert tensors are packed 4-bit codes:
        # a delta cannot be added to them, so such patches are dropped with a warning.
        state = self.model.state_dict()
        usable, skipped = {}, []
        for key, value in patches.items():
            name = key[0] if isinstance(key, tuple) else key
            target = state.get(name)
            if target is not None and not target.is_floating_point():
                skipped.append(name)
            else:
                usable[key] = value
        if skipped:
            logging.warning(
                "[MAGI-2] %d patch(es) target NVFP4 expert tensors and were not applied, e.g. %s",
                len(skipped), skipped[0],
            )
        return super().add_patches(usable, strength_patch, strength_model)


# -----------------------------------------------------------------------------
# Denoiser: the fork's Transformer behind ComfyUI's calling convention
# -----------------------------------------------------------------------------

_DENOISER_CLASS = None


def _cache_key(options):
    uuids = options.get("uuids")
    if uuids:
        return tuple(uuids)
    flags = options.get("cond_or_uncond")
    if flags:
        return ("cond", tuple(flags))
    return ("only",)


def _cache_sub(tensor):
    return tensor.detach().reshape(-1)[::8].float().cpu()


def _cache_mad(a, b):
    n = min(a.numel(), b.numel())
    if n == 0:
        return 0.0
    return float((a.flatten()[:n] - b.flatten()[:n]).abs().mean())


def _cache_state(module, t_value):
    """One state for the whole sample. A rising timestep means a new run."""
    state = getattr(module, "_magi2_step_state", None)
    if state is None or state.get("last_t") is None or t_value > state["last_t"] + 0.5:
        state = {
            "last_t": t_value, "slots": {}, "skipped": 0, "ran": 0,
            "skip_mark": None, "skip_key": None, "logged_t": None, "announced": False,
        }
        module._magi2_step_state = state
    else:
        state["last_t"] = t_value
    return state


def _step_position(timestep, options):
    """Where this call sits in the current run, as a fraction of its own steps.

    ``start_percent`` / ``end_percent`` are that fraction. They are not a slice
    of a fixed 100-step schedule, and they are not a slice of the noise level
    (with shift 7 the noise is still high halfway through the steps).
    """
    t_value = float(timestep.flatten()[0])
    index = options.get("magi2_step_index")
    total = options.get("magi2_step_total")
    if index is not None and total:
        total = max(int(total), 1)
        index = min(max(int(index), 0), total - 1)
        return t_value, index, total, index / max(total - 1, 1)
    sigmas = options.get("sample_sigmas")
    if torch.is_tensor(sigmas) and sigmas.numel() > 1:
        vals = sigmas.detach().float().flatten().cpu()
        target = t_value / 1000.0 if t_value > 1.5 else t_value
        index = int(torch.argmin((vals - target).abs()))
        total = int(vals.numel() - 1) if float(vals[-1]) < 1e-4 else int(vals.numel())
        total = max(total, 1)
        index = min(index, total - 1)
        return t_value, index, total, index / max(total - 1, 1)
    return t_value, None, None, 1.0 - min(max(t_value, 0.0), 1000.0) / 1000.0


def _cache_note(state, t_value, message, enabled):
    if not enabled or state.get("logged_t") == t_value:
        return
    state["logged_t"] = t_value
    logging.info("[MAGI-2] step cache: %s", message)


def _step_label(index, total):
    if index is None or not total:
        return "step ?"
    return f"step {index + 1}/{total}"


def _step_cache_try(module, video, audio, timestep, options, cfg):
    """Reuse the last real step's residual when the latent is barely moving.

    A hit returns before any layer is copied to the GPU. Positive and negative
    (CFG) are cached separately; if one of them skips a timestep, the other
    skips it too.
    """
    t_value, index, total, progress = _step_position(timestep, options)
    state = _cache_state(module, t_value)
    verbose = bool(cfg.get("verbose"))
    if verbose and not state["announced"]:
        state["announced"] = True
        logging.info(
            "[MAGI-2] step cache on: threshold %s, window %s–%s of this run (%s steps)",
            cfg["threshold"], cfg["start"], cfg["end"], total if total else "?",
        )
    label = _step_label(index, total)
    key = _cache_key(options)
    slot = state["slots"].get(key)
    if slot is None or "residual" not in slot:
        _cache_note(state, t_value, f"{label} full (no cache yet)", verbose)
        return None
    if not (cfg["start"] <= progress <= cfg["end"]):
        _cache_note(state, t_value, f"{label} full (outside {cfg['start']:.2f}–{cfg['end']:.2f})", verbose)
        return None
    forced = state.get("skip_mark") == t_value and state.get("skip_key") != key
    if not forced:
        if slot.get("rate_v") is None:
            _cache_note(state, t_value, f"{label} full (measuring how fast the latent moves)", verbose)
            return None
        change_v = _cache_mad(_cache_sub(video), slot["x_v"])
        change_a = _cache_mad(_cache_sub(audio), slot["x_a"])
        rel_v = slot["rate_v"] * change_v / slot["norm_v"]
        rel_a = slot["rate_a"] * change_a / slot["norm_a"] if slot["norm_a"] > 1e-3 else 0.0
        approx = max(rel_v, rel_a)
        slot["accum"] = slot.get("accum", 0.0) + approx
        if slot["accum"] >= cfg["threshold"]:
            _cache_note(
                state, t_value,
                f"{label} full (change {slot['accum']:.3f} >= {cfg['threshold']:.3f}; "
                f"{state['skipped']} skipped, {state['ran']} full)",
                verbose,
            )
            return None
    residual_v, residual_a = slot["residual"]
    out_v = video.float() + residual_v.to(device=video.device, dtype=torch.float32)
    out_a = audio.float() + residual_a.to(device=audio.device, dtype=torch.float32)
    state["skipped"] += 1
    state["skip_mark"] = t_value
    state["skip_key"] = key
    accum = slot.get("accum", 0.0)
    _cache_note(
        state, t_value,
        f"{label} skipped (change {accum:.3f} < {cfg['threshold']:.3f}; "
        f"{state['skipped']} skipped, {state['ran']} full)",
        verbose,
    )
    return out_v, out_a


def _step_cache_store(module, video, audio, out_v, out_a, timestep, options):
    t_value = float(timestep.flatten()[0])
    state = _cache_state(module, t_value)
    key = _cache_key(options)
    prev = state["slots"].get(key)
    x_v, x_a = _cache_sub(video), _cache_sub(audio)
    o_v, o_a = _cache_sub(out_v), _cache_sub(out_a)
    rate_v = rate_a = None
    if prev is not None and "o_v" in prev:
        in_v = _cache_mad(x_v, prev["x_v"])
        in_a = _cache_mad(x_a, prev["x_a"])
        out_cv = _cache_mad(o_v, prev["o_v"])
        out_ca = _cache_mad(o_a, prev["o_a"])
        rate_v = out_cv / in_v if in_v > 1e-8 else prev.get("rate_v")
        rate_a = out_ca / in_a if in_a > 1e-8 else prev.get("rate_a")
    state["slots"][key] = {
        "residual": ((out_v - video).detach().float().cpu(), (out_a - audio).detach().float().cpu()),
        "x_v": x_v,
        "x_a": x_a,
        "o_v": o_v,
        "o_a": o_a,
        "rate_v": rate_v,
        "rate_a": rate_a,
        "norm_v": float(out_v.detach().float().abs().mean()) + 1e-6,
        "norm_a": float(out_a.detach().float().abs().mean()) + 1e-6,
        "accum": 0.0,
    }
    state["ran"] += 1
    state["skip_mark"] = None


def _denoiser_class():
    """The wrapper class, created on first use so that ComfyUI start-up does not
    import the fork (Triton, kernels)."""
    global _DENOISER_CLASS
    if _DENOISER_CLASS is not None:
        return _DENOISER_CLASS

    fork = prepare_fork_import()
    from inference.common.magi2_config import load_config
    from inference.model.magi2_preview import Transformer, reset_comfy_attention, use_comfy_attention
    from inference.pipeline.preview_data_proxy import Magi2DataProxy, ModelInput

    class MAGI2Denoiser(FileBackedMixin, Transformer):
        def __init__(self, dtype=None, device=None, operations=None, **kwargs):
            config = load_config(os.path.join(fork, "configs", "local", "1gpu_preview.json"))
            # No storage is allocated here; load_state_dict(assign=True) supplies it.
            with torch.device("meta"):
                super().__init__(config.arch_config, ep_size=1)
            # The fork keeps the expert scales out of its state dict; ComfyUI should
            # see, load, move and account for every tensor.
            for module in self.modules():
                for name in EXPERT_BUFFERS:
                    if name in module._buffers:
                        module._non_persistent_buffers_set.discard(name)
            self.data_proxy = Magi2DataProxy(config.evaluation_config.data_proxy_config)
            self.dtype = torch.bfloat16
            # MAGI-2's own pipeline gives the model the integer timestep (trunc(sigma*1000)).
            self.integer_timesteps = os.environ.get("MAGI2_COMFY_EXACT_TIMESTEP", "0") != "1"

        def _single_input(self, video, audio, context, t_norm, ref=None):
            _, _, frames, height, width = video.shape
            length = audio.shape[1]
            device = video.device
            return ModelInput(
                x_t=video,
                audio_x_t=audio,
                audio_feat_len=torch.tensor([length], device=device),
                txt_feat=context,
                txt_feat_len=torch.tensor([context.shape[1]], device=device),
                t=t_norm,
                per_token_video_t=t_norm.view(1, 1, 1, 1, 1).expand(1, 1, frames, height, width).clone(),
                per_token_audio_t=t_norm.view(1, 1, 1).expand(1, length, 1).clone(),
                ref_audio_feat=torch.zeros(1, 0, audio.shape[2], dtype=audio.dtype, device=device),
                ref_audio_feat_len=torch.tensor([0], device=device),
                ref_video_feat=torch.zeros_like(video),
                ref_video_feat_len=torch.tensor([0], device=device),
                # Conditioning image(s): clean VAE latents packed as extra tokens, each
                # prefixed by the text embedding pooled over its <Figure N> mention.
                ref_image_feat=None if ref is None else ref["feat"].to(device=device, dtype=torch.float32),
                ref_image_feat_len=None if ref is None else ref["feat_len"].to(device=device),
                ref_image_special_token_embedding=None if ref is None else ref["special"].to(device=device, dtype=torch.bfloat16),
            )

        def forward(self, x, timestep, context=None, transformer_options={}, magi2_ref=None, **kwargs):
            if not isinstance(x, (list, tuple)) or len(x) != 2:
                raise RuntimeError(
                    "MAGI-2 needs a joint video+audio latent (use the Empty MAGI-2 Latent node); "
                    "got a single-stream latent"
                )
            if context is None:
                raise RuntimeError("MAGI-2 needs text conditioning (use the MAGI-2 Text Encode node)")
            budget = (transformer_options or {}).get("magi2_vram")
            if budget or "magi2_verbose" in (transformer_options or {}):
                from inference.utils.vram_budget import set_budget, set_verbose

                set_verbose("runtime", bool((transformer_options or {}).get("magi2_verbose", False)))
                if budget:
                    set_budget(budget)
            video, audio = x
            device = video.device
            probe = self.pre_adapter.video_embedder.weight
            layer_offload = os.environ.get("MAGI2_LAYER_OFFLOAD", "0") == "1"
            if layer_offload:
                if probe.device.type == "meta":
                    raise RuntimeError("MAGI-2 weights are still on the meta device; the checkpoint did not load")
            elif probe.device != device or probe.device.type != "cuda":
                raise RuntimeError(
                    f"MAGI-2 must be fully loaded on the GPU to run (weights are on {probe.device}, "
                    f"latents on {device}). It needs about 82 GiB of VRAM; low-VRAM partial loading "
                    "is not supported."
                )
            videos, audios = [], []
            override = (transformer_options or {}).get("optimized_attention_override")
            cache_cfg = (transformer_options or {}).get("magi2_step_cache")
            token = use_comfy_attention(override)
            try:
                with image_numerics():
                    for i in range(video.shape[0]):
                        v_in = video[i : i + 1].float()
                        a_in = audio[i : i + 1].float()
                        t = timestep[i].float()
                        if cache_cfg is not None and video.shape[0] == 1:
                            cached = _step_cache_try(self, v_in, a_in, t, transformer_options, cache_cfg)
                            if cached is not None:
                                videos.append(cached[0])
                                audios.append(cached[1])
                                continue
                        if self.integer_timesteps:
                            t = torch.floor(t)
                        model_input = self._single_input(
                            v_in,
                            a_in.transpose(1, 2),  # ComfyUI [B, 64, L] -> MAGI-2 [B, L, 64]
                            context[i : i + 1].to(torch.bfloat16),
                            (t / 1000.0).reshape(1),
                            ref=magi2_ref,
                        )
                        packed = self.data_proxy.process_input(model_input)
                        output = Transformer.forward(self, *packed)
                        del packed
                        out_video, out_audio = self.data_proxy.process_output(output)
                        del output
                        out_video = out_video.float()
                        out_audio = out_audio.float().transpose(1, 2)
                        if cache_cfg is not None and video.shape[0] == 1:
                            _step_cache_store(self, v_in, a_in, out_video, out_audio, timestep[i], transformer_options)
                        videos.append(out_video)
                        audios.append(out_audio)
            finally:
                reset_comfy_attention(token)
            return [torch.cat(videos, dim=0), torch.cat(audios, dim=0)]

    _DENOISER_CLASS = MAGI2Denoiser
    return MAGI2Denoiser


def _make_denoiser(**kwargs):
    kwargs.pop("image_model", None)
    return _denoiser_class()(**kwargs)


# -----------------------------------------------------------------------------
# Refiner (the 1080p stage): video-only latent, no time input
# -----------------------------------------------------------------------------

_REFINER_CLASS = None


def _refiner_class():
    global _REFINER_CLASS
    if _REFINER_CLASS is not None:
        return _REFINER_CLASS

    fork = prepare_fork_import()
    from inference.common.magi2_config import load_config
    from inference.model.magi2_refiner import Transformer as RefinerTransformer
    from inference.pipeline.inference_engine import EvalInput
    from inference.pipeline.refiner_data_proxy import Magi2RefinerDataProxy

    if os.environ.get("MAGI2_REFINER_LOWMEM", "0") == "1":
        # Install even if this module was imported before the env switch: the
        # stock compiled forward materialises a full-sequence fp32 MLP (~22 GiB
        # at the user's 1080p latent) and that alone spills into shared memory.
        from inference.model.refiner_lowmem import install as _install_refiner_lowmem

        _install_refiner_lowmem(RefinerTransformer)

    class MAGI2RefinerDenoiser(FileBackedMixin, RefinerTransformer):
        def __init__(self, dtype=None, device=None, operations=None, **kwargs):
            config = load_config(os.path.join(fork, "configs", "local", "1gpu_refiner.json"))
            with torch.device("meta"):
                super().__init__(config.magi2_refiner_arch_config)
            self.data_proxy = Magi2RefinerDataProxy(config.evaluation_config.magi2_refiner_data_proxy_config)
            self.dtype = torch.bfloat16

        def forward(self, x, timestep, context=None, transformer_options={}, **kwargs):
            if isinstance(x, (list, tuple)):
                raise RuntimeError(
                    "The MAGI-2 refiner takes a video-only latent (use the MAGI-2 Refiner Latent node), "
                    "not the joint video+audio latent"
                )
            if context is None:
                raise RuntimeError("MAGI-2 refiner needs text conditioning (use the MAGI-2 Text Encode node)")
            device = x.device
            probe = self.pre_adapter.video_embedder.weight
            layer_offload = os.environ.get("MAGI2_LAYER_OFFLOAD", "0") == "1"
            if layer_offload:
                if probe.device.type == "meta":
                    raise RuntimeError("MAGI-2 refiner weights are still on the meta device; the checkpoint did not load")
            elif probe.device != device or probe.device.type != "cuda":
                raise RuntimeError(
                    f"The MAGI-2 refiner must be fully loaded on the GPU to run (weights are on {probe.device}, "
                    f"latents on {device}). At 1080p it needs about 55 GiB of VRAM."
                )
            videos = []
            warned = getattr(self, "_refiner_size_warned", False)
            override = (transformer_options or {}).get("optimized_attention_override")
            from inference.model.flex_block_attn import reset_refiner_attention, use_refiner_attention

            # The refiner's windows never went through Comfy's attention, so Kitchen
            # and Sage on this model did nothing. Same override the preview uses.
            token = use_refiner_attention(override)
            try:
                with image_numerics():
                    for i in range(x.shape[0]):
                        video = x[i : i + 1].float()
                        if not warned and video.ndim == 5:
                            tokens = int(video.shape[2] * video.shape[3] * video.shape[4])
                            # 1080p x 10s is about 514k video tokens. The fp32 residual
                            # of that clip is ~8 GiB; together with one layer it fits
                            # 16 GiB, and past ~600k it starts spilling.
                            if tokens > 600_000:
                                logging.warning(
                                    "[MAGI-2] refiner latent is %d video tokens. On a 16 GiB card "
                                    "stay at or under 1080p for 10s (~514k); this one may spill "
                                    "into shared GPU memory. A shorter clip or a smaller frame fits. "
                                    "Re-encoding a saved mp4 counts pixel frames, so a 25/30 fps file "
                                    "is much longer than the preview latent of the same seconds.",
                                    tokens,
                                )
                                self._refiner_size_warned = True
                                warned = True
                        text = context[i : i + 1].float()
                        # No audio tokens: the shipping configuration refines the video only.
                        empty_audio = torch.zeros(1, 0, 64, dtype=torch.float32, device=device)
                        eval_input = EvalInput(
                            x_t=video,
                            audio_x_t=empty_audio,
                            audio_feat_len=torch.tensor([0]),
                            txt_feat=text,
                            txt_feat_len=torch.tensor([text.shape[1]]),
                            ref_audio_feat=empty_audio,
                            ref_audio_feat_len=torch.tensor([0]),
                            ref_video_feat=torch.empty_like(video),
                            ref_video_feat_len=torch.tensor([0]),
                        )
                        packed = self.data_proxy.process_input(eval_input)
                        output = RefinerTransformer.forward(self, *packed)
                        del packed
                        out_video, _ = self.data_proxy.process_output(output)
                        del output
                        videos.append(out_video.float().reshape(video.shape))
            finally:
                reset_refiner_attention(token)
            return torch.cat(videos, dim=0)

    _REFINER_CLASS = MAGI2RefinerDenoiser
    return MAGI2RefinerDenoiser


def _make_refiner(**kwargs):
    kwargs.pop("image_model", None)
    return _refiner_class()(**kwargs)


# -----------------------------------------------------------------------------
# ComfyUI model class, latent format and config
# -----------------------------------------------------------------------------


class MAGI2Latent(comfy.latent_formats.Wan22):
    """LATENT dicts hold raw VAE-space latents, like every other ComfyUI model.
    The Wan2.2 mean/std normalisation applies to the video stream only, so it is
    done in the model class (the sampler hands over one packed tensor); here it
    is an identity. The preview colour factors are inherited."""

    def process_in(self, latent):
        return latent

    def process_out(self, latent):
        return latent


class MAGI2Preview(comfy.model_base.BaseModel):
    def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLOW, device=None):
        super().__init__(model_config, model_type, device=device, unet_model=_make_denoiser)
        self._wan22 = comfy.latent_formats.Wan22()

    def load_model_weights(self, sd, unet_prefix="", assign=False):
        to_load = {}
        for key in list(sd.keys()):
            if key.startswith(unet_prefix):
                to_load[key[len(unet_prefix) :]] = sd.pop(key)
        # Always assign: the model was built without storage. Tensors stay backed by
        # the file's memory map until ComfyUI moves them to the GPU.
        missing, unexpected = self.diffusion_model.load_state_dict(to_load, strict=False, assign=True)
        if missing or unexpected:
            raise RuntimeError(
                f"MAGI-2 checkpoint does not match the model: {len(missing)} missing "
                f"(e.g. {missing[:3]}), {len(unexpected)} unexpected (e.g. {unexpected[:3]})"
            )
        leftover = [n for n, t in self.diffusion_model.state_dict().items() if t.device.type == "meta"]
        if leftover:
            raise RuntimeError(f"MAGI-2: {len(leftover)} tensors have no data after loading, e.g. {leftover[:3]}")
        self.diffusion_model._magi2_source = to_load  # file-backed tensors, for unloading without a RAM copy
        return self

    # --- per-stream latent normalisation -------------------------------------

    def _map_video(self, latent, fn):
        if getattr(latent, "is_nested", False):
            streams = latent.unbind()
            return comfy.nested_tensor.NestedTensor([fn(streams[0])] + list(streams[1:]))
        shapes = self.latent_shapes
        if shapes is not None and len(shapes) > 1:
            streams = comfy.utils.unpack_latents(latent, shapes)
            streams[0] = fn(streams[0])
            return comfy.utils.pack_latents(streams)[0]
        if latent.ndim == 5:
            return fn(latent)
        return latent

    def process_latent_in(self, latent):
        return self._map_video(latent, self._wan22.process_in)

    def process_latent_out(self, latent):
        return self._map_video(latent, self._wan22.process_out)

    # --- conditioning ---------------------------------------------------------

    def extra_conds(self, **kwargs):
        out = super().extra_conds(**kwargs)
        cross_attn = kwargs.get("cross_attn", None)
        if cross_attn is not None:
            # CONDRegular: conds of different token counts are run separately, never
            # padded into one batch (MAGI-2 has no text attention mask here).
            out["c_crossattn"] = comfy.conds.CONDRegular(cross_attn)
        latent_shapes = kwargs.get("latent_shapes", None)
        if latent_shapes is not None and len(latent_shapes) > 1:
            out["latent_shapes"] = comfy.conds.CONDConstant(latent_shapes)
        ref = kwargs.get("magi2_ref_image", None)
        if ref is not None:
            out["magi2_ref"] = comfy.conds.CONDConstant(ref)  # a dict: left alone by the dtype cast
        return out

    def memory_required(self, input_shape, cond_shapes={}):
        # The forward runs one batch item at a time, so batch size does not scale it.
        tokens = math.prod(input_shape[1:]) / 48.0 + 1024
        return BASE_INFERENCE_BYTES + tokens * BYTES_PER_TOKEN


class MAGI2Refiner(comfy.model_base.BaseModel):
    """The 1080p refiner. MAGI-2 starts it from the upscaled 540p latent mixed with
    noise by its own rule (see the MAGI-2 Refiner Latent node) and then runs a full
    flow schedule over it; the model has no time input. So the sampler must not
    re-noise or rescale the latent it is given."""

    def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLOW, device=None):
        super().__init__(model_config, model_type, device=device, unet_model=_make_refiner)
        sampling = self.model_sampling

        def noise_scaling(sigma, noise, latent_image, max_denoise=False):
            return latent_image

        def inverse_noise_scaling(sigma, latent):
            return latent

        sampling.noise_scaling = noise_scaling
        sampling.inverse_noise_scaling = inverse_noise_scaling

    load_model_weights = MAGI2Preview.load_model_weights

    def extra_conds(self, **kwargs):
        out = super().extra_conds(**kwargs)
        cross_attn = kwargs.get("cross_attn", None)
        if cross_attn is not None:
            out["c_crossattn"] = comfy.conds.CONDRegular(cross_attn)
        return out

    def memory_required(self, input_shape, cond_shapes={}):
        # One streamed layer. Peak is the fp32 residual plus the bf16 attention
        # buffer, not the 13 GiB of weights (those stay in RAM). 1080p x 10s
        # is ~514k tokens, about 13 GiB.
        if len(input_shape) >= 5:
            tokens = math.prod(input_shape[2:])
        else:
            tokens = max(1, math.prod(input_shape[1:]) // 48)
        return int(tokens * 4096 * 6 + 2**30)


class MAGI2RefinerConfig(comfy.supported_models_base.BASE):
    unet_config = {"image_model": REFINER_IMAGE_MODEL}
    unet_extra_config = {}
    sampling_settings = {"shift": 7.0, "multiplier": 1000}
    latent_format = comfy.latent_formats.Wan22
    supported_inference_dtypes = [torch.bfloat16]
    memory_usage_factor = 1.0
    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]

    def get_model(self, state_dict, prefix="", device=None):
        return MAGI2Refiner(self, device=device)

    def clip_target(self, state_dict={}):
        return None


class MAGI2PreviewConfig(comfy.supported_models_base.BASE):
    unet_config = {"image_model": IMAGE_MODEL}
    unet_extra_config = {}
    sampling_settings = {"shift": 7.0, "multiplier": 1000}
    latent_format = MAGI2Latent
    supported_inference_dtypes = [torch.bfloat16]
    memory_usage_factor = 1.0
    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]

    def get_model(self, state_dict, prefix="", device=None):
        return MAGI2Preview(self, device=device)

    def clip_target(self, state_dict={}):
        return None


# -----------------------------------------------------------------------------
# Registration
# -----------------------------------------------------------------------------


def _is_magi2(state_dict, key_prefix):
    return all(f"{key_prefix}{k}" in state_dict for k in SIGNATURE_KEYS)


def register():
    """Idempotent: safe if the pack is imported twice."""
    current = comfy.model_detection.detect_unet_config
    if not getattr(current, "_magi2_wrapped", False):

        def detect_unet_config(state_dict, key_prefix, *args, **kwargs):
            if _is_magi2(state_dict, key_prefix):
                if not any(k.endswith(LAYOUT_SUFFIX) for k in state_dict.keys()):
                    raise RuntimeError(
                        "This is a MAGI-2 preview checkpoint, but not in the layout the ComfyUI model "
                        "class loads. Convert the NVFP4 checkpoint with the fork's "
                        "scripts/convert_comfy_checkpoint.py and load the file it writes."
                    )
                return {"image_model": IMAGE_MODEL}
            if all(f"{key_prefix}{k}" in state_dict for k in REFINER_SIGNATURE_KEYS):
                return {"image_model": REFINER_IMAGE_MODEL}
            return current(state_dict, key_prefix, *args, **kwargs)

        detect_unet_config._magi2_wrapped = True
        comfy.model_detection.detect_unet_config = detect_unet_config
    loader = comfy.sd.load_diffusion_model_state_dict
    if not getattr(loader, "_magi2_wrapped", False):

        def load_diffusion_model_state_dict(sd, *args, **kwargs):
            magi = _is_magi2(sd, "") or all(k in sd for k in REFINER_SIGNATURE_KEYS)
            path = _take_ckpt()
            if magi:
                # ComfyUI's dynamic-VRAM patcher assumes other models give memory back
                # on demand; these cannot, so they use the classic load/unload path.
                if len(args) >= 3:
                    args = args[:2] + (True,) + args[3:]
                else:
                    kwargs["disable_dynamic"] = True
            patcher = loader(sd, *args, **kwargs)
            if magi and patcher is not None and isinstance(patcher.model, (MAGI2Preview, MAGI2Refiner)):
                patcher.__class__ = MAGI2ModelPatcher
                if path:
                    patcher._magi2_ckpt_path = path
                    patcher.model.diffusion_model._magi2_ckpt_path = path
                _track(patcher)
            return patcher

        load_diffusion_model_state_dict._magi2_wrapped = True
        comfy.sd.load_diffusion_model_state_dict = load_diffusion_model_state_dict
    torch_loader = comfy.utils.load_torch_file
    if not getattr(torch_loader, "_magi2_wrapped", False):

        def load_torch_file(ckpt, *args, **kwargs):
            # Remember the file. The state-dict loader runs after this returns and
            # reads the path so a later RAM unload can open the same checkpoint.
            _remember_ckpt(ckpt)
            return torch_loader(ckpt, *args, **kwargs)

        load_torch_file._magi2_wrapped = True
        comfy.utils.load_torch_file = load_torch_file
    for config in (MAGI2PreviewConfig, MAGI2RefinerConfig):
        if config not in comfy.supported_models.models:
            comfy.supported_models.models.append(config)
    try:
        from inference.utils.vram_budget import info_enabled
        show = info_enabled("runtime")
    except Exception:
        show = False
    if show:
        logging.info("[MAGI-2] registered model types '%s' and '%s' with ComfyUI", IMAGE_MODEL, REFINER_IMAGE_MODEL)
