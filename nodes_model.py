"""Nodes that go with the MAGI-2 ComfyUI model type (see magi2_comfy_model.py).

The denoiser is loaded by the stock Load Diffusion Model node and sampled by stock
nodes (SamplerCustomAdvanced, LTXVDualCFGGuider or CFGGuider). These nodes supply
what core has no equivalent for: the joint empty latent, text conditioning from
MAGI-2's own Qwen3.5 encoder, MAGI-2's sigma schedule and UniPC solver, and audio
decoding with MAGI-2's resampling step.
"""

import logging
import math
import os
import time

import numpy as np
import torch
from tqdm.auto import trange

import comfy.model_management
import comfy.nested_tensor
import comfy.samplers

from .file_lists import resolve_choice, safetensors_choices
from .fork_env import prepare_fork_import

CLIP_SECONDS = 10.0
VIDEO_FPS = 12.5  # the 540p stage; frames = (latent frames - 1) * 4 + 1
AUDIO_LATENT_FPS = 25.0
SHIFT = 7.0
SIGMA_MAX = float(np.float32(0.999))
# Video Helper Suite plays one preview image per latent frame. Wan22 is
# 24/4 = 6 fps, and that already matches the refiner (63 frames over ~10 s).
# The preview format is a different class, so VHS was using its fallback of
# 8 fps: 32 frames of a 10 s clip finished in 4 s. 3.2 fps is those 32 frames
# spread over the same 10 s. Pixel playback stays 12.5; this number is only
# the in-sampler animation.
PREVIEW_LATENT_FPS = 3.2


def register_preview_rate() -> None:
    """Tell Video Helper Suite how fast to play the preview model's latent frames.

    No-op until that pack is imported. The refiner's ``Wan22`` entry is left
    alone. Safe to call more than once.
    """
    try:
        from videohelpersuite import latent_preview as vhs
    except Exception:
        return
    table = getattr(vhs, "rates_table", None)
    if isinstance(table, dict):
        table["MAGI2Latent"] = PREVIEW_LATENT_FPS


def install_preview_rate_hook() -> None:
    """Register the rate now, and again on every queued prompt.

    Custom-node import order is not fixed, so Video Helper Suite may appear
    only after this pack. The prompt hook runs before the sampler builds its
    previewer. A cached sampler node would otherwise never call it again.
    """
    register_preview_rate()
    try:
        from server import PromptServer
    except Exception:
        return
    server = getattr(PromptServer, "instance", None)
    if server is None or getattr(server, "_magi2_preview_rate_hook", False):
        return
    if not hasattr(server, "add_on_prompt_handler"):
        return

    def _on_prompt(json_data):
        register_preview_rate()
        return json_data

    try:
        server.add_on_prompt_handler(_on_prompt)
        server._magi2_preview_rate_hook = True
    except Exception:
        return



class MagiModelNodeError(RuntimeError):
    pass


def _ckpt_dir(value, sub):
    """Where text_encoder/ and stable-audio-open-1.0/ live: the node's ckpt_root, else
    MAGI2_CKPT_ROOT, else <ComfyUI models>/magi2/ (no setup needed when they are put there)."""
    import folder_paths

    default = os.path.join(folder_paths.models_dir, "magi2")
    candidates = [(value or "").strip(), os.environ.get("MAGI2_CKPT_ROOT", ""), default]
    root = next((c for c in candidates if c and os.path.isdir(c)), "")
    if not root:
        raise MagiModelNodeError(
            f"cannot find the MAGI-2 {sub}/ directory: put text_encoder/ and stable-audio-open-1.0/ in {default}, "
            "or set the node's ckpt_root, or the MAGI2_CKPT_ROOT environment variable")
    path = root if os.path.basename(os.path.normpath(root)) == sub else os.path.join(root, sub)
    if not os.path.isdir(path):
        raise MagiModelNodeError(f"{root} has no {sub}/ directory")
    return os.path.realpath(path)


# -----------------------------------------------------------------------------
# Latent
# -----------------------------------------------------------------------------


class EmptyMAGI2Latent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"default": 896, "min": 256, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 512, "min": 256, "max": 4096, "step": 16}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 16}),
                "seconds": ("FLOAT", {"default": 10.0, "min": 1.0, "max": 10.0, "step": 0.5, "tooltip": "Clip length in seconds. The model was trained at 10. Shorter clips use the same weights; the latent (and the time) shrink with this value."}),
            }
        }

    RETURN_TYPES = ("LATENT", "FLOAT")
    RETURN_NAMES = ("latent", "fps")
    FUNCTION = "generate"
    CATEGORY = "MAGI-2/model"
    DESCRIPTION = "Joint video+audio latent. Duration is the seconds widget (10 is what MAGI-2 was trained on)."

    def generate(self, width, height, batch_size, seconds=10.0):
        seconds = max(1.0, min(10.0, float(seconds)))
        frames = int(round(seconds * VIDEO_FPS * 2))  # counted at 25 fps; 10 s -> 250
        video_frames = (frames - 1) // 8 + 1  # 10 s -> 32 latent frames -> 125 decoded frames
        audio_frames = max(1, int(round(seconds * AUDIO_LATENT_FPS)))
        device = comfy.model_management.intermediate_device()
        video = torch.zeros([batch_size, 48, video_frames, height // 16, width // 16], device=device)
        audio = torch.zeros([batch_size, 64, audio_frames], device=device)
        return ({"samples": comfy.nested_tensor.NestedTensor((video, audio))}, VIDEO_FPS)


class MAGI2RefinerLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT", {"tooltip": "The sampled 540p MAGI-2 latent (joint, or its video stream)"}),
                "width": ("INT", {"default": 1920, "min": 256, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 1088, "min": 256, "max": 4096, "step": 16}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "noise_level": ("INT", {"default": 220, "min": 0, "max": 999, "tooltip": "MAGI-2's refiner noise index (220 in the released configuration); 0 = no noise"}),
            }
        }

    RETURN_TYPES = ("LATENT", "FLOAT")
    RETURN_NAMES = ("latent", "fps")
    FUNCTION = "prepare"
    CATEGORY = "MAGI-2/model"
    DESCRIPTION = ("Start latent for the MAGI-2 refiner: the 540p video latent upscaled to the target size with "
                   "twice the frames, mixed with noise by MAGI-2's own rule. Sample it with the refiner model, "
                   "noise disabled. Feed the preview latent, not a VAE encode of the saved mp4: pixel frames are "
                   "counted again, and a 5s 25/30 fps file can land on the 10s token budget.")

    def prepare(self, samples, width, height, seed, noise_level):
        import comfy.latent_formats

        latent = samples["samples"]
        if getattr(latent, "is_nested", False):
            latent = latent.unbind()[0]
        if latent.ndim != 5 or latent.shape[1] != 48:
            raise MagiModelNodeError(f"expected a video latent [B, 48, T, H, W], got {tuple(latent.shape)}")
        wan = comfy.latent_formats.Wan22()
        video = wan.process_in(latent.float())  # the model's normalised space, where the pipeline does this
        video = torch.nn.functional.interpolate(
            video, size=(video.shape[2] * 2 - 1, height // 16, width // 16), mode="trilinear", align_corners=True
        )
        if noise_level != 0:
            prepare_fork_import()
            from inference.pipeline.inference_engine import ZeroSNRDDPMDiscretization

            sigma = ZeroSNRDDPMDiscretization()(1000, do_append_zero=False, flip=True)[noise_level].to(video)
            noise = torch.randn(video.shape, generator=torch.Generator(device="cpu").manual_seed(seed), dtype=torch.float32).to(video)
            video = video * sigma + noise * (1 - sigma**2) ** 0.5
        return ({"samples": wan.process_out(video)}, VIDEO_FPS * 2)


# Released pair 896×512 → 1920×1088: long side ×15/7, short side ×17/8.
# Each axis is its own family. ×15/7 needs a multiple of 112 (refiner = side*15/7
# = 240*n). ×17/8 needs a multiple of 128 (refiner = 272*m). 896 sits in both.
# When a side is in both, the longer side takes ×15/7 and the shorter ×17/8.
# A square uses one factor on both axes (×17/8 if it has both) so it stays square.
# Same factor on both axes is still a trained per-axis scale: that is how 3:2,
# 3:4, 1:1 and exact 21:9 stay on the lattice. Integer ×2 or ×3 is not.
# 720×1280 is not on this lattice. 816×1440 is the 9:16 step under 1080p.
_REFINER_PRESETS = {
    "9:16 720p (384×672 → 816×1440)": (384, 672, 816, 1440),
    "9:16 1080p (512×896 → 1088×1920)": (512, 896, 1088, 1920),
    "9:16 540p (256×448 → 544×960)": (256, 448, 544, 960),
    "16:9 720p (672×384 → 1440×816)": (672, 384, 1440, 816),
    "16:9 1080p (896×512 → 1920×1088)": (896, 512, 1920, 1088),
    "16:9 540p (448×256 → 960×544)": (448, 256, 960, 544),
    "3:2 540p (384×256 → 816×544)": (384, 256, 816, 544),
    "3:2 960p (672×448 → 1440×960)": (672, 448, 1440, 960),
    "3:2 1080p (768×512 → 1632×1088)": (768, 512, 1632, 1088),
    "3:4 720p (336×448 → 720×960)": (336, 448, 720, 960),
    "3:4 1080p (384×512 → 816×1088)": (384, 512, 816, 1088),
    "3:4 1440p (672×896 → 1440×1920)": (672, 896, 1440, 1920),
    "1:1 720 (336×336 → 720×720)": (336, 336, 720, 720),
    "1:1 816 (384×384 → 816×816)": (384, 384, 816, 816),
    "1:1 960 (448×448 → 960×960)": (448, 448, 960, 960),
    "1:1 1088 (512×512 → 1088×1088)": (512, 512, 1088, 1088),
    "21:9 720p (784×336 → 1680×720)": (784, 336, 1680, 720),
    "21:9 1080w (896×384 → 1920×816)": (896, 384, 1920, 816),
    "from width and height": None,
}


def _axis_scales(side: int):
    """Trained scales that land on an integer size for one side.

    ×15/7 if ``side`` is a multiple of 112, ×17/8 if it is a multiple of 128.
    """
    found = {}
    if side % 112 == 0:
        found["15/7"] = side * 15 // 7
    if side % 128 == 0:
        found["17/8"] = side * 17 // 8
    return found


def refiner_pair(width: int, height: int):
    """Preview pixels → refiner pixels on MAGI-2's per-axis scale, or an error.

    Each side is ×15/7 (multiple of 112) or ×17/8 (multiple of 128). If a side
    is in both families, the longer side takes ×15/7 and the shorter ×17/8
    (896×512 → 1920×1088). A square uses one shared factor, preferring ×17/8,
    so it stays square. Both axes may share the only factor they have.
    """
    width, height = int(width), int(height)
    if width < 16 or height < 16:
        raise MagiModelNodeError(f"preview size {width}×{height} is below 16")
    width_scales, height_scales = _axis_scales(width), _axis_scales(height)
    if not width_scales or not height_scales:
        raise MagiModelNodeError(
            f"{width}×{height} is not on MAGI-2's refiner scale, so the picture smears. "
            "Each side must be a multiple of 112 (×15/7) or 128 (×17/8). "
            "16:9: 448×256 → 960×544, 672×384 → 1440×816, 896×512 → 1920×1088. "
            "9:16 is those swapped. 720×1280 is not on the lattice."
        )

    def pick(scales, prefer):
        if prefer in scales:
            return scales[prefer]
        return next(iter(scales.values()))

    if width == height:
        # one factor on both axes; ×17/8 when the side is in both families
        refined = pick(width_scales, "17/8")
        return refined, refined
    long_is_width = width > height
    refined_w = pick(width_scales, "15/7" if long_is_width else "17/8")
    refined_h = pick(height_scales, "17/8" if long_is_width else "15/7")
    return refined_w, refined_h


# Steps that stay on that scale, and only those whose refiner is at most the
# 1080p pair 1088×1920 (100%). Larger steps are omitted from ND MAGI-2 Aspect Size.
# Landscape, then portrait, then square. The words in parentheses are only the
# aspect widget text; preview and refiner lines stay "16:9 | 672×384".
ASPECT_ORDER = (
    "16:9 (landscape)",
    "21:9 (landscape)",
    "3:2 (landscape)",
    "4:3 (landscape)",
    "9:16 (portrait)",
    "9:21 (portrait)",
    "2:3 (portrait)",
    "3:4 (portrait)",
    "1:1 (square)",
)

_ASPECT_PREVIEWS = {
    "16:9": ((224, 128), (448, 256), (672, 384), (896, 512)),
    "21:9": ((784, 336), (896, 384)),
    "3:2": ((336, 224), (384, 256), (672, 448), (768, 512)),
    "4:3": ((448, 336), (512, 384)),
    "9:16": ((128, 224), (256, 448), (384, 672), (512, 896)),
    "9:21": ((336, 784), (384, 896)),
    "2:3": ((224, 336), (256, 384), (448, 672), (512, 768)),
    "3:4": ((336, 448), (384, 512)),
    "1:1": ((224, 224), (256, 256), (336, 336), (384, 384), (448, 448), (512, 512), (560, 560), (640, 640)),
}

# What a fresh node selects. The middle of the ladder, not the 1080p step and
# not the tiny one. 21:9 defaults to the exact 7:3 step, not 896×384.
ASPECT_DEFAULT = {
    "9:16": (384, 672),
    "16:9": (672, 384),
    "3:2": (672, 448),
    "2:3": (448, 672),
    "3:4": (384, 512),
    "4:3": (512, 384),
    "1:1": (512, 512),
    "21:9": (784, 336),
    "9:21": (336, 784),
}


def aspect_key(label) -> str:
    """'16:9 (landscape)' or '16:9' → '16:9'. The orientation word is display only."""
    text = ("" if label is None else str(label)).strip()
    if " (" in text:
        text = text.split(" (", 1)[0].strip()
    return text


def format_size(width: int, height: int) -> str:
    return f"{int(width)}×{int(height)}"


def _strip_aspect_prefix(label):
    """'9:16 | 384×672' → ('9:16', '384×672'). A bare size has no prefix."""
    text = ("" if label is None else str(label)).strip()
    if " | " not in text:
        return None, text
    prefix, size = text.split(" | ", 1)
    return prefix.strip(), size.strip()


def parse_size(label: str):
    _, text = _strip_aspect_prefix(label)
    if text.count("×") != 1:
        raise MagiModelNodeError(f"not a frame size: {label!r}")
    width_text, height_text = text.split("×")
    if not width_text.isdigit() or not height_text.isdigit():
        raise MagiModelNodeError(f"not a frame size: {label!r}")
    return int(width_text), int(height_text)


def aspect_rows(aspect: str):
    """(preview_w, preview_h, refiner_w, refiner_h) for one aspect, small to large."""
    key = aspect_key(aspect)
    previews = _ASPECT_PREVIEWS.get(key)
    if previews is None:
        known = ", ".join(ASPECT_ORDER)
        raise MagiModelNodeError(f"unknown aspect {aspect!r}. Choose one of: {known}.")
    return [(w, h, *refiner_pair(w, h)) for (w, h) in previews]


def aspect_choice_labels(kind: str):
    """Preview and refiner lines. The aspect word stays the ratio, without landscape/portrait/square."""
    if kind not in ("preview", "refiner"):
        raise MagiModelNodeError(f"unknown size list {kind!r}")
    labels = []
    for aspect in ASPECT_ORDER:
        key = aspect_key(aspect)
        for width, height, refined_w, refined_h in aspect_rows(key):
            size = format_size(width, height) if kind == "preview" else format_size(refined_w, refined_h)
            labels.append(f"{key} | {size}")
    return labels


def resolve_aspect_size(aspect, preview=None, refiner=None):
    """One trained step. Preview and refiner must be the same row, not two different ones."""
    if isinstance(aspect, dict):
        preview = aspect.get("preview", preview)
        refiner = aspect.get("refiner", refiner)
        aspect = aspect.get("aspect")
    aspect = aspect_key(aspect)
    prefix_p, preview = _strip_aspect_prefix(preview)
    prefix_r, refiner = _strip_aspect_prefix(refiner)
    prefix_p = aspect_key(prefix_p) if prefix_p else prefix_p
    prefix_r = aspect_key(prefix_r) if prefix_r else prefix_r
    if prefix_p and prefix_p != aspect:
        raise MagiModelNodeError(
            f"preview '{prefix_p} | {preview}' does not match aspect {aspect}. "
            "Pick a preview line for that aspect."
        )
    if prefix_r and prefix_r != aspect:
        raise MagiModelNodeError(
            f"refiner '{prefix_r} | {refiner}' does not match aspect {aspect}. "
            "Pick a refiner line for that aspect."
        )
    rows = aspect_rows(aspect)
    by_preview = {format_size(w, h): (w, h, rw, rh) for (w, h, rw, rh) in rows}
    by_refiner = {format_size(rw, rh): (w, h, rw, rh) for (w, h, rw, rh) in rows}
    if preview not in by_preview:
        raise MagiModelNodeError(
            f"{preview} is not a {aspect} preview size. Choices: {', '.join(by_preview)}."
        )
    pair = by_preview[preview]
    expected = format_size(pair[2], pair[3])
    if refiner not in by_refiner or refiner != expected:
        owner = by_refiner.get(refiner)
        owner_text = ""
        if owner is not None:
            owner_text = f" {refiner} belongs with preview {format_size(owner[0], owner[1])}."
        raise MagiModelNodeError(
            f"{preview} refines to {expected}, not {refiner}.{owner_text} "
            "The two lists are the same steps; pick the matching line in each."
        )
    return pair


class MAGI2RefinerSize:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": (list(_REFINER_PRESETS), {
                    "tooltip": "720×1280 is not a trained scale. Each side is ×15/7 (multiple of 112) "
                               "or ×17/8 (multiple of 128): the same rule as 512×896 → 1088×1920. "
                               "from width and height applies it, including squares and 3:2 / 21:9.",
                }),
                "width": ("INT", {"default": 384, "min": 16, "max": 4096, "step": 16, "tooltip": "Preview width. Used only by 'from width and height'."}),
                "height": ("INT", {"default": 672, "min": 16, "max": 4096, "step": 16, "tooltip": "Preview height. Used only by 'from width and height'."}),
            }
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT")
    RETURN_NAMES = ("preview_width", "preview_height", "refiner_width", "refiner_height")
    FUNCTION = "size"
    CATEGORY = "MAGI-2/model"
    DESCRIPTION = ("Preview and refiner frame sizes on MAGI-2's trained per-axis scale "
                   "(×15/7 or ×17/8). Wire preview_width/height into the empty latent and the text encoder, "
                   "refiner_width/height into ND MAGI-2 Refiner Latent. Do not multiply by 2 or 3.")

    def size(self, preset, width, height):
        pair = _REFINER_PRESETS[preset]
        if pair is None:
            rw, rh = refiner_pair(width, height)
            return (int(width), int(height), rw, rh)
        return pair


class MAGI2AspectSize:
    """Aspect, then a preview size and the matching refiner size.

    Registered as a normal node. ComfyUI never calls comfy_entrypoint when
    NODE_CLASS_MAPPINGS is present, so a V3-only node does not show up in search.
    The UI script hides lines for the other aspects. Each value stays prefixed
    (`9:16 | 384×672`) so it is still in the list the backend validates.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "aspect": (list(ASPECT_ORDER), {
                    "default": "9:16 (portrait)",
                    "tooltip": "Aspect ratio. Landscape first, then portrait, then square. "
                               "The two lists below keep only this ratio's steps, up to 1088×1920.",
                }),
                "preview": (aspect_choice_labels("preview"), {
                    "default": "9:16 | 384×672",
                    "tooltip": "Preview size for the aspect above. Wire preview_width/height to the empty latent and the text encoder.",
                }),
                "refiner": (aspect_choice_labels("refiner"), {
                    "default": "9:16 | 816×1440",
                    "tooltip": "Same step as the preview, not a different line. 9:16 | 384×672 goes with 9:16 | 816×1440. "
                               "Wire refiner_width/height to ND MAGI-2 Refiner Latent.",
                }),
            }
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT")
    RETURN_NAMES = ("preview_width", "preview_height", "refiner_width", "refiner_height")
    FUNCTION = "size"
    CATEGORY = "MAGI-2/model"
    DESCRIPTION = ("Preview and refiner sizes for one aspect. Pick the aspect, then the same step in both lists. "
                   "Four ints, wired the same way as ND MAGI-2 Refiner Size. Do not multiply by 2 or 3.")

    def size(self, aspect, preview, refiner):
        width, height, refined_w, refined_h = resolve_aspect_size(aspect, preview, refiner)
        return (int(width), int(height), int(refined_w), int(refined_h))


# -----------------------------------------------------------------------------
# Text conditioning (MAGI-2's own encoder wrapper; runs on the CPU like the pipeline)
# -----------------------------------------------------------------------------

_TEXT_ENCODER = {"path": None, "encoder": None}


def release_text_encoder(only_gpu=False):
    """Drop the text encoder. ``only_gpu``: only when it sits on the GPU (called before the
    denoiser loads, which needs the card to itself)."""
    if _TEXT_ENCODER["encoder"] is None or (only_gpu and _TEXT_ENCODER.get("device") == "cpu"):
        return
    on_gpu = _TEXT_ENCODER.get("device") != "cpu"
    _TEXT_ENCODER["encoder"] = None
    _TEXT_ENCODER["path"] = None
    _TEXT_ENCODER["device"] = None
    if on_gpu:
        import gc

        gc.collect()
        comfy.model_management.soft_empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logging.info("[MAGI-2] text encoder released from the GPU")


def _text_encoder_choices():
    files = safetensors_choices("text_encoders", "clip")
    preferred = "qwen3.5-27b-magi2_preview-nvfp4.safetensors"
    files.sort(key=lambda name: (preferred not in name, name))
    return files or ["(put the merged NVFP4 safetensors in models/text_encoders or models/clip)"]


def _audio_choices():
    files = safetensors_choices("vae")
    files.sort(key=lambda name: ("model.safetensors" not in name and "stable" not in name.lower(), name))
    return files or ["(put stable-audio-open-1.0 model.safetensors in models/vae)"]


def _resolve_nvfp4_file(value):
    """A full path, or a file name listed in models/text_encoders."""
    import folder_paths

    value = (value or "").strip().strip('"')
    if not value:
        return ""
    if os.path.isdir(value):
        return os.path.realpath(value)
    if os.path.isfile(value):
        return os.path.realpath(value)
    listed = folder_paths.get_full_path("text_encoders", value)
    if listed and os.path.isfile(listed):
        return os.path.realpath(listed)
    raise MagiModelNodeError(
        f"NVFP4 text encoder not found: {value}. Put the merged safetensors in models/text_encoders/ "
        "or paste its full path. The merger also writes a sibling folder with tokenizer.json and config.json.")


def _text_encoder(path, device="cpu"):
    """``device`` is for the bf16 folder: "cpu" keeps it in RAM, "gpu" swaps it onto the card.

    An NVFP4 file always keeps packed weights in RAM and unpacks one matrix on the GPU
    (Ada has no FP4 cores, and ~20 GB does not fit in 16 GB). The dropdown is ignored then.
    """
    prepare_fork_import()
    from .nvfp4_qwen import is_nvfp4_source, load_nvfp4_text_encoder

    nvfp4 = is_nvfp4_source(path)
    if not nvfp4:
        raise MagiModelNodeError(
            f"{path} is not a MAGI-2 Qwen3.5 NVFP4 encoder. "
            "Pick the safetensors written by tools/merge_qwen_nvfp4_gui.py "
            "(qwen3.5-27b-magi2_preview-nvfp4.safetensors). The tokenizer is bundled in the node.")
    if nvfp4:
        want = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        want = "cpu" if device == "cpu" else str(comfy.model_management.get_torch_device())
    cached = _TEXT_ENCODER["encoder"] is not None and _TEXT_ENCODER["path"] == path and _TEXT_ENCODER.get("device") == want
    if not cached:
        release_text_encoder()
        if want != "cpu":
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        t0 = time.time()
        if nvfp4:
            # skip_layer=2: hidden_states[-3], what MAGI-2 was trained on.
            _TEXT_ENCODER["encoder"] = load_nvfp4_text_encoder(path, skip_layer=2)
        else:
            from inference.model.qwen35 import Qwen35TextEncoder

            _TEXT_ENCODER["encoder"] = Qwen35TextEncoder(model_path=path, device=want, precision=torch.bfloat16, skip_layer=2)
        _TEXT_ENCODER["path"] = path
        _TEXT_ENCODER["device"] = want
        try:
            from inference.utils.vram_budget import info_enabled
            show = info_enabled("text")
        except Exception:
            show = False
        if show:
            logging.info("[MAGI-2] text encoder loaded from %s in %.1f s (%s)", path, time.time() - t0, "nvfp4" if nvfp4 else want)
    return _TEXT_ENCODER["encoder"]


class MAGI2TextEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": "", "tooltip": "Plain text or MAGI-2's structured-caption JSON"}),
                "kind": (["prompt", "default negative prompt"], {"tooltip": "'default negative prompt' ignores the text and encodes MAGI-2's built-in negative prompt"}),
                "text_encoder": (_text_encoder_choices(), {"tooltip": "Any safetensors in models/text_encoders or models/clip. Only the merged Qwen3.5 NVFP4 file works (qwen3.5-27b-magi2_preview-nvfp4.safetensors). Tokenizer and config are inside the node; no sidecar folder."}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Image-to-video: the image the clip starts from. Needs vae."}),
                "vae": ("VAE", {"tooltip": "The Wan2.2 VAE, to encode the image"}),
                "width": ("INT", {"default": 896, "min": 256, "max": 4096, "step": 16, "tooltip": "Clip size, used to scale the image"}),
                "height": ("INT", {"default": 512, "min": 256, "max": 4096, "step": 16}),
                "text_encoder_device": (["cpu", "gpu (low RAM)"], {"default": "cpu", "tooltip": "bf16 folder only. cpu: the 52 GB encoder stays in RAM. gpu (low RAM): it runs on the GPU and is freed before the MAGI-2 model loads. An NVFP4 file ignores this: packed weights stay in RAM and one matrix is unpacked on the GPU."}),
                "verbose": ("BOOLEAN", {"default": False, "tooltip": "Print when the text encoder loads or unloads. Off by default."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "MAGI-2/model"

    @staticmethod
    def _image_latent(image, vae, width, height):
        """MAGI-2's image preparation: long edge scaled to the clip's long edge, sides
        floored to a multiple of 32, then the VAE latent in the model's normalised space."""
        import comfy.latent_formats
        from PIL import Image

        from inference.pipeline.inference_engine import resizepad

        pixels = image[0, ..., :3].detach().clamp(0, 1).mul(255).round().to(device="cpu", dtype=torch.uint8).numpy()
        pil = Image.fromarray(pixels, mode="RGB")
        long_edge = max(height, width)
        if pil.width > pil.height:
            target_w, target_h = long_edge, int(pil.height * long_edge / pil.width)
        else:
            target_h, target_w = long_edge, int(pil.width * long_edge / pil.height)
        pil = resizepad(pil, target_h, target_w)
        target_w, target_h = target_w - target_w % 32, target_h - target_h % 32
        pil = pil.resize((target_w, target_h), resample=Image.LANCZOS)
        frame = torch.from_numpy(np.array(pil).astype(np.float32) / 255.0).unsqueeze(0)  # [1, H, W, 3]
        raw = vae.encode(frame).float()  # [1, 48, 1, h, w], raw VAE space
        feat = comfy.latent_formats.Wan22().process_in(raw).cpu()
        feat_len = torch.tensor([[[feat.shape[3], feat.shape[4]]]], dtype=torch.long)
        return feat.unsqueeze(1), feat_len  # [1, 1, 48, 1, h, w]

    def encode(self, text, kind, text_encoder, image=None, vae=None, width=896, height=512, text_encoder_device="cpu", verbose=False):
        prepare_fork_import()
        from inference.utils.vram_budget import set_verbose

        set_verbose("text", verbose)
        try:
            path = resolve_choice(text_encoder, "text_encoders", "clip")
        except FileNotFoundError as exc:
            raise MagiModelNodeError(str(exc)) from exc
        encoder = _text_encoder(path, "cpu" if text_encoder_device == "cpu" else "gpu")
        if kind == "default negative prompt":
            from inference.pipeline.inference_engine import NEGATIVE_PROMPT

            return ([[encoder.encode(NEGATIVE_PROMPT).float().cpu(), {}]],)
        if not text.strip():
            raise MagiModelNodeError("text is empty")
        if image is None:
            return ([[encoder.encode(text).float().cpu(), {}]],)
        if vae is None:
            raise MagiModelNodeError("image-to-video needs the Wan2.2 VAE connected to 'vae'")
        from inference.pipeline.inference_engine import Magi2InferenceEngine

        # The prompt must mention the image; its embedding over that mention labels the image tokens.
        text = Magi2InferenceEngine._ensure_figure_tokens(text, [1])
        embedding = encoder.encode(text)
        special = encoder.get_special_token(text, ["<Figure 1>"], embedding)  # [1, 5120]
        feat, feat_len = self._image_latent(image, vae, width, height)
        ref = {"feat": feat, "feat_len": feat_len, "special": special.float().cpu().unsqueeze(0)}
        return ([[embedding.float().cpu(), {"magi2_ref_image": ref}]],)


class MAGI2UnloadTextEncoder:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "optional": {
            "after": ("*", {}),
            "verbose": ("BOOLEAN", {"default": False, "tooltip": "Print when the text encoder leaves the GPU. Off by default."}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    RETURN_TYPES = ()
    FUNCTION = "unload"
    CATEGORY = "MAGI-2/model"
    OUTPUT_NODE = True
    DESCRIPTION = "Frees the 52 GB text encoder (from host RAM, or from the GPU)."

    def unload(self, after=None, verbose=False):
        prepare_fork_import()
        from inference.utils.vram_budget import set_verbose

        set_verbose("text", verbose)
        release_text_encoder()
        return ()


# -----------------------------------------------------------------------------
# Sigmas and sampler: MAGI-2's own schedule and UniPC solver
# -----------------------------------------------------------------------------


def magi2_sigmas(steps, shift):
    """FlowUniPCMultistepScheduler.set_timesteps: linspace(sigma_max, 0, steps + 1)[:-1],
    shifted, then a final zero. sigma_max is the scheduler's own float32 0.999."""
    sigmas = np.linspace(SIGMA_MAX, 0.0, steps + 1)[:-1]
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    return torch.from_numpy(np.concatenate([sigmas, [0.0]]).astype(np.float32))


class MAGI2Sigmas:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "steps": ("INT", {"default": 100, "min": 1, "max": 1000, "tooltip": "100 is the schedule MAGI-2 was sampled with. Fewer steps is faster and softer; 20–30 is a reasonable speed test."}),
                "shift": ("FLOAT", {"default": SHIFT, "min": 0.1, "max": 100.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "get_sigmas"
    CATEGORY = "MAGI-2/model"

    def get_sigmas(self, steps, shift):
        return (magi2_sigmas(steps, shift),)


@torch.no_grad()
def sample_magi2_unipc(model, x, sigmas, extra_args=None, callback=None, disable=None):
    """MAGI-2's FlowUniPC multistep solver (the fork's scheduler class), fed the
    velocity recovered from ComfyUI's denoised prediction."""
    prepare_fork_import()
    from inference.pipeline.sampler import FlowUniPCMultistepScheduler

    extra_args = {} if extra_args is None else extra_args
    if float(sigmas[-1]) != 0.0:
        raise MagiModelNodeError("the MAGI-2 UniPC sampler needs a sigma schedule that ends at 0")
    scheduler = FlowUniPCMultistepScheduler()
    # shift=1.0: the sigmas passed in are final, do not shift them again.
    scheduler.set_timesteps(sigmas=sigmas[:-1].detach().cpu().double().numpy(), device=x.device, shift=1.0)
    s_in = x.new_ones([x.shape[0]])
    total = len(sigmas) - 1
    for i in trange(total, disable=disable):
        sigma = sigmas[i]
        if isinstance(extra_args, dict):
            options = extra_args.get("model_options")
            if isinstance(options, dict):
                # Fraction of this run, so the step-cache window is not stuck to 100 steps.
                transformer = options.setdefault("transformer_options", {})
                transformer["magi2_step_index"] = i
                transformer["magi2_step_total"] = total
        denoised = model(x, sigma * s_in, **extra_args)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": denoised})
        velocity = (x - denoised) / sigma
        x = scheduler.step(velocity, scheduler.timesteps[i], x, return_dict=False)[0]
    return x


class MAGI2SamplerUniPC:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get_sampler"
    CATEGORY = "MAGI-2/model"

    def get_sampler(self):
        register_preview_rate()
        return (comfy.samplers.KSAMPLER(sample_magi2_unipc),)


# -----------------------------------------------------------------------------
# Guider: separate video and audio guidance, with MAGI-2's optional CFG rescale
# -----------------------------------------------------------------------------


class Guider_MAGI2(comfy.samplers.CFGGuider):
    """Video and audio guidance scales as in MAGI-2's sampler, plus its ``cfg_rescale``:
    the guided prediction of each stream is scaled so its standard deviation moves
    towards that of the conditional prediction (0 = off, 1 = fully matched)."""

    def set_scales(self, video_cfg, audio_cfg, cfg_rescale):
        self.video_cfg, self.audio_cfg, self.cfg_rescale = video_cfg, audio_cfg, cfg_rescale
        self.cfg = max(video_cfg, audio_cfg)

    def sample(self, noise, latent_image, *args, **kwargs):
        self._shapes = None
        if getattr(latent_image, "is_nested", False):
            self._shapes = [tuple(p.shape) for p in latent_image.unbind()]
        return super().sample(noise, latent_image, *args, **kwargs)

    @staticmethod
    def _rescale(cond, guided, dims, amount):
        cond_std = cond.float().std(dim=dims, keepdim=True, unbiased=False)
        guided_std = guided.float().std(dim=dims, keepdim=True, unbiased=False).clamp_min(1e-6)
        return guided * (amount * (cond_std / guided_std) + (1 - amount)).to(guided.dtype)

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        shapes = getattr(self, "_shapes", None)
        video_cfg, audio_cfg, amount = self.video_cfg, self.audio_cfg, self.cfg_rescale
        # ComfyUI skips the negative forward only when cfg is 1 and this flag is off.
        # Both scales must be 1: a single scale of 1 with the other not-1 still needs
        # the unconditional prediction (video_cfg 0.5, audio_cfg 1 would otherwise
        # look like cfg=1 and drop the negative).
        skip_negative = math.isclose(float(video_cfg), 1.0) and math.isclose(float(audio_cfg), 1.0)
        if skip_negative and getattr(self, "_magi2_verbose", False) and not getattr(self, "_logged_cfg1", False):
            self._logged_cfg1 = True
            logging.info("[MAGI-2] video_cfg=audio_cfg=1, the negative prompt is not run")

        def guide(args):
            # cond / uncond are x - prediction (sigma * velocity): the same linear
            # combination and the same std ratios as in velocity space.
            cond, uncond = args["cond"], args["uncond"]
            if shapes is None or len(shapes) < 2:  # single stream (e.g. the refiner)
                out = uncond + (cond - uncond) * video_cfg
                if amount > 0 and out.ndim >= 4:
                    out = self._rescale(cond, out, tuple(range(2, out.ndim)), amount)
                return out
            batch = cond.shape[0]
            v = math.prod(shapes[0][1:])
            out = uncond + (cond - uncond) * video_cfg
            out[..., v:] = uncond[..., v:] + (cond[..., v:] - uncond[..., v:]) * audio_cfg
            if amount > 0:
                vshape, ashape = (batch,) + shapes[0][1:], (batch,) + shapes[1][1:]
                video = self._rescale(cond[..., :v].reshape(vshape), out[..., :v].reshape(vshape), (2, 3, 4), amount)
                # audio is [B, 64, L] here; MAGI-2 takes the std over time per channel
                audio = self._rescale(cond[..., v:].reshape(ashape), out[..., v:].reshape(ashape), (2,), amount)
                out = torch.cat([video.reshape(batch, 1, -1), audio.reshape(batch, 1, -1)], dim=-1)
            return out

        model_options = {**model_options, "sampler_cfg_function": guide, "disable_cfg1_optimization": not skip_negative}
        return super().predict_noise(x, timestep, model_options, seed)


class MAGI2Guider:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "video_cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "MAGI-2 default is 5. Set this AND audio_cfg to 1 to skip the negative pass entirely."}),
                "audio_cfg": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "MAGI-2 default is 7. Both scales must be 1 for the negative prompt to be skipped."}),
                "cfg_rescale": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "0 = off (MAGI-2's default)"}),
                "verbose": ("BOOLEAN", {"default": False, "tooltip": "Print when both CFG scales are 1 and the negative pass is skipped. Off by default."}),
            }
        }

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "MAGI-2/model"

    def get_guider(self, model, positive, negative, video_cfg, audio_cfg, cfg_rescale, verbose=False):
        register_preview_rate()
        # Image-to-video: MAGI-2 shows the image to the unconditional branch too, so
        # guidance steers the text alone.
        ref = next((c[1]["magi2_ref_image"] for c in positive if "magi2_ref_image" in c[1]), None)
        if ref is not None:
            negative = [[c[0], {**c[1], "magi2_ref_image": c[1].get("magi2_ref_image", ref)}] for c in negative]
        guider = Guider_MAGI2(model)
        guider.set_conds(positive, negative)
        guider.set_scales(video_cfg, audio_cfg, cfg_rescale)
        guider._magi2_verbose = bool(verbose)
        return (guider,)


# -----------------------------------------------------------------------------
# Audio decode: Stable Audio Open VAE + MAGI-2's 441/512 resample
# -----------------------------------------------------------------------------

_AUDIO_VAE = {"path": None, "vae": None}


class MAGI2AudioDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT", {"tooltip": "The joint MAGI-2 latent (or its audio stream)"}),
                "audio_vae": (_audio_choices(), {"tooltip": "Any safetensors in models/vae. Only stable-audio-open-1.0's model.safetensors works, whatever you rename it to. The config is built in."}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "decode"
    CATEGORY = "MAGI-2/model"

    def decode(self, samples, audio_vae):
        latent = samples["samples"]
        if getattr(latent, "is_nested", False):
            latent = latent.unbind()[-1]
        if latent.ndim != 3 or latent.shape[1] != 64:
            raise MagiModelNodeError(f"expected an audio latent [B, 64, L], got {tuple(latent.shape)}")
        try:
            path = resolve_choice(audio_vae, "vae")
        except FileNotFoundError as exc:
            raise MagiModelNodeError(str(exc)) from exc
        prepare_fork_import()
        from inference.pipeline.audio_decoder import SAAudioFeatureExtractor, resample_audio_sinc

        if _AUDIO_VAE["vae"] is None or _AUDIO_VAE["path"] != path:
            _AUDIO_VAE["vae"] = SAAudioFeatureExtractor(path)
            _AUDIO_VAE["path"] = path
        vae = _AUDIO_VAE["vae"]
        waves = []
        for i in range(latent.shape[0]):
            # Same steps as the pipeline's decode_audio: decode, then stretch by 441/512.
            waveform = vae.decode(latent[i : i + 1].to(device=vae.device, dtype=torch.float32))
            audio = waveform.squeeze(0).T.float().cpu().numpy()  # (samples, channels)
            audio = resample_audio_sinc(audio, 441 / 512)
            waves.append(torch.from_numpy(np.ascontiguousarray(audio.T.astype(np.float32))))
        return ({"waveform": torch.stack(waves, dim=0), "sample_rate": int(vae.sample_rate)},)


class MAGI2VRAM:
    """The streamer does not reserve 16 GB. This picks how big a chunk it may use."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "budget": ([
                    "auto",
                    "8 GB",
                    "12 GB",
                    "16 GB",
                    "24 GB",
                    "32 GB",
                    "48 GB",
                ], {"default": "auto", "tooltip": "auto reads the card. 8/12 GB chunk harder so a short clip can fit. 24 GB and up dequant a whole layer at once and keep fused attention for longer clips. The 67 GB weights still stream one layer at a time on every card under 80 GB."}),
                "verbose": ("BOOLEAN", {"default": False, "tooltip": "Print the VRAM profile, attention backend and MoE tile. Off by default, so the console stays on the step progress bar."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "MAGI-2/model"
    DESCRIPTION = "Match MAGI-2's chunk sizes to the card. auto is the card size. Put it after the loader, before the guider. It does not load the whole model onto a 24 or 32 GB card: the weights are about 67 GB."

    def patch(self, model, budget, verbose=False):
        prepare_fork_import()
        from inference.utils.vram_budget import set_budget, set_verbose

        set_verbose("runtime", verbose)
        set_budget(budget)
        patched = model.clone()
        options = patched.model_options.setdefault("transformer_options", {})
        options["magi2_vram"] = budget
        options["magi2_verbose"] = bool(verbose)
        return (patched,)


class MAGI2StepCache:
    """Skip MAGI-2 steps whose latent barely moved. EasyCache never sees this model:
    the joint latent and the size of a MAGI step keep its threshold from firing,
    so every step still streams all 40 layers."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "reuse_threshold": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 3.0, "step": 0.05, "tooltip": "0 = off. Higher skips more steps and is softer. 0.4 is a middle setting; try 0.8 if a step is still too slow."}),
                "start_percent": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Fraction of THIS run's steps. 0.15 on 50 steps starts skipping around step 8. Not tied to 100, and not a fraction of the noise level."}),
                "end_percent": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Fraction of THIS run's steps. 0.95 on 50 steps stops skipping around step 47."}),
                "verbose": ("BOOLEAN", {"default": False, "tooltip": "Write one console line per step: skipped or full, and why. Off by default."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "MAGI-2/model"
    DESCRIPTION = "Reuse a previous MAGI-2 step when the latent has barely changed. A skipped step does not load any layer. Put it after the loader, before the guider."

    def patch(self, model, reuse_threshold, start_percent, end_percent, verbose):
        if verbose:
            logging.info(
                "[MAGI-2] step cache patched: threshold %s, window %s–%s of this run's steps",
                reuse_threshold, start_percent, end_percent,
            )
        patched = model.clone()
        options = patched.model_options.setdefault("transformer_options", {})
        options["magi2_step_cache"] = {
            "threshold": float(reuse_threshold),
            "start": float(start_percent),
            "end": float(end_percent),
            "verbose": bool(verbose),
        }
        return (patched,)


class AnyType(str):
    """ComfyUI matches socket types with ``!=``. This equals every type."""

    def __ne__(self, other):
        return False


any_type = AnyType("*")


class MAGI2UnloadModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "anything": (any_type, {"tooltip": "Returned unchanged. Put this node after the refiner sampler (and after the preview one, if you want that model gone first)."}),
                "free_ram": ("BOOLEAN", {"default": False, "tooltip": "Also close the preview checkpoint map (about 67 GB). The refiner map (about 13 GB) is always closed, and any weights still on the GPU, including Windows shared GPU memory, are dropped. The next run of a released model reads its file again."}),
                "verbose": ("BOOLEAN", {"default": False, "tooltip": "Print what was freed. Off by default."}),
            }
        }

    RETURN_TYPES = (any_type,)
    RETURN_NAMES = ("anything",)
    FUNCTION = "unload"
    CATEGORY = "MAGI-2/model"
    DESCRIPTION = ("Passes its input through untouched. Unloads the MAGI-2 refiner from VRAM, "
                   "shared GPU memory and RAM. With free_ram, also unmaps the preview weights.")

    def unload(self, anything, free_ram, verbose):
        from .magi2_comfy_model import unload_magi_memory

        unload_magi_memory(free_ram=bool(free_ram), verbose=bool(verbose))
        return (anything,)


NODE_CLASS_MAPPINGS = {
    "EmptyMAGI2Latent": EmptyMAGI2Latent,
    "MAGI2RefinerLatent": MAGI2RefinerLatent,
    "MAGI2RefinerSize": MAGI2RefinerSize,
    "MAGI2AspectSize": MAGI2AspectSize,
    "MAGI2TextEncode": MAGI2TextEncode,
    "MAGI2UnloadTextEncoder": MAGI2UnloadTextEncoder,
    "MAGI2Guider": MAGI2Guider,
    "MAGI2Sigmas": MAGI2Sigmas,
    "MAGI2SamplerUniPC": MAGI2SamplerUniPC,
    "MAGI2AudioDecode": MAGI2AudioDecode,
    "MAGI2StepCache": MAGI2StepCache,
    "MAGI2VRAM": MAGI2VRAM,
    "MAGI2UnloadModel": MAGI2UnloadModel,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "EmptyMAGI2Latent": "ND Empty MAGI-2 Latent (seconds)",
    "MAGI2RefinerLatent": "ND MAGI-2 Refiner Latent",
    "MAGI2RefinerSize": "ND MAGI-2 Refiner Size",
    "MAGI2AspectSize": "ND MAGI-2 Aspect Size",
    "MAGI2TextEncode": "ND MAGI-2 Text Encode",
    "MAGI2UnloadTextEncoder": "ND MAGI-2 Unload Text Encoder",
    "MAGI2Guider": "ND MAGI-2 Guider (video/audio CFG, rescale)",
    "MAGI2Sigmas": "ND MAGI-2 Sigmas",
    "MAGI2SamplerUniPC": "ND MAGI-2 Sampler (UniPC)",
    "MAGI2AudioDecode": "ND MAGI-2 Audio Decode",
    "MAGI2StepCache": "ND MAGI-2 Step Cache",
    "MAGI2VRAM": "ND MAGI-2 VRAM",
    "MAGI2UnloadModel": "ND MAGI-2 Unload Model",
}
