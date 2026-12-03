"""Qwen3.5-27B NVFP4 text encoder for MAGI-2.

The checkpoint is a ModelOpt NVFP4 export (``berkerdooo/Qwen3.5-27B-NVFP4`` or the
single file produced by ``tools/merge_qwen_nvfp4_gui.py``). MAGI-2 does not want
logits. It wants the text tower's hidden state ``hidden_states[-3]`` (``skip_layer=2``),
the same tensor the bf16 encoder returns.

Ada (RTX 40, including the 4070 Ti SUPER) has no FP4 tensor cores, and the packed
file is ~20 GB, so it does not fit in 16 GB either. Packed weights stay in host
RAM. Each Linear copies one matrix to the GPU, unpacks it to bf16 and frees it.
``weight_scale_2`` is ModelOpt's decode multiplier (``e2m1 * e4m3 * scale_2``).
The static ``input_scale`` (W4A4 activations) is not applied: that GEMM needs
Blackwell. Vision, ``lm_head`` and MTP are never loaded.
"""

from __future__ import annotations

import json
import logging
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)

_PREFIX = "model.language_model."
_E2M1 = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def is_nvfp4_source(path: str) -> bool:
    """True for a merged NVFP4 safetensors file or a ModelOpt HF folder."""
    if not path or not os.path.exists(path):
        return False
    if os.path.isfile(path):
        if not path.endswith(".safetensors"):
            return False
        header, _start = _read_header(path)
        meta = header.get("__metadata__", {}) or {}
        if str(meta.get("quant_algo", "")).upper() == "NVFP4":
            return True
        return any(key.endswith("weight_scale_2") for key in header if key != "__metadata__")
    quant = os.path.join(path, "hf_quant_config.json")
    if os.path.isfile(quant):
        try:
            algo = json.load(open(quant, encoding="utf-8")).get("quantization", {}).get("quant_algo", "")
            if str(algo).upper() == "NVFP4":
                return True
        except (OSError, json.JSONDecodeError):
            pass
    config = os.path.join(path, "config.json")
    if os.path.isfile(config):
        try:
            algo = json.load(open(config, encoding="utf-8")).get("quantization_config", {}).get("quant_algo", "")
            return str(algo).upper() == "NVFP4"
        except (OSError, json.JSONDecodeError):
            return False
    return False


def bundled_tokenizer_dir() -> str:
    """Tokenizer and config shipped with this node. Same files as the NVFP4 repo, Apache-2.0."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "qwen35")


def _has_tokenizer(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "tokenizer.json")) and os.path.isfile(os.path.join(path, "config.json"))


def tokenizer_dir_for(weights: str) -> str:
    """Sidecar folder if the user still has one, otherwise the tokenizer bundled in the node."""
    if os.path.isdir(weights):
        if _has_tokenizer(weights) or os.path.isfile(os.path.join(weights, "tokenizer.json")):
            return weights
        bundled = bundled_tokenizer_dir()
        if _has_tokenizer(bundled):
            return bundled
        raise FileNotFoundError(f"{weights} has no tokenizer.json")
    stem, _ext = os.path.splitext(weights)
    stem_name = os.path.basename(stem)
    parent = os.path.dirname(os.path.abspath(weights))
    candidates = [stem, parent]
    try:
        import folder_paths

        for kind in ("text_encoders", "clip"):
            entry = folder_paths.folder_names_and_paths.get(kind)
            if not entry:
                continue
            for root in entry[0]:
                candidates.append(os.path.join(root, stem_name))
    except Exception:
        pass
    seen = set()
    for candidate in candidates:
        candidate = os.path.abspath(candidate)
        if candidate in seen:
            continue
        seen.add(candidate)
        if _has_tokenizer(candidate):
            return candidate
    bundled = bundled_tokenizer_dir()
    if _has_tokenizer(bundled):
        return bundled
    raise FileNotFoundError(
        f"no tokenizer for {weights}, and the bundled copy is missing from the node (assets/qwen35).")


class _ShardStore:
    """Random access to one safetensors file or a ModelOpt shard directory. Headers only until a tensor is asked for."""

    def __init__(self, path: str):
        self.path = path
        self._files = {}
        self._headers = {}
        self._data_start = {}
        if os.path.isdir(path):
            index_path = os.path.join(path, "model.safetensors.index.json")
            if not os.path.isfile(index_path):
                raise FileNotFoundError(f"{path} has no model.safetensors.index.json")
            self._map = json.load(open(index_path, encoding="utf-8"))["weight_map"]
            self._root = path
        else:
            self._map = None
            self._root = None
            self._file = path

    def has(self, key: str) -> bool:
        if self._map is not None:
            return key in self._map
        return key in self._header(self._file)

    def tensor(self, key: str) -> torch.Tensor:
        path = self._file if self._map is None else os.path.join(self._root, self._map[key])
        info = self._header(path)[key]
        handle = self._files.get(path)
        if handle is None:
            handle = open(path, "rb")
            self._files[path] = handle
        return _slice_tensor(handle, self._data_start[path], info)

    def _header(self, path: str) -> dict:
        header = self._headers.get(path)
        if header is None:
            header, start = _read_header(path)
            self._headers[path] = header
            self._data_start[path] = start
        return header

    def close(self):
        for handle in self._files.values():
            handle.close()
        self._files.clear()


_ST_DTYPE = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "U16": torch.uint16,
    "I32": torch.int32,
    "U32": torch.uint32,
    "I64": torch.int64,
    "U64": torch.uint64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": getattr(torch, "float8_e4m3fn", None),
    "F8_E5M2": getattr(torch, "float8_e5m2", None),
}


def _read_header(path: str):
    """Header JSON and the byte where tensor data starts. Does not use the safetensors crate.

    The merger used to pad between tensors so each one started on 8 bytes. The
    safetensors reader rejects that gap (``invalid offset``). Offsets in the
    header are still the real bytes, so we read those slices ourselves.
    """
    import struct

    with open(path, "rb") as handle:
        (size,) = struct.unpack("<Q", handle.read(8))
        if size <= 0 or size > 100 << 20:
            raise RuntimeError(f"safetensors header of {path} is {size} bytes, that is not a weight file")
        raw = handle.read(size)
    return json.loads(raw), 8 + size


def _slice_tensor(handle, data_start: int, info: dict) -> torch.Tensor:
    begin, end = info["data_offsets"]
    dtype = _ST_DTYPE.get(info["dtype"])
    if dtype is None:
        raise RuntimeError(f"unsupported safetensors dtype {info['dtype']}")
    shape = [int(dim) for dim in info["shape"]]
    handle.seek(data_start + begin)
    raw = handle.read(end - begin)
    if len(raw) != end - begin:
        raise RuntimeError("safetensors file ended before the tensor bytes")
    # frombuffer borrows the bytearray. clone() so the tensor owns its memory.
    tensor = torch.frombuffer(bytearray(raw), dtype=dtype).clone()
    return tensor.reshape(shape)


class NVFP4Linear(nn.Module):
    """One ModelOpt NVFP4 matrix. Packed tensors are plain attributes, so ``module.cuda()`` leaves them in RAM."""

    def __init__(self, in_features: int, out_features: int, packed, scales, scale2, input_scale):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.packed = packed.contiguous()
        self.scales = scales.contiguous()
        self.scale2 = scale2.reshape(-1).contiguous()
        self.input_scale = None if input_scale is None else input_scale.reshape(-1).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        packed = self.packed
        scales = self.scales
        scale2 = self.scale2
        if packed.device != device:
            packed = packed.to(device, non_blocking=True)
            scales = scales.to(device, non_blocking=True)
            scale2 = scale2.to(device, non_blocking=True)
        weight = _dequantize(packed, scales, scale2, x.dtype)
        return F.linear(x, weight)


def _dequantize(packed: torch.Tensor, scales: torch.Tensor, scale2: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``e2m1 * fp8_block_scale * weight_scale_2``. Low nibble is the even column. Block size 16 along K."""
    packed = packed.contiguous().view(torch.uint8)
    rows, half_k = packed.shape
    blocks = half_k * 2 // 16
    if scales.shape != (rows, blocks):
        raise RuntimeError(f"NVFP4 scale shape {tuple(scales.shape)} does not match packed {tuple(packed.shape)}")
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=packed.device)
    global_scale = scale2.to(device=packed.device, dtype=torch.float32).reshape(-1)
    if global_scale.numel() == 1:
        global_scale = global_scale.expand(rows)
    elif global_scale.numel() != rows:
        raise RuntimeError(f"weight_scale_2 has {global_scale.numel()} values, expected 1 or {rows}")
    out = packed.new_empty(rows, half_k * 2, dtype=dtype)
    step = max(1, (8 << 20) // max(half_k * 2, 1))  # about 32 MB of fp32 values at a time
    for start in range(0, rows, step):
        end = min(start + step, rows)
        chunk = packed[start:end]
        index = torch.stack((chunk & 0x0F, chunk >> 4), dim=-1).reshape(end - start, half_k * 2)
        values = lut[index.long()]
        block_scale = scales[start:end].to(torch.float32).unsqueeze(-1)
        row_scale = global_scale[start:end].view(-1, 1, 1)
        decoded = (values.view(end - start, blocks, 16) * block_scale * row_scale).reshape(end - start, half_k * 2)
        out[start:end] = decoded.to(dtype)
    return out


def _pin(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type == "cpu" and torch.cuda.is_available():
        try:
            return tensor.pin_memory()
        except RuntimeError:
            return tensor
    return tensor


def _rebuild_rope(model) -> None:
    rotary = getattr(model, "rotary_emb", None)
    if rotary is None or not hasattr(rotary, "config"):
        return
    fresh = rotary.__class__(rotary.config).to("cpu")
    rotary.inv_freq = fresh.inv_freq
    rotary.original_inv_freq = fresh.original_inv_freq
    rotary.attention_scaling = fresh.attention_scaling


def load_nvfp4_text_model(weights: str, tokenizer_dir: str):
    try:
        from transformers import AutoConfig, Qwen3_5TextModel
    except ImportError as exc:
        raise RuntimeError(
            "NVFP4 Qwen3.5 needs transformers>=5.5, which provides Qwen3_5TextModel. "
            "pip install -r requirements.txt inside the ComfyUI environment."
        ) from exc

    config = AutoConfig.from_pretrained(tokenizer_dir)
    text_config = getattr(config, "text_config", config)
    if getattr(text_config, "model_type", None) != "qwen3_5_text":
        from transformers import Qwen3_5TextConfig

        raw = config.to_dict()
        text_config = Qwen3_5TextConfig(**raw["text_config"])
    text_config.use_cache = False

    try:
        from inference.utils.vram_budget import info_enabled
        show = info_enabled("text")
    except Exception:
        show = False
    if show:
        log.info("[MAGI-2 nvfp4] building the text tower on the meta device")
    with torch.device("meta"):
        model = Qwen3_5TextModel(text_config)

    store = _ShardStore(weights)
    replaced = 0
    try:
        for name, module in list(model.named_modules()):
            if not isinstance(module, nn.Linear):
                continue
            key = _PREFIX + name + ".weight"
            if not store.has(key):
                raise RuntimeError(f"NVFP4 checkpoint has no {key}")
            weight = store.tensor(key)
            if weight.dtype != torch.uint8:
                continue
            scale_key = _PREFIX + name + ".weight_scale"
            scale2_key = _PREFIX + name + ".weight_scale_2"
            scales = store.tensor(scale_key)
            scale2 = store.tensor(scale2_key)
            input_scale = store.tensor(_PREFIX + name + ".input_scale") if store.has(_PREFIX + name + ".input_scale") else None
            out_features, half_k = weight.shape
            in_features = half_k * 2
            if (module.out_features, module.in_features) != (out_features, in_features):
                raise RuntimeError(
                    f"{name}: architecture expects Linear({module.in_features}, {module.out_features}), "
                    f"checkpoint unpacks to ({in_features}, {out_features})")
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, NVFP4Linear(
                in_features, out_features, _pin(weight), _pin(scales), _pin(scale2), input_scale))
            replaced += 1
        if replaced == 0:
            raise RuntimeError(f"{weights} has no packed NVFP4 linear weights under {_PREFIX}")

        model.to_empty(device="cpu")
        model.to(dtype=torch.bfloat16)
        missing = []
        for name, param in model.named_parameters():
            key = _PREFIX + name
            if not store.has(key):
                missing.append(key)
                continue
            loaded = store.tensor(key)
            if tuple(loaded.shape) != tuple(param.shape):
                raise RuntimeError(f"{key}: checkpoint {tuple(loaded.shape)} != parameter {tuple(param.shape)}")
            param.copy_(loaded.to(dtype=param.dtype))
        if missing:
            raise RuntimeError("NVFP4 checkpoint is missing " + ", ".join(missing[:8]))
        _rebuild_rope(model)
    finally:
        store.close()

    compute = "cpu"
    if torch.cuda.is_available():
        model.to(device="cuda")
        compute = "cuda"
    model.eval()
    model.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    try:
        from inference.utils.vram_budget import info_enabled
        show = info_enabled("text")
    except Exception:
        show = False
    if show:
        log.info(
            "[MAGI-2 nvfp4] %d packed linears, %.2f GiB of bf16 leftovers on %s. "
            "Weights stay packed in RAM and one matrix is unpacked to bf16 per GEMM. input_scale is ignored.",
            replaced, n_params * 2 / 2**30, compute)
    return model


def load_nvfp4_text_encoder(weights: str, skip_layer: int = 2):
    """A ``Qwen35TextEncoder`` whose tower is the NVFP4 checkpoint at ``weights``."""
    from inference.model.qwen35 import Qwen35TextEncoder

    tok_dir = tokenizer_dir_for(weights)
    model = load_nvfp4_text_model(weights, tok_dir)
    return Qwen35TextEncoder(model_path=tok_dir, device="cpu", skip_layer=skip_layer, text_model=model)
