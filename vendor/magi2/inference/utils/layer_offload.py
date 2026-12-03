# Layer streaming for MAGI-2 on 16 GB-class GPUs.
# One TransformerLayer (and its NVFP4 experts) is copied to the GPU for its
# forward, then back to CPU RAM. The MoE kernel still dequantizes that single
# layer to bf16 (~5.6 GiB). The rest of the stack stays in system RAM.
# This is our own streamer. It follows the same idea as MMGP block offload
# (deepbeepmeep) but does not include MMGP source (GPL-3).

from __future__ import annotations

import contextlib
import os

import torch


def enabled() -> bool:
    return os.environ.get("MAGI2_LAYER_OFFLOAD", "0") == "1"


def raise_if_interrupted() -> None:
    """Honour ComfyUI's Stop button between layers, not only between steps.

    The flag is read on the Python side. A CUDA kernel that is already running,
    including one stalled in shared GPU memory, finishes first. The next layer
    is not copied to the card.
    """
    try:
        import comfy.model_management as mm
    except Exception:
        return
    throw = getattr(mm, "throw_exception_if_processing_interrupted", None)
    if throw is not None:
        throw()


def _tracked(module):
    """Parameters and buffers of ``module``, each object once.

    ``module.to()`` is not used. ``Module._apply`` replaces every buffer with a
    new tensor, and on current PyTorch it can replace parameters too. Restoring
    ``.data`` on the objects we saved then writes into the orphans, and the
    tensor now registered on the module stays on the GPU. One layer's NVFP4
    experts are ~1.5 GiB; forty of those copies are what pins a 16 GB card and
    climbs through Windows shared GPU memory before step 1. Swapping ``.data``
    keeps the same objects, so the restore actually frees the copy.
    """
    seen = set()
    tensors = []
    for tensor in list(module.parameters()) + list(module.buffers()):
        if tensor is None or id(tensor) in seen:
            continue
        seen.add(id(tensor))
        tensors.append(tensor)
    return tensors


def _same_device(tensor, device) -> bool:
    if tensor.device.type != getattr(device, "type", None):
        return False
    if device.type == "cuda":
        return tensor.device.index == device.index
    return True


def park_cuda_weights(module) -> int:
    """Move a fully loaded module back to CPU. Returns bytes moved.

    ComfyUI loads the refiner in one go when the file is about 13 GiB: that
    "fits" a 16 GiB card, so ``full load`` is true and nothing is left for
    activations. The 408k-token clip then spills into Windows shared GPU
    memory and the first step never finishes. Streaming copies one layer
    back. Inference tensors are replaced, not ``.data``-assigned: writing
    ``.data`` leaves a version counter ``F.linear`` will not read.
    """
    if module is None:
        return 0
    moved = 0
    with torch.inference_mode(False):
        with torch.no_grad():
            for mod in module.modules():
                for store_name, is_param in (("_parameters", True), ("_buffers", False)):
                    store = getattr(mod, store_name, None)
                    if not store:
                        continue
                    for name, tensor in list(store.items()):
                        if tensor is None or not torch.is_tensor(tensor):
                            continue
                        if tensor.is_meta or tensor.device.type != "cuda":
                            continue
                        cpu = tensor.detach().to("cpu").contiguous()
                        if _is_inference(cpu):
                            cpu = cpu.clone()
                        moved += cpu.numel() * cpu.element_size()
                        if is_param:
                            store[name] = torch.nn.Parameter(cpu, requires_grad=False)
                        else:
                            store[name] = cpu
                        del tensor
    if moved and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return moved


def _is_inference(tensor) -> bool:
    check = getattr(tensor, "is_inference", None)
    if check is None:
        return False
    try:
        return bool(check())
    except Exception:
        return False


def _plain(tensor, device):
    """A normal tensor on ``device``.

    ``.to()`` on an inference tensor stays an inference tensor. Putting that
    storage into the parameter with ``.data`` leaves the inference version
    counter behind, and the next ``F.linear`` raises "Inference tensors do not
    track version counter" even though ``is_inference()`` may already say no.
    ``clone()`` outside inference mode builds a real version counter.
    """
    with torch.inference_mode(False):
        with torch.no_grad():
            out = tensor.detach().to(device=device, copy=True)
            if _is_inference(out):
                out = out.clone()
            if not out.is_contiguous():
                out = out.contiguous()
            return out


def _relocate(module, device, names=None):
    """Point parameters and buffers at ``device``. Returns undo records.

    A normal tensor swaps ``.data``, so the Parameter object stays the one
    registered on the module. Restoring ``.data`` then really drops the GPU
    copy. Replacing the object and writing ``.data`` on the old one is the
    leak that pinned a 16 GB card.

    An inference tensor cannot take a new ``.data`` (see ``_plain``). The
    object is lifted out of ``_parameters`` / ``_buffers`` for the forward
    and put back after. The file-backed tensor is not written.
    """
    undos = []
    if module is None:
        return undos
    seen = {}
    modules = (module,) if names is not None else module.modules()
    for mod in modules:
        for store_name, is_param in (("_parameters", True), ("_buffers", False)):
            store = getattr(mod, store_name, None)
            if not store:
                continue
            for name, tensor in list(store.items()):
                if names is not None and name not in names:
                    continue
                if tensor is None or not torch.is_tensor(tensor):
                    continue
                if tensor.is_meta or _same_device(tensor, device):
                    continue
                key = id(tensor)
                if _is_inference(tensor):
                    if key not in seen:
                        fresh = _plain(tensor, device)
                        seen[key] = (
                            torch.nn.Parameter(fresh, requires_grad=False)
                            if is_param
                            else fresh
                        )
                    store[name] = seen[key]
                    undos.append(("slot", store, name, tensor))
                    continue
                if key in seen:
                    continue
                saved = tensor.data
                with torch.inference_mode(False):
                    with torch.no_grad():
                        tensor.data = _plain(tensor, device)
                seen[key] = tensor
                undos.append(("data", tensor, saved))
    if undos:
        _note_stream()
    return undos


def _undo(undos) -> None:
    with torch.inference_mode(False):
        with torch.no_grad():
            for kind, a, b, *rest in reversed(undos):
                if kind == "slot":
                    a[b] = rest[0]
                elif a.data is not b:
                    a.data = b


_LEAK_WARNED = False
_STREAM_LOGGED = False


def _note_stream() -> None:
    global _STREAM_LOGGED
    if _STREAM_LOGGED:
        return
    _STREAM_LOGGED = True
    import logging
    logging.getLogger(__name__).warning(
        "[MAGI-2] layer weights move onto the GPU for the forward, then the CPU copies are registered again."
    )


def _warn_still_cuda(module) -> None:
    global _LEAK_WARNED
    if _LEAK_WARNED:
        return
    for tensor in _tracked(module):
        if not tensor.is_meta and tensor.device.type == "cuda":
            _LEAK_WARNED = True
            import logging
            logging.getLogger(__name__).warning(
                "[MAGI-2] a streamed layer is still on the GPU after its forward. "
                "That leftover copy is what fills the card and then Windows shared memory."
            )
            return


def _small_card(device) -> bool:
    """16 GB-class cards spill into Windows shared GPU memory at the ceiling.

    ``memory_reserved`` under cudaMallocAsync does not match what Task Manager
    shows, so a 70% check never trims the pool and shared memory only climbs.
    """
    try:
        total = torch.cuda.get_device_properties(device).total_memory
    except Exception:
        return False
    return 0 < total <= 20 * (1 << 30)


def _maybe_empty_cache(device) -> None:
    if device is None or not torch.cuda.is_available():
        return
    force = os.environ.get("MAGI2_EMPTY_CACHE", "0") == "1" or _small_card(device)
    try:
        from inference.utils.vram_budget import profile

        reserved = torch.cuda.memory_reserved(device)
        total = torch.cuda.get_device_properties(device).total_memory
        ratio = profile().cache_ratio
    except Exception:
        reserved, total, ratio = 0, 1, 0.70
    if not (force or reserved > int(total * ratio)):
        return
    # No gc.collect() here. A 67 GiB mapped checkpoint makes a full collection
    # pause for seconds, eighty times a step, which looks exactly like the
    # hang at 0%. The GPU copy is dropped by restoring ``.data``; empty_cache
    # then gives the caching pool back to the driver.
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    ipc_collect = getattr(torch.cuda, "ipc_collect", None)
    if ipc_collect is not None:
        ipc_collect()


def _finish_layer(device) -> None:
    """Wait until this layer's kernels have finished reading its weights.

    Kernel launches return before the GPU is done. Restoring the CPU storage
    any earlier frees those weights while a kernel still uses them, and the
    next layer then allocates on top of memory that is still live. On a 16 GB
    card that overflow is Windows shared GPU memory, and the step sits at 0%.
    """
    if device is None or not torch.cuda.is_available():
        return
    torch.cuda.synchronize(device)


@contextlib.contextmanager
def weights_on(module, device):
    """Point ``module`` at ``device`` for the block, then back at its CPU storage.

    A no-op when layer offload is off, or the weights are already on ``device``.
    """
    if not enabled() or device is None or getattr(device, "type", None) != "cuda":
        yield
        return
    tensors = _tracked(module)
    if tensors and all(_same_device(tensor, device) or tensor.is_meta for tensor in tensors):
        yield
        return
    undos = _relocate(module, device)
    try:
        yield
    finally:
        _finish_layer(device)
        _undo(undos)
        _warn_still_cuda(module)
        _maybe_empty_cache(device)


def call_on_cuda(module, *args):
    """Run ``module(*args)`` with that module's weights on the latent device.

    Weights are pointed back at their original CPU storage afterwards, not copied
    into a new RAM tensor. On a 16 GB-class card the CUDA cache is dropped after
    every layer: cudaMallocAsync does not report its pool through
    ``memory_reserved``, and a 70% check therefore never runs. Anything left
    reserved is what Windows keeps as shared GPU memory. Set MAGI2_EMPTY_CACHE=1
    to drop the cache after every layer on a bigger card too.
    """
    if not enabled():
        return module(*args)
    device = None
    for arg in args:
        if torch.is_tensor(arg) and arg.device.type == "cuda":
            device = arg.device
            break
    if device is None:
        return module(*args)
    tensors = _tracked(module)
    # Already resident (a 24 GB+ card that loaded the whole stack, or a second
    # call on the same device). Do not sync or empty the cache: that is the
    # fast path, and it must stay as fast as a normal forward.
    if not tensors or all(_same_device(tensor, device) or tensor.is_meta for tensor in tensors):
        return module(*args)
    undos = _relocate(module, device)
    try:
        return module(*args)
    finally:
        _finish_layer(device)
        _undo(undos)
        _warn_still_cuda(module)
        _maybe_empty_cache(device)


@contextlib.contextmanager
def modules_on(modules, device):
    """Same contract as ``weights_on``, for several modules at once."""
    if not enabled() or device is None or getattr(device, "type", None) != "cuda":
        yield
        return
    jobs = []
    undos = []
    for module in modules:
        if module is None:
            continue
        tensors = _tracked(module)
        if not tensors or all(_same_device(tensor, device) or tensor.is_meta for tensor in tensors):
            continue
        jobs.append(module)
        undos.extend(_relocate(module, device))
    try:
        yield
    finally:
        _finish_layer(device)
        _undo(undos)
        if jobs:
            _warn_still_cuda(jobs[0])
        _maybe_empty_cache(device)


@contextlib.contextmanager
def params_on(module, names, device):
    """Move a handful of parameters (the mHC vectors) without the rest of the layer.

    ``module.to`` would drag the MoE experts along. These tensors are tiny; the
    experts stay on CPU until the MLP phase asks for them. ``names`` are
    attributes of ``module``.
    """
    if not enabled() or device is None or getattr(device, "type", None) != "cuda":
        yield
        return
    if module is None:
        yield
        return
    wanted = set(names)
    present = [
        tensor
        for name in wanted
        for tensor in (getattr(module, name, None),)
        if torch.is_tensor(tensor)
    ]
    if not present or all(_same_device(tensor, device) or tensor.is_meta for tensor in present):
        yield
        return
    undos = _relocate(module, device, names=wanted)
    try:
        yield
    finally:
        _finish_layer(device)
        _undo(undos)
        _maybe_empty_cache(device)
