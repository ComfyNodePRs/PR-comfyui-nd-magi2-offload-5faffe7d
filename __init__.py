from . import magi2_comfy_model, nodes_model
from .nodes import MAGI2NativeGenerate, MAGI2NativeLoader, MAGI2NativeUnload
from .nodes_model import install_preview_rate_hook, register_preview_rate

# Teach ComfyUI core the MAGI-2 model type (stock Load Diffusion Model then works).
magi2_comfy_model.register()
# Video Helper Suite may already be imported. The prompt hook covers the case
# where it loads later, before the sampler's previewer is built.
install_preview_rate_hook()
register_preview_rate()

# ComfyUI registers NODE_CLASS_MAPPINGS and then returns. A comfy_entrypoint
# in the same module is never called, so the aspect node has to live here.
NODE_CLASS_MAPPINGS = {
    "MAGI2NativeLoader": MAGI2NativeLoader,
    "MAGI2NativeGenerate": MAGI2NativeGenerate,
    "MAGI2NativeUnload": MAGI2NativeUnload,
    **nodes_model.NODE_CLASS_MAPPINGS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MAGI2NativeLoader": "ND MAGI-2 Load (native, 1 GPU)",
    "MAGI2NativeGenerate": "ND MAGI-2 Generate (native)",
    "MAGI2NativeUnload": "ND MAGI-2 Unload (native)",
    **nodes_model.NODE_DISPLAY_NAME_MAPPINGS,
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
