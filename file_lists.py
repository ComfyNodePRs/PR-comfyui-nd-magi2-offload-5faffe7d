"""Dropdown entries for safetensors that already live in ComfyUI model folders."""

from __future__ import annotations

import os


def safetensors_choices(*folders: str) -> list[str]:
    """``folder/relative.safetensors`` for every safetensors file in those ComfyUI model folders."""
    import folder_paths

    found: list[str] = []
    for folder in folders:
        if folder not in folder_paths.folder_names_and_paths:
            continue
        try:
            names = folder_paths.get_filename_list(folder)
        except Exception:
            continue
        for name in names:
            if name.lower().endswith((".safetensors", ".sft")):
                found.append(f"{folder}/{name}")
    return sorted(found)


def resolve_choice(choice: str, *folders: str) -> str:
    """Turn a dropdown value back into an absolute file path."""
    import folder_paths

    choice = (choice or "").strip()
    folder, sep, name = choice.partition("/")
    if sep != "/" or folder not in folders or not name:
        raise FileNotFoundError(
            f"choose a file from the list ({', '.join(folders)}), got {choice!r}")
    path = folder_paths.get_full_path(folder, name)
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"not on disk: {choice}")
    return os.path.realpath(path)
