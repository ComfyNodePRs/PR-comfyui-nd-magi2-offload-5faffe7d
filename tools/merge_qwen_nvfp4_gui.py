#!/usr/bin/env python3
"""Merge a sharded ModelOpt Qwen3.5 NVFP4 folder into one safetensors file.

Double-click merge_qwen_nvfp4_gui.bat, or:

    python merge_qwen_nvfp4_gui.py

The window asks for the source folder (the Hugging Face snapshot, with
model-00001-of-00006.safetensors and model.safetensors.index.json) and the
folder to write into. Convert streams the bytes, so it does not need another
20 GB of RAM on top of the disk cache.

By default only ``model.language_model.*`` is kept. MAGI-2 never runs the
vision tower, lm_head or MTP. The tokenizer and config live in the node
(``assets/qwen35``), so no sidecar folder is written unless ``--copy-sidecar``.

Stdlib only. The GUI needs tkinter, which the normal Windows Python has.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import struct
import sys
import threading
import time
import traceback

CHUNK = 64 << 20
SIDECAR = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
    "hf_quant_config.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
)


def read_header(path):
    with open(path, "rb") as handle:
        (size,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(size))
    return header, 8 + size


def merge_qwen_nvfp4(source, dest_dir, filename, language_only=True, overwrite=False, progress=None, copy_sidecar=False):
    """Stream-merge. ``progress(done, total, message)`` may be called often. Returns the safetensors path."""

    def report(done, total, message):
        if progress is not None:
            progress(done, total, message)

    source = os.path.abspath(source)
    dest_dir = os.path.abspath(dest_dir)
    if not os.path.isdir(source):
        raise RuntimeError(f"папка исходника не найдена: {source}")
    if not filename.endswith(".safetensors"):
        filename += ".safetensors"
    os.makedirs(dest_dir, exist_ok=True)
    out_path = os.path.join(dest_dir, filename)
    if os.path.exists(out_path) and not overwrite:
        raise RuntimeError(f"файл уже есть (включи Overwrite или смени имя): {out_path}")

    index_path = os.path.join(source, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        weight_map = json.load(open(index_path, encoding="utf-8"))["weight_map"]
        shards = []
        for shard in sorted(set(weight_map.values())):
            path = os.path.join(source, shard)
            if not os.path.isfile(path):
                raise RuntimeError(f"в индексе есть {shard}, но файла нет")
            shards.append(path)
    else:
        weight_map = None
        shards = [
            os.path.join(source, name)
            for name in sorted(os.listdir(source))
            if name.endswith(".safetensors")
        ]
        if not shards:
            raise RuntimeError(f"в {source} нет .safetensors")

    merged = {}
    plan = []
    offset = 0
    skipped = 0
    report(0, 1, "читаю заголовки шардов")
    for shard_path in shards:
        header, data_start = read_header(shard_path)
        header.pop("__metadata__", None)
        order = sorted(header.items(), key=lambda item: item[1]["data_offsets"][0])
        for key, info in order:
            if language_only and not key.startswith("model.language_model."):
                skipped += 1
                continue
            if weight_map is not None and weight_map.get(key) != os.path.basename(shard_path):
                continue
            if key in merged:
                raise RuntimeError(f"повтор ключа {key}")
            begin, end = info["data_offsets"]
            length = end - begin
            merged[key] = {
                "dtype": info["dtype"],
                "shape": info["shape"],
                "data_offsets": [offset, offset + length],
            }
            # No padding between tensors. safetensors requires the next tensor
            # to start exactly where the previous one ended. Only the JSON
            # header is padded to 8 bytes, below.
            plan.append((shard_path, data_start + begin, length))
            offset += length
    if not merged:
        raise RuntimeError("после фильтра не осталось ни одного тензора")

    meta = {
        "format": "pt",
        "quant_algo": "NVFP4",
        "group_size": "16",
        "magi2_encoder": "qwen3.5-27b-nvfp4",
        "weight_prefix": "model.language_model.",
        "language_only": "1" if language_only else "0",
        "merged_from": os.path.basename(source),
        "merged_shards": str(len(shards)),
    }
    blob = json.dumps({"__metadata__": meta, **merged}, separators=(",", ":")).encode("utf-8")
    blob += b" " * (-len(blob) % 8)

    tmp = out_path + ".partial"
    done = 0
    last = 0.0
    started = time.time()
    report(0, offset, f"пишу {len(merged)} тензоров, пропущено {skipped}, {offset / 2**30:.2f} ГиБ")
    current = None
    handle = None
    try:
        with open(tmp, "wb") as out:
            out.write(struct.pack("<Q", len(blob)))
            out.write(blob)
            for path, start, length in plan:
                if path != current:
                    if handle is not None:
                        handle.close()
                    handle = open(path, "rb")
                    current = path
                handle.seek(start)
                left = length
                while left:
                    buf = handle.read(min(CHUNK, left))
                    if not buf:
                        raise RuntimeError(f"файл оборвался: {path}")
                    out.write(buf)
                    left -= len(buf)
                    done += len(buf)
                    now = time.time()
                    if now - last >= 0.25:
                        last = now
                        report(done, offset, os.path.basename(path))
            out.flush()
            os.fsync(out.fileno())
    except Exception:
        if handle is not None:
            handle.close()
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    if handle is not None:
        handle.close()
    os.replace(tmp, out_path)

    stem, _ext = os.path.splitext(filename)
    side = ""
    if copy_sidecar:
        side = os.path.join(dest_dir, stem)
        os.makedirs(side, exist_ok=True)
        copied = []
        for name in SIDECAR:
            src = os.path.join(source, name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(side, name))
                copied.append(name)
        if "tokenizer.json" not in copied or "config.json" not in copied:
            raise RuntimeError(
                "веса записаны, но в исходной папке нет tokenizer.json или config.json. "
                "Скачай снимок репозитория целиком, не только шарды.")
    report(offset, offset, f"готово за {time.time() - started:.0f} с")
    return out_path, side, len(merged), skipped, offset


def _run_cli(args):
    def progress(done, total, message):
        if total:
            print(f"[merge] {done / 2**30:.2f}/{total / 2**30:.2f} GiB  {message}", flush=True)
        else:
            print(f"[merge] {message}", flush=True)

    out, side, kept, skipped, nbytes = merge_qwen_nvfp4(
        args.src, args.dst, args.name, language_only=not args.keep_all, overwrite=args.overwrite,
        progress=progress, copy_sidecar=args.copy_sidecar)
    print(f"[merge] wrote {out} ({nbytes / 2**30:.2f} GiB, {kept} tensors, skipped {skipped})")
    if side:
        print(f"[merge] tokenizer+config: {side}")
    else:
        print("[merge] no sidecar folder; the node has its own tokenizer")


def main_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("MAGI-2 · склейка Qwen3.5 NVFP4")
    root.geometry("760x560")
    root.minsize(640, 480)

    source_var = tk.StringVar()
    dest_var = tk.StringVar()
    name_var = tk.StringVar(value="qwen3.5-27b-nvfp4.safetensors")
    language_var = tk.BooleanVar(value=True)
    overwrite_var = tk.BooleanVar(value=False)
    sidecar_var = tk.BooleanVar(value=False)
    events = queue.Queue()
    running = {"flag": False}

    pad = {"padx": 8, "pady": 4}
    frame = ttk.Frame(root)
    frame.pack(fill="x", **pad)

    def row(label, variable, browse):
        line = ttk.Frame(frame)
        line.pack(fill="x", pady=3)
        ttk.Label(line, text=label, width=18).pack(side="left")
        entry = ttk.Entry(line, textvariable=variable)
        entry.pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(line, text="Обзор…", command=browse).pack(side="left")
        return entry

    def browse_source():
        path = filedialog.askdirectory(title="Папка исходника (HF snapshot)")
        if path:
            source_var.set(path)

    def browse_dest():
        path = filedialog.askdirectory(title="Куда сохранить")
        if path:
            dest_var.set(path)

    row("Папка исходника", source_var, browse_source)
    row("Папка сохранения", dest_var, browse_dest)
    name_line = ttk.Frame(frame)
    name_line.pack(fill="x", pady=3)
    ttk.Label(name_line, text="Имя файла", width=18).pack(side="left")
    ttk.Entry(name_line, textvariable=name_var).pack(side="left", fill="x", expand=True, padx=4)

    flags = ttk.Frame(frame)
    flags.pack(fill="x", pady=3)
    ttk.Checkbutton(
        flags, text="Только текстовая башня (без vision, lm_head, mtp)", variable=language_var
    ).pack(anchor="w")
    ttk.Checkbutton(flags, text="Overwrite, если файл уже есть", variable=overwrite_var).pack(anchor="w")
    ttk.Checkbutton(
        flags, text="Ещё и папку tokenizer рядом (не нужно, он уже в ноде)", variable=sidecar_var
    ).pack(anchor="w")

    button_row = ttk.Frame(frame)
    button_row.pack(fill="x", pady=6)
    convert = ttk.Button(button_row, text="Convert")
    convert.pack(side="left")
    progress = ttk.Progressbar(button_row, mode="determinate", maximum=1000)
    progress.pack(side="left", fill="x", expand=True, padx=8)

    log_box = tk.Text(root, height=18, wrap="word", state="disabled")
    log_box.pack(fill="both", expand=True, padx=8, pady=8)

    def write_log(text):
        log_box.configure(state="normal")
        log_box.insert("end", text + "\n")
        log_box.see("end")
        log_box.configure(state="disabled")

    def pump():
        try:
            while True:
                kind, payload = events.get_nowait()
                if kind == "log":
                    write_log(payload)
                elif kind == "bar":
                    done, total = payload
                    progress["value"] = 0 if not total else min(1000, int(done * 1000 / total))
                elif kind == "done":
                    running["flag"] = False
                    convert.configure(state="normal")
                    write_log(payload)
                elif kind == "error":
                    running["flag"] = False
                    convert.configure(state="normal")
                    write_log(payload)
                    messagebox.showerror("Convert", payload.splitlines()[-1][:500])
        except queue.Empty:
            pass
        root.after(100, pump)

    def on_progress(done, total, message):
        events.put(("bar", (done, total)))
        events.put(("log", message if not total else f"{done / 2**30:.2f} / {total / 2**30:.2f} ГиБ  {message}"))

    def worker():
        try:
            out, side, kept, skipped, nbytes = merge_qwen_nvfp4(
                source_var.get().strip(),
                dest_var.get().strip(),
                name_var.get().strip() or "qwen3.5-27b-nvfp4.safetensors",
                language_only=language_var.get(),
                overwrite=overwrite_var.get(),
                progress=on_progress,
                copy_sidecar=sidecar_var.get(),
            )
            extra = f"\nтокенайзер и config: {side}" if side else "\nпапка рядом не нужна, токенайзер уже в ноде"
            events.put(("done", f"готово: {out}\n{nbytes / 2**30:.2f} ГиБ, тензоров {kept}, пропущено {skipped}{extra}"))
        except Exception:
            events.put(("error", traceback.format_exc()))

    def start():
        if running["flag"]:
            return
        if not source_var.get().strip() or not dest_var.get().strip():
            messagebox.showinfo("Convert", "Выбери папку исходника и папку сохранения.")
            return
        running["flag"] = True
        convert.configure(state="disabled")
        progress["value"] = 0
        write_log("--- Convert ---")
        threading.Thread(target=worker, daemon=True).start()

    convert.configure(command=start)
    root.after(100, pump)
    root.mainloop()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Merge a sharded Qwen3.5 NVFP4 folder into one safetensors file.")
    parser.add_argument("--src", help="Hugging Face snapshot folder")
    parser.add_argument("--dst", help="Destination folder")
    parser.add_argument("--name", default="qwen3.5-27b-nvfp4.safetensors")
    parser.add_argument("--keep-all", action="store_true", help="Also keep vision, lm_head and mtp")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--copy-sidecar", action="store_true", help="Also write the tokenizer folder next to the file")
    args = parser.parse_args(argv)
    if args.src or args.dst:
        if not args.src or not args.dst:
            parser.error("--src and --dst are both required in CLI mode")
        _run_cli(args)
        return
    try:
        main_gui()
    except ImportError as exc:
        sys.exit(
            "Нет tkinter. Поставь обычный Python для Windows (галка tcl/tk) "
            f"или запусти так: python merge_qwen_nvfp4_gui.py --src ПАПКА --dst ПАПКА\n{exc}"
        )


if __name__ == "__main__":
    main()
