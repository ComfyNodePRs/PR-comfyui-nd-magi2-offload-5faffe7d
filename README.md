# comfyui-nd-magi2-offload

[Русский](README.ru.md)

ComfyUI nodes for **MAGI-2 Preview** that stream one transformer layer at a time. The target is a 16 GB NVIDIA card plus a lot of system RAM, not the 96 GB the upstream native pack expects.

This is MAGI-2 Preview (about 114B total, about 6B active). It is not the later MAGI-2 flagship, whose weights are not in this pack.

Do not install this next to [comfyui-magi2-native](https://github.com/Colnb83/comfyui-magi2-native). Both register the same model type.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

The inference code in `vendor/magi2/` is from [SandAI-org/MAGI-2-preview](https://github.com/SandAI-org/MAGI-2-preview). The ComfyUI integration is adapted from [Colnb83/comfyui-magi2-native](https://github.com/Colnb83/comfyui-magi2-native). Both are Apache-2.0. MMGP is not included. This repository is not affiliated with SandAI.

Weights are not in this git repo. The ComfyUI set is [NeuralDreamer/MAGI-2-Preview-NVFP4-Comfy](https://huggingface.co/NeuralDreamer/MAGI-2-Preview-NVFP4-Comfy). Preview, refiner, Wan 2.2 VAE and the Qwen text encoder in that repo are Apache-2.0. The audio VAE is not: it stays under the [Stability AI Community License](https://huggingface.co/stabilityai/stable-audio-open-1.0/blob/main/LICENSE.md).

## Requirements

- ComfyUI, Python 3.10+
- NVIDIA GPU. 16 GB is the path this pack tunes. Cards at or under 20 GB stream a layer in pieces. Larger cards keep the whole layer on GPU.
- System RAM in the 128 GB class. The preview stack is tens of gigabytes and stays in RAM after the first step.
- Windows: `triton-windows` (the import name is still `triton`). Most ComfyUI Windows builds already have it. Linux: upstream `triton>=3.5`.

## Install

```text
ComfyUI/custom_nodes/comfyui-nd-magi2-offload
```

From a shell that uses ComfyUI's Python:

```bash
pip install -r requirements.txt
```

On Windows that line installs `triton-windows`, not PyPI `triton` (there is no Windows wheel, so a plain `triton>=3.5` line fails with `from versions: none`). An already installed `triton-windows` 3.5 or newer is left as it is.

Restart ComfyUI. Loading the model should log:

```text
[MAGI-2 offload] keeping the denoiser on CPU
```

To put the whole denoiser on the GPU instead (about 80 GB or more):

```bash
set MAGI2_LAYER_OFFLOAD=0
```

On Linux or macOS use `export`.

## Weights

Download the ComfyUI layout from [NeuralDreamer/MAGI-2-Preview-NVFP4-Comfy](https://huggingface.co/NeuralDreamer/MAGI-2-Preview-NVFP4-Comfy):

```bash
hf download NeuralDreamer/MAGI-2-Preview-NVFP4-Comfy --local-dir magi2-dl
```

Copy `magi2-dl/comfyui/diffusion_models`, `text_encoders` and `vae` into `ComfyUI/models/` under the same names.

| File | Where |
| --- | --- |
| `magi2_preview_nvfp4_comfy.safetensors` | `models/diffusion_models/` |
| `magi2_refiner.safetensors` | `models/diffusion_models/` |
| `qwen3.5-27b-magi2-preview-nvfp4.safetensors` | `models/text_encoders/` |
| `wan2.2_vae.safetensors` | `models/vae/` |
| `stable-audio-open-1_magi2-preview_audio_vae.safetensors` | `models/vae/` |

Those files are a repack, not a new model. The preview and the refiner come from [colinb83/MAGI-2-preview-NVFP4](https://huggingface.co/colinb83/MAGI-2-preview-NVFP4), quantised from [sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview). The text encoder is [berkerdooo/Qwen3.5-27B-NVFP4](https://huggingface.co/berkerdooo/Qwen3.5-27B-NVFP4) merged into one safetensors. The video VAE is [Comfy-Org/Wan-2.2](https://huggingface.co/Comfy-Org/Wan-2.2). The audio file is `model.safetensors` from SandAI's `stable-audio-open-1.0/` folder, renamed. Code and the original checkpoints: [SandAI-org/MAGI-2-preview](https://github.com/SandAI-org/MAGI-2-preview).

Stock `CLIPLoader` does not work: MAGI reads hidden state `[-3]`, not a CLIP embedding. After encoding, run **ND MAGI-2 Unload Text Encoder**.

### Text encoder and audio VAE

RTX 40 has no FP4 tensor cores, so the pack dequantizes one text-encoder matrix to bf16 for the multiply. The packed file stays in RAM. Tokenizer and `config.json` are already in `assets/qwen35/` (Apache-2.0). `tools/merge_qwen_nvfp4_gui.py` only matters if you want to rebuild that file from the berkerdooo shards.

In **ND MAGI-2 Text Encode**, pick `qwen3.5-27b-magi2-preview-nvfp4.safetensors`. The list reads `models/text_encoders` and `models/clip`.

**ND MAGI-2 Audio Decode** lists `models/vae`. Pick `stable-audio-open-1_magi2-preview_audio_vae.safetensors`. The node checks the keys, so another name is fine. Any other safetensors in that list is rejected as soon as it is opened. Video decode uses `wan2.2_vae.safetensors`.

The native **ND MAGI-2 Load** node uses the same two lists. It still wants `ckpt_root` for `vae/` and `turbo_vae/`.

The NVFP4 embedding is close to bf16, not bit-exact. The calibration was short news text, and Ada does not apply the activation `input_scale`.

## Nodes

Menu `MAGI-2/model`, unless noted.

| Node | Role |
| --- | --- |
| Load Diffusion Model | Stock Comfy node. The pack registers the MAGI-2 type. |
| ND Empty MAGI-2 Latent (seconds) | Length, 1 to 10 seconds, step 0.5. Also outputs `fps` 12.5. |
| ND MAGI-2 Text Encode | Prompt. Not CLIPLoader. |
| ND MAGI-2 Unload Text Encoder | Free the text encoder after the encode. |
| ND MAGI-2 Guider (video/audio CFG, rescale) | Video CFG, audio CFG, rescale. |
| ND MAGI-2 Sigmas | Sigma schedule. `Shift` is the schedule shift. |
| ND MAGI-2 Sampler (UniPC) | Sampler. |
| ND MAGI-2 Aspect Size | Aspect, then matching preview and refiner sizes. Four ints. |
| ND MAGI-2 Refiner Size | The same pairs as a single preset, or `from width and height`. |
| ND MAGI-2 Refiner Latent | Builds the refiner latent from the preview latent. |
| ND MAGI-2 Unload Model | Frees the refiner from VRAM, shared GPU memory and RAM. `free_ram` also unmaps the preview weights (~67 GB). Put it after the refiner sampler. |
| ND MAGI-2 VRAM | Chunk sizes. `auto` if you skip the node. |
| ND MAGI-2 Step Cache | Skip quiet steps. Off when `reuse_threshold` is 0. |
| ND MAGI-2 Audio Decode | Stable Audio Open decode. |
| ND MAGI-2 Load / Generate / Unload (native) | Menu `MAGI-2`. One-node pipeline. One GPU. |

Example graphs are in `workflows/`.

Wire `preview_width` / `preview_height` to the empty latent and the text encoder. Wire `refiner_width` / `refiner_height` to **ND MAGI-2 Refiner Latent**. Feed the refiner the preview latent, not a VAEEncode of a saved mp4. A 25 or 30 fps file recounts pixel frames, so 5 seconds can become a 10 second budget.

## Resolution

Each side is scaled on its own. A multiple of 112 uses ×15/7. A multiple of 128 uses ×17/8. If a side is on both grids, the long side takes ×15/7 and the short side takes ×17/8. That is the released pair: 896×512 → 1920×1088, and the portrait 512×896 → 1088×1920. A square uses one factor on both axes (×17/8 when both exist), so 512×512 → 1088×1088. Multiplying the preview by 2 or 3 smears.

720×1280 and exact 1280×720 are not on this grid. The model's "16:9" preview is 896×512 (1.75); the refiner is 1920×1088 (about 1.765). 896×384 becomes 1920×816, about 0.8% wider than 7:3.

**ND MAGI-2 Aspect Size** lists the aspect first, grouped landscape, then portrait, then square: `16:9 (landscape)`, `9:16 (portrait)`, `1:1 (square)`, and the other ratios the same way. Those words are only on the aspect widget. Preview and refiner lines stay `9:16 | 384×672`. The two lines are the same step. A mismatched pair errors before sampling. Steps whose refiner is larger than 1088×1920 (100% of that frame) are not in this node. The closest 9:16 step to 720p is 384×672 → 816×1440. Lighter is 256×448 → 544×960.

On a GPU, the only pair confirmed not to smear is 512×896 → 1088×1920. Same-factor pairs use the trained scale on each axis, but they have not each been confirmed with a separate run.

## 16 GB behavior

- After the first step the NVFP4 stack sits in RAM. That is the stream, not a leak.
- VRAM holds one layer, its dequant (one expert head on 16 GB, the whole layer on 24 GB), and activations.
- A layer is copied to the GPU, run, and returned to the same CPU storage. `module.to()` replaces the storage, so the copy-back has to write the live tensor. Forty leftover copies fill 16 GB and spill into shared memory before step 1.
- The refiner (about 13 GB, not NVFP4) streams the same way on cards up to 20 GB. Above that it stays resident. ComfyUI may still log `full load: True` because the file fits; the pack parks those weights before the step.
- Refiner attention does not build the dense QK matrix. Each query block sees its own key span. The first refiner step can sit at 0% for a while. That is the first window, not a hang. `cfg` above 1 doubles every step.
- On a long clip (around 180k tokens and up, a typical 5 second 1088×1920), projections that do not fit are staged through RAM. Up to about 10 seconds at 1080p (about 514k tokens) is the range this path is aimed at. Longer can spill into shared memory.
- **ND MAGI-2 VRAM** does not reserve 16 GB. `verbose` on VRAM, Step Cache, the text encoder, and the guider is off by default.

| Card | MoE | Attention splits after |
| --- | --- | --- |
| 8 GB | one head | 8192 tokens |
| 11–12 GB | one head | 12288 tokens |
| 16 GB | one head | 16384 tokens |
| 24 GB and up | whole layer (about 6 GB) | 32768 / 65536 / 131072 |

The weights are still about 67 GB, so 24 GB and 32 GB cards stream one layer too. The extra VRAM is the full-layer dequant and fused attention. 8–12 GB can still fail a long 864×480: one layer plus activations is larger than the card.

**ND MAGI-2 Step Cache** sits after the loader and before the guider. The fraction is of this run's steps, not of the noise. 0.15 of 50 steps starts skipping near step 8. A skipped step copies no layer to the GPU. `reuse_threshold` 0 disables it, 0.4 is the middle. If the log says `change ... >=` and nothing is skipped, raise it. The first 15% and the last 5% of steps are never skipped. CFG above 1 caches both passes. Stock EasyCache does not apply.

`MAGI2_EMPTY_CACHE=1` forces a CUDA cache clear after every layer on any card. By default that clear runs on cards up to 20 GB, and on larger cards only when the profile's occupancy is exceeded.

## Attention

Windows PyTorch is often built without FlashAttention. This pack does not call that kernel. Order:

1. A patch on the model, if you added one: Comfy **Model Attention Backend**, or KJ **Patch Sage Attention**. Connect it after Load Diffusion Model. Optional.
2. Otherwise cuDNN SDPA or mem-efficient SDPA. Both expose log-sum-exp, which the MAGI sink token needs.
3. Otherwise chunked PyTorch attention. Correct, slower.

One log line: `[MAGI-2] attention backend: ...`. If a patch calls flash and throws, the node falls back to step 2.

The refiner uses the same patch for a block window (about 16k keys). The node has to be on the **refiner** model, not only the preview. `--use-sage-attention` and `--use-ck-attention` apply without a node. The text tail that sees the whole clip is cut into SDPA pieces, because Kitchen has no log-sum-exp and two pieces cannot be merged without it.

Preview used to drop the patch once a clip passed the profile cap (16384 tokens on 16 GB). It no longer does. On cards up to 20 GB a long preview runs in groups of 4 heads. Sage returns log-sum-exp itself. Kitchen does not, so a fused SDPA log-sum-exp is computed beside it.

## MoE on Ada (4070 Ti SUPER and similar)

The default Triton MoE tile asks for 120 KB of shared memory, a Hopper size. Ada's ceiling is 99 KB, which used to die with `OutOfResources: Required: 122880, Hardware limit: 101376`. sm_89 and other cards with that ceiling get a smaller tile. Log: `[MAGI-2] MoE triton tile ...`. If the first tile still does not fit, the next smaller one is tried.

## Duration and the animated preview

**ND Empty MAGI-2 Latent (seconds)** is 1 to 10 seconds, step 0.5, default 10. Ten seconds is what the model was trained on. Longer than 10 is rejected.

`fps` is always 12.5. That is the playback rate of the decoded frames, not a length control. Ten seconds is 32 latent frames, 125 frames after the Wan VAE, 125 / 12.5 = 10. Leave CreateVideo on that `fps` wire. Forcing 30 plays the same frames in about 4 seconds.

Video Helper Suite animates latent frames. The preview format is `MAGI2Latent`. It was missing from VHS's table, so the strip played at the fallback 8 fps (32 frames in 4 seconds). This pack registers 3.2 fps, so those 32 frames take 10 seconds. The refiner stays `Wan22` at 6 fps (63 frames in about 10 seconds). A non-zero Latent preview rate in VHS settings overrides both.

## Check without generating

The startup log should not contain an import traceback from this pack. If both this pack and `comfyui-magi2-native` are installed, remove the native one and restart.
