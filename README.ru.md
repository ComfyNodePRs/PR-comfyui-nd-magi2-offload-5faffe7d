# comfyui-nd-magi2-offload

[English](README.md)

Ноды ComfyUI для **MAGI-2 Preview**. На GPU в один момент лежит один слой трансформера, остальное в оперативной памяти. Цель — карта около 16 ГБ и много RAM, а не 96 ГБ, которые ждёт исходный native-пак.

Это MAGI-2 Preview (около 114 млрд параметров всего, около 6 млрд активных). Это не поздний флагман MAGI-2: его весов здесь нет.

Не ставь этот пак рядом с [comfyui-magi2-native](https://github.com/Colnb83/comfyui-magi2-native). Оба регистрируют один и тот же тип модели.

## Лицензия

Apache-2.0. Текст: [LICENSE](LICENSE). Кто что написал: [NOTICE](NOTICE).

Инференс в `vendor/magi2/` — из [SandAI-org/MAGI-2-preview](https://github.com/SandAI-org/MAGI-2-preview). Обвязка ComfyUI — адаптация [Colnb83/comfyui-magi2-native](https://github.com/Colnb83/comfyui-magi2-native). Оба репозитория Apache-2.0. MMGP внутрь не вшит. Этот репозиторий не связан с SandAI.

Весов в git нет. Набор под ComfyUI: [NeuralDreamer/MAGI-2-Preview-NVFP4-Comfy](https://huggingface.co/NeuralDreamer/MAGI-2-Preview-NVFP4-Comfy). Превью, рефайнер, Wan 2.2 VAE и текстовый энкодер Qwen в том репозитории — Apache-2.0. Аудио-VAE нет: он остаётся под [Stability AI Community License](https://huggingface.co/stabilityai/stable-audio-open-1.0/blob/main/LICENSE.md).

## Что нужно

- ComfyUI, Python 3.10+
- NVIDIA. 16 ГБ — тот режим, под который пак настроен. До 20 ГБ включительно слой идёт кусками. На большей карте слой целиком на GPU.
- RAM класса 128 ГБ. После первого шага стек превью занимает десятки гигабайт и сидит в памяти.
- Windows: пакет `triton-windows` (импорт всё равно `import triton`). В сборках ComfyUI под Windows он обычно уже стоит. Linux: обычный `triton>=3.5`.

## Установка

```text
ComfyUI/custom_nodes/comfyui-nd-magi2-offload
```

В том Python, которым запущен ComfyUI:

```bash
pip install -r requirements.txt
```

На Windows эта строка ставит `triton-windows`, а не пакет `triton` с PyPI. У официального triton нет колёс под Windows, поэтому голая строка `triton>=3.5` падает с `from versions: none`. Уже стоящий `triton-windows` версии 3.5 и новее pip не трогает.

Перезапусти ComfyUI. При загрузке модели должна быть строка:

```text
[MAGI-2 offload] keeping the denoiser on CPU
```

Чтобы вернуть режим «вся модель на GPU» (нужно около 80 ГБ и больше):

```bat
set MAGI2_LAYER_OFFLOAD=0
```

На Linux: `export MAGI2_LAYER_OFFLOAD=0`.

## Веса

Качай раскладку ComfyUI из [NeuralDreamer/MAGI-2-Preview-NVFP4-Comfy](https://huggingface.co/NeuralDreamer/MAGI-2-Preview-NVFP4-Comfy):

```bash
hf download NeuralDreamer/MAGI-2-Preview-NVFP4-Comfy --local-dir magi2-dl
```

Скопируй `magi2-dl/comfyui/diffusion_models`, `text_encoders` и `vae` в `ComfyUI/models/` под теми же именами.

| Файл | Куда |
| --- | --- |
| `magi2_preview_nvfp4_comfy.safetensors` | `models/diffusion_models/` |
| `magi2_refiner.safetensors` | `models/diffusion_models/` |
| `qwen3.5-27b-magi2-preview-nvfp4.safetensors` | `models/text_encoders/` |
| `wan2.2_vae.safetensors` | `models/vae/` |
| `stable-audio-open-1_magi2-preview_audio_vae.safetensors` | `models/vae/` |

Это переупаковка, не новая модель. Превью и рефайнер взяты из [colinb83/MAGI-2-preview-NVFP4](https://huggingface.co/colinb83/MAGI-2-preview-NVFP4), квантизация весов [sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview). Текстовый энкодер — [berkerdooo/Qwen3.5-27B-NVFP4](https://huggingface.co/berkerdooo/Qwen3.5-27B-NVFP4), шарды склеены в один safetensors. Видео-VAE — [Comfy-Org/Wan-2.2](https://huggingface.co/Comfy-Org/Wan-2.2). Аудиофайл — `model.safetensors` из папки `stable-audio-open-1.0` у SandAI, только переименован. Код и оригинальные чекпоинты: [SandAI-org/MAGI-2-preview](https://github.com/SandAI-org/MAGI-2-preview).

Сток `CLIPLoader` не подходит: MAGI берёт скрытое состояние слоя `[-3]`, не CLIP-эмбеддинг. После энкода поставь **ND MAGI-2 Unload Text Encoder**.

### Текстовый энкодер и аудио-VAE

На RTX 40 нет ядер FP4, поэтому пак распаковывает одну матрицу текстового энкодера в bf16 на время умножения. Упакованный файл остаётся в RAM. Токенайзер и `config.json` уже лежат в `assets/qwen35/` (Apache-2.0). `tools/merge_qwen_nvfp4_gui.py` нужен только если хочешь заново собрать файл из шардов berkerdooo.

В **ND MAGI-2 Text Encode** выбери `qwen3.5-27b-magi2-preview-nvfp4.safetensors`. Список смотрит `models/text_encoders` и `models/clip`.

**ND MAGI-2 Audio Decode** берёт список из `models/vae`. Выбери `stable-audio-open-1_magi2-preview_audio_vae.safetensors`. Нода проверяет ключи, так что другое имя тоже подойдёт. Чужой safetensors из списка откроется и сразу будет отвергнут. Видео декодирует `wan2.2_vae.safetensors`.

Нативная нода **ND MAGI-2 Load** использует те же два списка. `ckpt_root` ей всё ещё нужен для `vae/` и `turbo_vae/`.

Эмбеддинг NVFP4 близок к bf16, но не бит-в-бит. Калибровали на коротких новостях, а статическая квантизация активаций (`input_scale`) на Ada не считается.

## Ноды

Меню `MAGI-2/model`, если не сказано иначе.

| Нода | Зачем |
| --- | --- |
| Load Diffusion Model | Сток ComfyUI. Пак регистрирует тип MAGI-2. |
| ND Empty MAGI-2 Latent (seconds) | Длина от 1 до 10 секунд, шаг 0.5. Ещё выход `fps` 12.5. |
| ND MAGI-2 Text Encode | Промпт. Не CLIPLoader. |
| ND MAGI-2 Unload Text Encoder | Выгрузить текстовый энкодер после энкода. |
| ND MAGI-2 Guider (video/audio CFG, rescale) | Video CFG, audio CFG, rescale. |
| ND MAGI-2 Sigmas | Расписание сигм. `Shift` сдвигает его. |
| ND MAGI-2 Sampler (UniPC) | Сэмплер. |
| ND MAGI-2 Aspect Size | Соотношение, затем парные размеры превью и рефайна. Четыре int. |
| ND MAGI-2 Refiner Size | Те же пары одним пресетом или `from width and height`. |
| ND MAGI-2 Refiner Latent | Латент рефайнера из латента превью. |
| ND MAGI-2 Unload Model | Снимает рефайнер с VRAM, shared-памяти GPU и RAM. `free_ram` ещё отцепляет веса превью (~67 ГБ). Ставь после сэмплера рефайнера. |
| ND MAGI-2 VRAM | Размер чанков. Без ноды работает `auto`. |
| ND MAGI-2 Step Cache | Пропуск тихих шагов. Выключен при `reuse_threshold` 0. |
| ND MAGI-2 Audio Decode | Декод Stable Audio Open. |
| ND MAGI-2 Load / Generate / Unload (native) | Меню `MAGI-2`. Пайплайн одной нодой. Одна GPU. |

Примеры графов лежат в `workflows/`.

`preview_width` / `preview_height` идут в пустой латент и в текстовый энкодер. `refiner_width` / `refiner_height` — в **ND MAGI-2 Refiner Latent**. В рефайнер подавай латент превью, не VAEEncode сохранённого mp4. Файл в 25 или 30 fps заново считает пиксельные кадры, и 5 секунд становятся бюджетом 10 секунд.

## Разрешение

Каждая сторона считается отдельно. Кратная 112 идёт ×15/7, кратная 128 — ×17/8. Если сторона в обеих сетках, длинная берёт ×15/7, короткая ×17/8. Так устроен релиз: 896×512 → 1920×1088 и портрет 512×896 → 1088×1920. Квадрат берёт один множитель на обе стороны (если доступны оба — ×17/8), поэтому 512×512 → 1088×1088. Умножение превью на 2 или на 3 размазывает картинку.

720×1280 и точные 1280×720 на этой сетке нет. «16:9» у модели — это 896×512 (1.75), рефайнер 1920×1088 (около 1.765). 896×384 нода отдаёт 1920×816, примерно на 0.8% шире, чем 7:3.

**ND MAGI-2 Aspect Size** сначала спрашивает соотношение. Сверху landscape, потом portrait, внизу square: `16:9 (landscape)`, `9:16 (portrait)`, `1:1 (square)` и остальные так же. Эти слова только у aspect. Строки preview и refiner остаются `9:16 | 384×672`. Это одна и та же ступень. Чужая пара — ошибка ещё до сэмплинга. Ступеней, у которых рефайнер больше 1088×1920 (100% этого кадра), в этой ноде нет. Ближний 9:16 к 720p — 384×672 → 816×1440. Легче — 256×448 → 544×960.

На GPU без разъезда проверялась только пара 512×896 → 1088×1920. Пары с одним множителем на обе оси сидят на той же обученной шкале по каждой стороне, но отдельным прогоном подтверждены не все.

## Поведение на 16 ГБ

- После первого шага NVFP4-стек сидит в RAM. Это стриминг, не утечка.
- В VRAM в один момент: один слой, его деквант (на 16 ГБ одна голова эксперта, на 24 ГБ весь слой) и активации.
- Слой копируется на GPU, считается и возвращается в то же CPU-хранилище. `module.to()` подменяет буфер, поэтому возврат пишет в живой тензор. Сорок брошенных копий забивают 16 ГБ и уезжают в shared ещё до первого шага.
- Рефайнер (около 13 ГБ, не NVFP4) на картах до 20 ГБ стримится так же. Выше — остаётся на карте. ComfyUI может написать `full load: True`, потому что файл влезает; пак перед шагом всё равно убирает эти веса в RAM.
- Внимание рефайнера не строит плотную матрицу QK. Каждый блок запроса видит свой диапазон ключей. Первый шаг может постоять на 0%. Это первое окно, не зависание. `cfg` больше 1 удваивает каждый шаг.
- На длинном клипе (от примерно 180 тысяч токенов, типичные 5 секунд 1088×1920) проекции, которые не влезают, идут через RAM. Ориентир — до 10 секунд 1080p (около 514 тысяч токенов). Ещё длиннее может уехать в shared.
- **ND MAGI-2 VRAM** не резервирует 16 ГБ. `verbose` на VRAM, Step Cache, текстовом энкодере и гуидере по умолчанию выключен.

| Карта | MoE | Attention режется после |
| --- | --- | --- |
| 8 ГБ | одна голова | 8192 токенов |
| 11–12 ГБ | одна голова | 12288 токенов |
| 16 ГБ | одна голова | 16384 токенов |
| 24 ГБ и больше | весь слой (около 6 ГБ) | 32768 / 65536 / 131072 |

Веса всё равно около 67 ГБ, поэтому и на 24, и на 32 ГБ слой стримится по одному. Лишняя память уходит на целый деквант и на fused attention. На 8–12 ГБ длинный 864×480 всё ещё может не влезть: один слой с активациями больше карты.

**ND MAGI-2 Step Cache** стоит после загрузчика и до гуидера. Доля — от шагов этого запуска, не от шума. 0.15 при 50 шагах начинает пропускать около 8-го шага. Пропущенный шаг не копирует слой на GPU. `reuse_threshold` 0 выключает кэш, 0.4 — середина. Если в логе `change ... >=` и пропусков нет, подними порог. Первые 15% и последние 5% шагов не пропускаются. При CFG больше 1 кэшируются оба прохода. Стоковый EasyCache на эту модель не действует.

`MAGI2_EMPTY_CACHE=1` заставляет сбрасывать кэш CUDA после каждого слоя на любой карте. По умолчанию сброс идёт на картах до 20 ГБ, а на больших — только когда занятость выше доли профиля.

## Attention

Windows-сборка PyTorch часто без FlashAttention. Этот пак то ядро не вызывает. Порядок такой:

1. Патч на модели, если он стоит: Comfy **Model Attention Backend** или KJ **Patch Sage Attention**. Подключай после Load Diffusion Model. Не обязателен.
2. Иначе cuDNN SDPA или mem-efficient SDPA. У обоих есть log-sum-exp, он нужен sink-токену MAGI.
3. Иначе чанковый attention на обычном PyTorch. Правильно, но медленнее.

В логе один раз: `[MAGI-2] attention backend: ...`. Если патч сам зовёт flash и падает, нода откатывается на пункт 2.

Рефайнер гоняет в тот же патч окно блока (около 16 тысяч ключей). Нода должна стоять на **модели рефайнера**, не только на превью. `--use-sage-attention` и `--use-ck-attention` подхватываются и без ноды. Хвост текста, который смотрит на весь ролик, режется на куски SDPA: у Kitchen нет log-sum-exp, склеить два куска без него нельзя.

Раньше превью сбрасывало патч, как только клип длиннее порога профиля (на 16 ГБ это 16384 токена). Теперь нет. На картах до 20 ГБ длинное превью идёт группами по 4 головы. Sage отдаёт log-sum-exp сам. Kitchen — нет, поэтому рядом считается fused SDPA log-sum-exp.

## MoE на Ada (4070 Ti SUPER и похожие)

Triton-ядро экспертов по умолчанию просит 120 КБ shared memory, это тайл Hopper. У Ada потолок 99 КБ, и раньше запуск падал с `OutOfResources: Required: 122880, Hardware limit: 101376`. На sm_89 и других картах с тем же потолком тайл меньше. В логе: `[MAGI-2] MoE triton tile ...`. Если первый тайл всё же не влезет, берётся следующий, более мелкий.

## Длительность и анимированное превью

**ND Empty MAGI-2 Latent (seconds)** — от 1 до 10 секунд, шаг 0.5, по умолчанию 10. Десять секунд — длина, на которой модель учили. Дольше 10 нельзя.

`fps` всегда 12.5. Это скорость проигрывания декодированных кадров, а не ручка длины. На 10 секундах латент видео — 32 кадра, после Wan VAE получается 125 кадров, 125 / 12.5 = 10 секунд. В CreateVideo оставь провод от этого `fps`. Если подставить 30, те же кадры сожмутся примерно до 4 секунд.

Video Helper Suite крутит латентные кадры. Формат превью называется `MAGI2Latent`. Его не было в таблице VHS, и полоска шла на запасных 8 fps: 32 кадра за 4 секунды. Пак регистрирует 3.2 fps, те же 32 кадра за 10 секунд. Рефайн остаётся `Wan22` на 6 fps (63 кадра за примерно 10 секунд). Если в настройках VHS свой Latent preview rate не 0, он перекрывает оба этапа.

## Проверка без генерации

В логе старта не должно быть traceback импорта этого пака. Если стоят и этот пак, и `comfyui-magi2-native` — убери native и перезапусти.
