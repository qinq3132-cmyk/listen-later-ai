# listen-later-ai

This tool turns a Bilibili video link into playable audio.

- Chinese audio: keeps the original extracted audio.
- English audio: transcribes it, translates it to Chinese, and generates a Chinese MP3.
- Bilibili short links are handled with browser-like headers.
- Whisper model cache is stored under `outputs/hf_cache`.
- If Edge online TTS is blocked, the script falls back to the Windows local Chinese voice `Microsoft Huihui Desktop`.
- High quality China-first mode can use Qwen for translation/rewriting and Doubao/Volcengine for Chinese TTS.

## Install

```powershell
python -m pip install -r requirements.txt
```

The script uses system `ffmpeg` when available. If not, it uses `imageio-ffmpeg`.

## Command Line

```powershell
python bilibili_audio_translate.py "https://www.bilibili.com/video/BVxxxxxx"
```

For Bilibili links that need browser cookies:

```powershell
python bilibili_audio_translate.py "https://www.bilibili.com/video/BVxxxxxx" --cookies-from-browser chrome
```

For a local audio file:

```powershell
python bilibili_audio_translate.py "E:\path\to\audio.mp3"
```

Outputs are saved under `outputs`.

## High Quality China-First Mode

Copy `.env.example` to `.env`, then fill in your own keys:

```text
DASHSCOPE_API_KEY=your-aliyun-bailian-api-key
DASHSCOPE_MODEL=qwen-plus

VOLCENGINE_TTS_API_KEY=your-volcengine-tts-api-key
VOLCENGINE_TTS_CLUSTER=volcano_tts
VOLCENGINE_TTS_VOICE_TYPE=zh_female_vv_uranus_bigtts

TRANSLATION_ENGINE=qwen
TTS_ENGINE=doubao
TRANSLATION_STYLE=podcast
```

Then run:

```powershell
python bilibili_audio_translate.py "https://www.bilibili.com/video/BVxxxxxx" --translation-engine qwen --tts-engine doubao
```

Optional settings:

```text
VOLCENGINE_TTS_SPEED=0.85
VOLCENGINE_TTS_VOLUME=1.0
VOLCENGINE_TTS_PITCH=1.0
QWEN_TRANSLATE_WORKERS=2
VOLCENGINE_TTS_WORKERS=3
TTS_CLEAN_LEVEL=standard
CONTENT_MODE=narration
VOLCENGINE_TTS_DIALOGUE_VOICE_TYPE=zh_male_yangguangqingnian_mars_bigtts
LISTEN_LATER_ADD_TOKEN=your-phone-shortcut-token

WHISPER_MODEL_SIZE=medium
WHISPER_DEVICE=cuda
WHISPER_COMPUTE_TYPE=float16
```

Behavior:

- Whisper uses `medium + cuda + float16` by default when these settings are present, which is recommended for an NVIDIA GPU.
- On Windows, the app auto-adds CUDA/cuDNN DLL folders from existing conda Torch environments when CTranslate2 cannot find `cublas64_12.dll`.
- Qwen translates the English transcript into a natural Chinese podcast-style script.
- Doubao/Volcengine TTS generates the Chinese MP3.
- `VOLCENGINE_TTS_SPEED` uses an intuitive ratio: `1.0` is normal, `0.85` is slower, and `1.15` is faster.
- `TTS_CLEAN_LEVEL` defaults to `standard`; the web app can choose `strong` for heavier filler-word cleanup.
- `CONTENT_MODE=narration` keeps the default single-speaker readout; the web app can choose `dialogue` to rewrite into a two-host podcast conversation.
- Finished web jobs can preview/edit the Chinese script and resynthesize audio without rerunning download, Whisper, or Qwen.
- New Volcengine TTS API access uses `VOLCENGINE_TTS_API_KEY`; old AppID access uses `VOLCENGINE_TTS_APPID` and `VOLCENGINE_TTS_TOKEN`.
- If Qwen or Doubao fails, the script falls back to the older Google Translate / Edge TTS path.
- `.env` is ignored by git and should not be shared.
- `TRANSLATION_STYLE` supports `podcast`, `faithful`, `summary`, and `tech`.
- Copy `glossary.example.txt` to `glossary.txt` if you want Qwen to follow project-specific terms.
- If `LISTEN_LATER_ADD_TOKEN` is set, phone submissions must use `/add?token=...&url=...`.

## Web App

Start the local web service:

```powershell
python web_app.py
```

Then open:

```text
http://127.0.0.1:7860
```

For phone access, keep the phone and computer on the same Wi-Fi. The terminal will print a LAN address like:

```text
http://192.168.x.x:7860
```

Open that address on your phone, paste a Bilibili link, and wait for the generated audio.

## Notes

- The first run may be slow because Whisper downloads the model.
- A long video can take several minutes to transcribe and synthesize.
- For a real "share from phone and auto-generate" workflow, the next step is to wrap this service as a bot or cloud service with a public HTTPS endpoint.
