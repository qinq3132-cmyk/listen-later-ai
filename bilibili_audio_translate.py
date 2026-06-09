from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from deep_translator import GoogleTranslator
from edge_tts import Communicate
from faster_whisper import WhisperModel
from imageio_ffmpeg import get_ffmpeg_exe
from yt_dlp import YoutubeDL


CHINESE_LANGS = {"zh", "zh-cn", "zh-tw", "yue"}
ENGLISH_LANGS = {"en"}
DEFAULT_PROXY = "http://127.0.0.1:7897"
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
VOLCENGINE_TTS_ENDPOINT = "https://openspeech.bytedance.com/api/v1/tts"
VOLCENGINE_TTS_V3_ENDPOINT = "https://openspeech.bytedance.com/api/v3/tts/unidirectional"
ENV_FILE = Path(".env")
ProgressCallback = Callable[[str, str, int], None]
DLL_DIRECTORY_HANDLES: list[object] = []


@dataclass
class Transcript:
    language: str
    text: str


@dataclass
class ProcessResult:
    source_audio: Path
    transcript_path: Path
    translated_path: Path | None
    output_audio: Path
    language: str


def find_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    return get_ffmpeg_exe()


def local_proxy_available(proxy_url: str = DEFAULT_PROXY) -> bool:
    if not proxy_url.startswith("http://127.0.0.1:"):
        return False
    try:
        port = int(proxy_url.rsplit(":", 1)[1])
    except ValueError:
        return False
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            return True
    except OSError:
        return False


def resolve_proxy(proxy: str | None) -> str | None:
    if proxy:
        return proxy
    env_proxy = os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY")
    if env_proxy:
        return env_proxy
    if local_proxy_available():
        return DEFAULT_PROXY
    return None


def load_env_file(path: Path = ENV_FILE) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def configure_runtime(output_dir: Path, proxy: str | None) -> None:
    load_env_file()
    os.environ.setdefault("HF_HOME", str((output_dir / "hf_cache").resolve()))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    configure_cuda_dll_paths()
    if proxy:
        os.environ.setdefault("HTTPS_PROXY", proxy)
        os.environ.setdefault("HTTP_PROXY", proxy)


def candidate_cuda_dll_dirs() -> list[Path]:
    configured = os.getenv("CUDA_DLL_DIRS", "").strip()
    candidates: list[Path] = []
    if configured:
        candidates.extend(Path(item.strip()) for item in configured.split(";") if item.strip())

    roots = [
        Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib",
        Path(sys.prefix) / "Library" / "bin",
        Path("E:/anaconda/envs/dtm_rtx5060ti/Lib/site-packages/torch/lib"),
        Path("E:/anaconda/envs/rtx5070_env/Lib/site-packages/torch/lib"),
        Path("E:/anaconda/envs/titans_5060ti/Lib/site-packages/torch/lib"),
        Path("E:/anaconda/envs/paperdaily/Lib/site-packages/torch/lib"),
    ]
    candidates.extend(roots)

    seen: set[str] = set()
    unique: list[Path] = []
    for path in candidates:
        resolved = str(path)
        if resolved.lower() in seen:
            continue
        seen.add(resolved.lower())
        unique.append(path)
    return unique


def configure_cuda_dll_paths() -> None:
    if sys.platform != "win32":
        return
    for path in candidate_cuda_dll_dirs():
        if not path.exists():
            continue
        has_cublas = (path / "cublas64_12.dll").exists()
        has_cudnn = any(path.glob("cudnn*_9.dll"))
        if not has_cublas and not has_cudnn:
            continue
        path_s = str(path.resolve())
        if path_s not in os.environ.get("PATH", ""):
            os.environ["PATH"] = path_s + os.pathsep + os.environ.get("PATH", "")
        try:
            DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(path_s))
        except (FileNotFoundError, OSError):
            pass


def env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def doubao_speech_rate_from_ratio(speed_ratio: float) -> int:
    """Map intuitive ratio settings to Volcengine v3 speech_rate offsets."""
    return max(-50, min(100, int(round((speed_ratio - 1.0) * 100))))


def current_tts_config(voice: str) -> dict[str, str | float | int]:
    speed = env_float("VOLCENGINE_TTS_SPEED", 1.0)
    return {
        "engine": os.getenv("TTS_ENGINE", "auto"),
        "voice": os.getenv("VOLCENGINE_TTS_VOICE_TYPE", voice),
        "dialogue_voice": os.getenv("VOLCENGINE_TTS_DIALOGUE_VOICE_TYPE", "zh_male_yangguangqingnian_mars_bigtts"),
        "speed_ratio": speed,
        "doubao_v3_speech_rate": doubao_speech_rate_from_ratio(speed),
        "sample_rate": int(env_float("VOLCENGINE_TTS_SAMPLE_RATE", 24000)),
        "clean_level": os.getenv("TTS_CLEAN_LEVEL", "standard").strip().lower() or "standard",
        "content_mode": os.getenv("CONTENT_MODE", "narration").strip().lower() or "narration",
        "podcast_style": os.getenv("PODCAST_STYLE", "explainer").strip().lower() or "explainer",
        "podcast_length": os.getenv("PODCAST_LENGTH", "standard").strip().lower() or "standard",
    }


def current_script_config() -> dict[str, str]:
    return {
        "translation_engine": os.getenv("TRANSLATION_ENGINE", "auto"),
        "translation_style": os.getenv("TRANSLATION_STYLE", "podcast"),
        "content_mode": os.getenv("CONTENT_MODE", "narration").strip().lower() or "narration",
        "podcast_style": os.getenv("PODCAST_STYLE", "explainer").strip().lower() or "explainer",
        "podcast_length": os.getenv("PODCAST_LENGTH", "standard").strip().lower() or "standard",
        "dashscope_model": os.getenv("DASHSCOPE_MODEL", "qwen-plus"),
    }


def cache_matches(config_path: Path, expected: dict[str, str | float | int]) -> bool:
    if not config_path.exists():
        return False
    try:
        return json.loads(config_path.read_text(encoding="utf-8")) == expected
    except (json.JSONDecodeError, OSError):
        return False


def tts_cache_matches(config_path: Path, expected: dict[str, str | float | int]) -> bool:
    return cache_matches(config_path, expected)


def stable_id(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]


def safe_stem(value: str) -> str:
    stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)
    return stem.strip("_")[:80] or "audio"


def cache_index_path(output_dir: Path) -> Path:
    return output_dir / "download_cache.json"


def load_download_cache(output_dir: Path) -> dict[str, str]:
    path = cache_index_path(output_dir)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def save_download_cache(output_dir: Path, cache: dict[str, str]) -> None:
    path = cache_index_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def existing_original_audio(job_dir: Path) -> Path | None:
    if not job_dir.exists():
        return None
    candidates = [
        path
        for path in job_dir.glob("*.mp3")
        if path.name != "translated_zh.mp3" and path.stat().st_size > 0
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def valid_cached_audio(path_value: str) -> Path | None:
    path = Path(path_value)
    if path.exists() and path.suffix.lower() == ".mp3" and path.stat().st_size > 0:
        return path
    return None


def run_ffmpeg_to_mp3(source: Path, target: Path) -> Path:
    ffmpeg = find_ffmpeg()
    target.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(source),
        "-vn",
        "-acodec",
        "libmp3lame",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-b:a",
        "192k",
        str(target),
    ]
    subprocess.run(cmd, check=True)
    return target


def download_audio(
    url: str,
    output_dir: Path,
    cookies_from_browser: str | None,
    proxy: str | None,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    ffmpeg = find_ffmpeg()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(output_dir / "%(title).80s_%(id)s.%(ext)s")

    def progress_hook(data: dict) -> None:
        if not progress_callback:
            return
        status = data.get("status")
        if status == "downloading":
            total = data.get("total_bytes") or data.get("total_bytes_estimate") or 0
            downloaded = data.get("downloaded_bytes") or 0
            if total:
                percent = min(24, 5 + int(downloaded / total * 19))
                progress_callback("downloading", "Downloading audio", percent)
            else:
                progress_callback("downloading", "Downloading audio", 10)
        elif status == "finished":
            progress_callback("extracting", "Extracting audio", 24)

    ydl_opts: dict = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": False,
        "ffmpeg_location": ffmpeg,
        "http_headers": {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/125.0.0.0 Safari/537.36"
            ),
            "Referer": "https://www.bilibili.com/",
        },
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        "progress_hooks": [progress_hook],
    }
    if proxy:
        ydl_opts["proxy"] = proxy
    if cookies_from_browser:
        ydl_opts["cookiesfrombrowser"] = (cookies_from_browser,)

    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        prepared = Path(ydl.prepare_filename(info))
        return prepared.with_suffix(".mp3")


def prepare_audio(
    input_value: str,
    output_dir: Path,
    cookies_from_browser: str | None,
    proxy: str | None,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    source = Path(input_value)
    if source.exists():
        if source.suffix.lower() == ".mp3":
            if progress_callback:
                progress_callback("audio-ready", "Using local MP3", 25)
            return source
        if progress_callback:
            progress_callback("extracting", "Converting local audio to MP3", 10)
        return run_ffmpeg_to_mp3(source, output_dir / f"original_{safe_stem(source.stem)}.mp3")

    return download_audio(input_value, output_dir, cookies_from_browser, proxy, progress_callback)


def transcribe(
    audio_path: Path,
    model_size: str,
    device: str,
    compute_type: str,
    progress_callback: ProgressCallback | None = None,
) -> Transcript:
    if progress_callback:
        progress_callback("transcribing", "Loading Whisper model", 26)
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    if progress_callback:
        progress_callback("transcribing", "Transcribing audio", 30)
    segments, info = model.transcribe(
        str(audio_path),
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    duration = max(float(getattr(info, "duration", 0.0) or 0.0), 1.0)
    text_parts: list[str] = []
    last_percent = 30
    for segment in segments:
        segment_text = segment.text.strip()
        if segment_text:
            text_parts.append(segment_text)
        percent = min(70, 30 + int((float(segment.end) / duration) * 40))
        if progress_callback and percent > last_percent:
            last_percent = percent
            progress_callback("transcribing", f"Transcribing audio: {percent}%", percent)
    text = "\n".join(text_parts)
    return Transcript(language=info.language.lower(), text=text.strip())


def transcribe_with_fallback(
    audio_path: Path,
    model_size: str,
    device: str,
    compute_type: str,
    progress_callback: ProgressCallback | None = None,
) -> Transcript:
    try:
        return transcribe(audio_path, model_size, device, compute_type, progress_callback)
    except Exception as exc:
        message = str(exc)
        cuda_error = "cublas" in message.lower() or "cuda" in message.lower()
        if device.lower() == "cpu" or not cuda_error:
            raise
        print(f"CUDA Whisper failed; falling back to CPU int8: {exc}")
        if progress_callback:
            progress_callback("transcribing", "CUDA unavailable; retrying Whisper on CPU", 30)
        return transcribe(audio_path, model_size, "cpu", "int8", progress_callback)


def chunk_text(text: str, max_chars: int = 1200) -> Iterable[str]:
    paragraphs = [item.strip() for item in text.splitlines() if item.strip()]
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                yield current
                current = ""
            for start in range(0, len(paragraph), max_chars):
                yield paragraph[start : start + max_chars]
            continue
        candidate = f"{current}\n{paragraph}".strip()
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            yield current
        current = paragraph
    if current:
        yield current


def post_json(url: str, headers: dict[str, str], payload: dict, timeout: int = 120) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request_obj = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request_obj, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def translate_to_chinese(text: str) -> str:
    translator = GoogleTranslator(source="auto", target="zh-CN")
    translated = [translator.translate(chunk) for chunk in chunk_text(text)]
    return "\n".join(item for item in translated if item)


def translate_chunk_with_retry(translator: GoogleTranslator, chunk: str, retries: int = 3) -> str:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return translator.translate(chunk)
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Translation failed after {retries} attempts: {last_error}") from last_error


def translate_to_chinese_with_progress(text: str, progress_callback: ProgressCallback | None) -> str:
    engine = os.getenv("TRANSLATION_ENGINE", "").strip().lower()
    if engine in {"qwen", "dashscope", "aliyun"} or (engine != "google" and os.getenv("DASHSCOPE_API_KEY")):
        try:
            return translate_to_chinese_with_qwen(text, progress_callback)
        except Exception as exc:
            print(f"Qwen translation failed; falling back to Google Translate: {exc}")

    chunks = list(chunk_text(text))
    if not chunks:
        return ""
    translator = GoogleTranslator(source="auto", target="zh-CN")
    translated: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        if progress_callback:
            percent = 70 + int((index - 1) / len(chunks) * 15)
            progress_callback("translating", f"Translating chunk {index}/{len(chunks)}", percent)
        item = translate_chunk_with_retry(translator, chunk)
        if item:
            translated.append(item)
    if progress_callback:
        progress_callback("translating", "Translation complete", 85)
    return "\n".join(translated)


def translate_chunk_with_qwen(chunk: str) -> str:
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is not set.")

    base_url = os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL).rstrip("/")
    model = os.getenv("DASHSCOPE_MODEL", "qwen-plus")
    url = f"{base_url}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.3,
        "messages": [
            {
                "role": "system",
                "content": translation_system_prompt(),
            },
            {"role": "user", "content": chunk},
        ],
    }
    response = post_json(
        url,
        {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        payload,
    )
    try:
        return response["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected Qwen response: {response}") from exc


def translate_to_chinese_with_qwen(text: str, progress_callback: ProgressCallback | None) -> str:
    chunks = list(chunk_text(text, max_chars=int(os.getenv("QWEN_TRANSLATE_CHUNK_CHARS", "5000"))))
    if not chunks:
        return ""
    translated: list[str] = [""] * len(chunks)
    workers = max(1, int(os.getenv("QWEN_TRANSLATE_WORKERS", "2")))
    completed = 0

    def translate_one(index: int, chunk: str) -> tuple[int, str]:
        return index, translate_chunk_with_qwen(chunk)

    with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as pool:
        futures = [pool.submit(translate_one, index, chunk) for index, chunk in enumerate(chunks)]
        for future in as_completed(futures):
            index, item = future.result()
            translated[index] = item
            completed += 1
            if progress_callback:
                percent = 70 + int(completed / len(chunks) * 15)
                progress_callback("translating", f"Qwen rewriting chunk {completed}/{len(chunks)}", percent)
    if progress_callback:
        progress_callback("translating", "Qwen translation complete", 85)
    return "\n\n".join(item for item in translated if item)


def clean_text_for_tts(text: str, level: str | None = None) -> str:
    level = (level or os.getenv("TTS_CLEAN_LEVEL", "standard")).strip().lower()
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"```[\s\S]*?```", lambda match: match.group(0).replace("```", ""), text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", text)
    text = re.sub(r"(\*|_)(.*?)\1", r"\2", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+[.)、]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[#*_>`]+", "", text)
    text = re.sub(r"\[(.*?)\]\((.*?)\)", r"\1", text)
    text = re.sub(r"\b(yes|yeah|yep|ok|okay|um|uh|er|you know|i mean)([\s,.;:!?，。！？、]+(?:yes|yeah|yep|ok|okay|um|uh|er|you know|i mean))+\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(you know|i mean|um|uh|er)\b[\s,.;:!?，。！？、]+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(?:(是的|对|嗯|呃|啊|好|没错)[，,、\s]*){2,}", r"\1，", text)
    text = re.sub(r"(你知道|你懂吧|就是说|怎么说呢|老实说|说实话)[，,、\s]+", "", text)
    if level == "strong":
        text = re.sub(
            r"\b(you know|i mean|kind of|sort of|basically|actually|literally|like|right|so)\b[\s,.;:!?，。！？、]*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"(你知道|你懂吧|就是说|怎么说呢)[，,、\s]+", "", text)
        text = re.sub(r"(然后呢|然后|其实|基本上|大概|有点|某种程度上)[，,、\s]*", "", text)
        text = re.sub(r"([\u4e00-\u9fff]{1,4})[，,、\s]*\1(?=[，。！？、,.!?]|\s|$)", r"\1", text)
    text = re.sub(r"([，。！？、,.!?])\1+", r"\1", text)
    text = re.sub(r"(^|\n)[，,、\s]+", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


async def synthesize_edge_chinese_audio(text: str, target: Path, voice: str) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    communicate = Communicate(text=text, voice=voice)
    await communicate.save(str(target))
    return target


def synthesize_windows_chinese_audio(text_path: Path, target: Path) -> Path:
    if sys.platform != "win32":
        raise RuntimeError("Offline Windows TTS fallback is available only on Windows.")

    wav_path = target.with_suffix(".wav")
    text_path_s = str(text_path.resolve()).replace("'", "''")
    wav_path_s = str(wav_path.resolve()).replace("'", "''")
    command = (
        "Add-Type -AssemblyName System.Speech; "
        f"$text=Get-Content -LiteralPath '{text_path_s}' -Raw -Encoding UTF8; "
        f"$outPath='{wav_path_s}'; "
        "$synth=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$synth.SelectVoice('Microsoft Huihui Desktop'); "
        "$synth.Rate=0; $synth.Volume=100; "
        "$synth.SetOutputToWaveFile($outPath); "
        "$synth.Speak($text); "
        "$synth.SetOutputToNull(); "
        "$synth.Dispose();"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", command], check=True)
    run_ffmpeg_to_mp3(wav_path, target)
    return target


def chunk_text_by_utf8_bytes(text: str, max_bytes: int = 900) -> Iterable[str]:
    current = ""
    for paragraph in [item.strip() for item in text.splitlines() if item.strip()]:
        candidate = f"{current}\n{paragraph}".strip()
        if len(candidate.encode("utf-8")) <= max_bytes:
            current = candidate
            continue
        if current:
            yield current
            current = ""
        piece = ""
        for char in paragraph:
            if len((piece + char).encode("utf-8")) > max_bytes:
                if piece.strip():
                    yield piece.strip()
                piece = char
            else:
                piece += char
        current = piece.strip()
    if current:
        yield current


def extract_audio_bytes_from_volcengine_response(response: dict) -> bytes:
    if response.get("code") not in (None, 0, 3000):
        raise RuntimeError(f"Volcengine TTS failed: {response}")
    data = response.get("data")
    audio_value: str | None = None
    if isinstance(data, str):
        audio_value = data
    elif isinstance(data, dict):
        for key in ("audio", "data"):
            value = data.get(key)
            if isinstance(value, str):
                audio_value = value
                break
    if not audio_value:
        raise RuntimeError(f"Unexpected Volcengine TTS response: {response}")
    return base64.b64decode(audio_value)


def parse_concatenated_json_objects(data: bytes) -> Iterable[dict]:
    text = data.decode("utf-8", errors="replace").strip()
    if "\ndata:" in text or text.startswith("data:"):
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                item = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                yield item
        return
    decoder = json.JSONDecoder()
    index = 0
    while index < len(text):
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text):
            break
        item, end = decoder.raw_decode(text, index)
        if isinstance(item, dict):
            yield item
        index = end


def extract_audio_bytes_from_volcengine_v3(data: bytes) -> bytes:
    pieces: list[bytes] = []
    for item in parse_concatenated_json_objects(data):
        if item.get("code") not in (None, 0, 20000000):
            raise RuntimeError(f"Volcengine TTS v3 failed: {item}")
        for key in ("audio", "data"):
            value = item.get(key)
            if isinstance(value, str):
                pieces.append(base64.b64decode(value))
                break
        result = item.get("result")
        if isinstance(result, dict):
            for key in ("audio", "data", "binary_data_base64"):
                value = result.get(key)
                if isinstance(value, str):
                    pieces.append(base64.b64decode(value))
                    break
        data_obj = item.get("data")
        if isinstance(data_obj, dict):
            for key in ("audio", "data", "binary_data_base64"):
                value = data_obj.get(key)
                if isinstance(value, str):
                    pieces.append(base64.b64decode(value))
                    break
    if not pieces:
        raise RuntimeError(f"Unexpected Volcengine TTS v3 response: {data[:500]!r}")
    return b"".join(pieces)


def synthesize_doubao_v3_audio_chunk(text: str, target: Path, speaker: str) -> Path:
    api_key = os.getenv("VOLCENGINE_TTS_API_KEY")
    if not api_key:
        raise RuntimeError("VOLCENGINE_TTS_API_KEY is required for the new TTS API.")

    request_id = hashlib.sha1(f"{time.time()}:{text}".encode("utf-8")).hexdigest()
    payload = {
        "user": {
            "uid": os.getenv("VOLCENGINE_TTS_UID", "bilibili-audio-local"),
        },
        "req_params": {
            "text": text,
            "speaker": speaker,
            "audio_params": {
                "format": "mp3",
                "sample_rate": int(os.getenv("VOLCENGINE_TTS_SAMPLE_RATE", "24000")),
                "speech_rate": doubao_speech_rate_from_ratio(env_float("VOLCENGINE_TTS_SPEED", 1.0)),
            },
        },
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request_obj = urllib.request.Request(
        os.getenv("VOLCENGINE_TTS_V3_ENDPOINT", VOLCENGINE_TTS_V3_ENDPOINT),
        data=data,
        headers={
            "X-Api-Key": api_key,
            "X-Api-Request-Id": request_id,
            "X-Api-Resource-Id": os.getenv("VOLCENGINE_TTS_RESOURCE_ID", "seed-tts-2.0"),
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request_obj, timeout=120) as response:
            audio_bytes = extract_audio_bytes_from_volcengine_v3(response.read())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from v3 TTS: {body}") from exc
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(audio_bytes)
    return target


def synthesize_doubao_audio_chunk(text: str, target: Path, voice_type: str) -> Path:
    api_key = os.getenv("VOLCENGINE_TTS_API_KEY")
    if api_key:
        return synthesize_doubao_v3_audio_chunk(text, target, voice_type)

    app_id = os.getenv("VOLCENGINE_TTS_APPID")
    token = os.getenv("VOLCENGINE_TTS_TOKEN")
    cluster = os.getenv("VOLCENGINE_TTS_CLUSTER", "volcano_tts")
    if not app_id or not token:
        raise RuntimeError(
            "Set VOLCENGINE_TTS_API_KEY for the new console, or VOLCENGINE_TTS_APPID "
            "and VOLCENGINE_TTS_TOKEN for the old console."
        )

    payload = {
        "user": {
            "uid": os.getenv("VOLCENGINE_TTS_UID", "bilibili-audio-local"),
        },
        "audio": {
            "voice_type": voice_type,
            "encoding": "mp3",
            "speed_ratio": env_float("VOLCENGINE_TTS_SPEED", 1.0),
            "volume_ratio": env_float("VOLCENGINE_TTS_VOLUME", 1.0),
            "pitch_ratio": env_float("VOLCENGINE_TTS_PITCH", 1.0),
        },
        "request": {
            "reqid": hashlib.sha1(f"{time.time()}:{text}".encode("utf-8")).hexdigest(),
            "text": text,
            "operation": "query",
        },
    }
    payload["app"] = {
        "appid": app_id,
        "token": token,
        "cluster": cluster,
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer;{token}",
    }

    response = post_json(
        os.getenv("VOLCENGINE_TTS_ENDPOINT", VOLCENGINE_TTS_ENDPOINT),
        headers,
        payload,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(extract_audio_bytes_from_volcengine_response(response))
    return target


def concat_mp3_files(parts: list[Path], target: Path) -> Path:
    if len(parts) == 1:
        shutil.copyfile(parts[0], target)
        return target
    list_path = target.with_suffix(".concat.txt")
    lines = [f"file '{part.resolve().as_posix()}'" for part in parts]
    list_path.write_text("\n".join(lines), encoding="utf-8")
    subprocess.run(
        [
            find_ffmpeg(),
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-c",
            "copy",
            str(target),
        ],
        check=True,
    )
    return target


def synthesize_doubao_chinese_audio(text: str, target: Path, voice_type: str) -> Path:
    chunks = list(chunk_text_by_utf8_bytes(text, int(os.getenv("VOLCENGINE_TTS_CHUNK_BYTES", "900"))))
    if not chunks:
        raise RuntimeError("Cannot synthesize empty text.")
    parts_dir = target.parent / "tts_parts"
    parts: list[Path] = [parts_dir / f"doubao_{index:04d}.mp3" for index in range(1, len(chunks) + 1)]
    workers = max(1, int(os.getenv("VOLCENGINE_TTS_WORKERS", "3")))

    def synthesize_one(index: int, chunk: str) -> Path:
        part_path = parts_dir / f"doubao_{index:04d}.mp3"
        if part_path.exists() and part_path.stat().st_size > 0:
            return part_path
        synthesize_doubao_audio_chunk(chunk, part_path, voice_type)
        return part_path

    with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as pool:
        futures = [pool.submit(synthesize_one, index, chunk) for index, chunk in enumerate(chunks, start=1)]
        for future in as_completed(futures):
            future.result()
    return concat_mp3_files(parts, target)


def parse_dialogue_lines(text: str) -> list[tuple[str, str]]:
    lines: list[tuple[str, str]] = []
    current_speaker = "A"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = re.match(r"^(主播A|主持人A|A|甲)[:：]\s*(.+)$", line)
        if match:
            current_speaker = "A"
            lines.append((current_speaker, match.group(2).strip()))
            continue
        match = re.match(r"^(主播B|主持人B|B|乙)[:：]\s*(.+)$", line)
        if match:
            current_speaker = "B"
            lines.append((current_speaker, match.group(2).strip()))
            continue
        lines.append((current_speaker, re.sub(r"^(主播A|主持人A|主播B|主持人B|A|B|甲|乙)[:：]\s*", "", line)))
    return [(speaker, content) for speaker, content in lines if content]


def synthesize_doubao_dialogue_audio(text: str, target: Path, primary_voice: str, secondary_voice: str) -> Path:
    lines = parse_dialogue_lines(text)
    if not lines:
        return synthesize_doubao_chinese_audio(text, target, primary_voice)
    parts_dir = target.parent / "dialogue_parts"
    parts: list[Path] = []
    part_index = 1
    for speaker, content in lines:
        voice_type = primary_voice if speaker == "A" else secondary_voice
        for chunk in chunk_text_by_utf8_bytes(content, int(os.getenv("VOLCENGINE_TTS_CHUNK_BYTES", "900"))):
            part_path = parts_dir / f"dialogue_{part_index:04d}_{speaker}.mp3"
            synthesize_doubao_audio_chunk(chunk, part_path, voice_type)
            parts.append(part_path)
            part_index += 1
    return concat_mp3_files(parts, target)


def synthesize_chinese_audio(
    text: str,
    text_path: Path,
    target: Path,
    voice: str,
) -> Path:
    tts_engine = os.getenv("TTS_ENGINE", "").strip().lower()
    has_doubao_key = os.getenv("VOLCENGINE_TTS_API_KEY") or os.getenv("VOLCENGINE_TTS_TOKEN")
    if tts_engine in {"doubao", "volcengine"} or (tts_engine != "edge" and has_doubao_key):
        doubao_voice = os.getenv("VOLCENGINE_TTS_VOICE_TYPE", "BV001_streaming")
        dialogue_voice = os.getenv("VOLCENGINE_TTS_DIALOGUE_VOICE_TYPE", "zh_male_yangguangqingnian_mars_bigtts")
        try:
            if os.getenv("CONTENT_MODE", "narration").strip().lower() == "dialogue":
                return synthesize_doubao_dialogue_audio(text, target, doubao_voice, dialogue_voice)
            return synthesize_doubao_chinese_audio(text, target, doubao_voice)
        except Exception as exc:
            print(f"Doubao TTS failed; falling back to Edge TTS: {exc}")

    try:
        asyncio.run(synthesize_edge_chinese_audio(text, target, voice))
        if target.exists() and target.stat().st_size > 0:
            return target
    except Exception as exc:
        print(f"Online TTS failed; falling back to Windows offline voice: {exc}")

    if target.exists() and target.stat().st_size == 0:
        target.unlink()
    return synthesize_windows_chinese_audio(text_path, target)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_text_if_exists(path: Path) -> str | None:
    if not path.exists() or path.stat().st_size <= 0:
        return None
    return path.read_text(encoding="utf-8").strip()


def read_language(job_dir: Path, translated_path: Path) -> str | None:
    language_text = read_text_if_exists(job_dir / "language.txt")
    if language_text:
        return language_text.splitlines()[0].strip().lower()
    if translated_path.exists():
        return "en"
    return None


def load_glossary() -> str:
    glossary_path = Path(os.getenv("TRANSLATION_GLOSSARY_PATH", "glossary.txt"))
    text = read_text_if_exists(glossary_path)
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
    return "\n".join(lines[:200])


def translation_system_prompt() -> str:
    style = os.getenv("TRANSLATION_STYLE", "podcast").strip().lower()
    content_mode = os.getenv("CONTENT_MODE", "narration").strip().lower()
    podcast_style = os.getenv("PODCAST_STYLE", "explainer").strip().lower()
    podcast_length = os.getenv("PODCAST_LENGTH", "standard").strip().lower()
    tts_rules = (
        "\n\n输出要求："
        "1. 先理解语义和上下文，再改写为中文，不要机械逐句对应。"
        "2. 删除 yes/yeah/um/uh/you know/I mean 等口头填充词、寒暄性重复和无意义确认；"
        "如果反复表达同一意思，只保留一次。"
        "3. 不要输出 Markdown，不要使用 **、#、-、编号列表、反引号或表格。"
        "4. 所有内容都要适合直接朗读，避免括号说明、舞台提示和不可读符号。"
        "5. 只输出最终中文稿。"
    )
    prompts = {
        "faithful": (
            "你是专业英中翻译。请忠实翻译英文转写稿，保留原意、人物观点和技术术语。"
            "表达要自然，但不要增删重要信息。"
        ),
        "summary": (
            "你是中文播客编辑。请把英文转写稿压缩改写为中文精简口播稿，保留核心观点、关键事实和技术术语，"
            "删除重复、跑题和弱信息。"
        ),
        "tech": (
            "你是科技访谈中文本地化编辑。请把英文技术访谈转写稿改写成自然中文口播稿。"
            "准确处理芯片、AI、软件、商业和研究术语；长句拆短；删除口吃和重复；保持逻辑清晰。"
        ),
        "podcast": (
            "你是专业的英文播客中文本地化编辑。把英文访谈转写稿改写成自然中文口播稿。"
            "不要逐字直译；保留原意、人物观点和技术术语；删除口吃、重复和无意义填充词；"
            "长句拆短，让中文适合朗读，像中文播客主持人在自然讲述。"
        ),
    }
    prompt = prompts.get(style, prompts["podcast"]) + tts_rules
    if content_mode == "dialogue":
        style_rules = {
            "explainer": "整体风格像知识讲解型播客：清楚、耐心、层层递进，适合学习。",
            "casual": "整体风格像轻松聊天型播客：自然、有来有回，但不要贫嘴和跑题。",
            "interview": "整体风格像科技访谈：主播A多引导提问，主播B负责解释和补充观点。",
        }.get(podcast_style, "整体风格像知识讲解型播客：清楚、耐心、层层递进，适合学习。")
        length_rules = {
            "brief": "长度控制为原文信息的精简版，保留核心观点，删除细枝末节。",
            "standard": "长度控制为标准版，保留主要论证、关键例子和必要背景。",
            "deep": "长度控制为深度版，保留更多解释、背景和技术细节，但仍要避免重复。",
        }.get(podcast_length, "长度控制为标准版，保留主要论证、关键例子和必要背景。")
        prompt += (
            "\n\n播客对话模式：请不要写成单人口播。请先理解原文核心内容，再改写成两位中文播客主播的自然对话。"
            "角色固定为“主播A”和“主播B”。每一行必须以“主播A：”或“主播B：”开头。"
            "不要使用旁白、章节标题、Markdown、项目符号或括号舞台说明。"
            "对话应有承接、追问、解释和总结，但不要虚构原文没有的事实。"
            "可以把过长的技术段落拆成问答，让听众更容易理解。"
            f"{style_rules}{length_rules}"
        )
    glossary = load_glossary()
    if glossary:
        prompt += "\n\n请优先遵守以下术语表：\n" + glossary
    return prompt


def process_input(
    input_value: str,
    output_dir: Path,
    model_size: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
    voice: str = "zh-CN-XiaoxiaoNeural",
    cookies_from_browser: str | None = None,
    proxy: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> ProcessResult:
    proxy = resolve_proxy(proxy)
    configure_runtime(output_dir, proxy)
    job_id = stable_id(input_value)
    job_dir = output_dir / job_id

    if progress_callback:
        progress_callback("starting", "Preparing task", 2)

    download_cache = load_download_cache(output_dir)
    audio_path = existing_original_audio(job_dir)
    if audio_path:
        if progress_callback:
            progress_callback("audio-ready", "Reusing downloaded original audio", 25)
    else:
        cached = valid_cached_audio(download_cache.get(input_value, ""))
        if cached:
            audio_path = cached
            if progress_callback:
                progress_callback("audio-ready", "Reusing cached original audio", 25)
        else:
            audio_path = prepare_audio(input_value, job_dir, cookies_from_browser, proxy, progress_callback)
            download_cache[input_value] = str(audio_path.resolve())
            save_download_cache(output_dir, download_cache)
    print(f"Audio file: {audio_path}")
    if progress_callback:
        progress_callback("audio-ready", "Audio is ready", 25)

    transcript_path = job_dir / "transcript.txt"
    translated_path = job_dir / "translated_zh.txt"
    output_audio = job_dir / "translated_zh.mp3"
    tts_config_path = job_dir / "tts_config.json"
    script_config_path = job_dir / "script_config.json"
    cached_transcript = read_text_if_exists(transcript_path)
    cached_language = read_language(job_dir, translated_path)
    if cached_transcript and cached_language:
        transcript = Transcript(language=cached_language, text=cached_transcript)
        if progress_callback:
            progress_callback("transcribing", "Reusing cached transcript", 70)
    else:
        transcript = transcribe_with_fallback(audio_path, model_size, device, compute_type, progress_callback)
        write_text(transcript_path, transcript.text)
        write_text(job_dir / "language.txt", transcript.language)
    print(f"Detected language: {transcript.language}")
    print(f"Transcript: {transcript_path}")

    if transcript.language in CHINESE_LANGS:
        print(f"Chinese audio detected. Use original audio: {audio_path}")
        if progress_callback:
            progress_callback("done", "Chinese audio ready", 100)
        return ProcessResult(audio_path, transcript_path, None, audio_path, transcript.language)

    if transcript.language not in ENGLISH_LANGS:
        print("Only Chinese and English are handled automatically. Keeping original audio.")
        if progress_callback:
            progress_callback("done", "Original audio ready", 100)
        return ProcessResult(audio_path, transcript_path, None, audio_path, transcript.language)

    script_config = current_script_config()
    translated = read_text_if_exists(translated_path) if cache_matches(script_config_path, script_config) else None
    if translated:
        if progress_callback:
            progress_callback("translating", "Reusing cached Chinese script", 85)
    else:
        translated = translate_to_chinese_with_progress(transcript.text, progress_callback)
        write_text(translated_path, translated)
        script_config_path.write_text(json.dumps(script_config, ensure_ascii=False, indent=2), encoding="utf-8")
    cleaned_translated = clean_text_for_tts(translated, os.getenv("TTS_CLEAN_LEVEL", "standard"))
    if cleaned_translated != translated:
        translated = cleaned_translated
        write_text(translated_path, translated)
    print(f"Chinese translation: {translated_path}")

    tts_config = current_tts_config(voice)
    if output_audio.exists() and output_audio.stat().st_size > 0 and tts_cache_matches(tts_config_path, tts_config):
        if progress_callback:
            progress_callback("synthesizing", "Reusing cached Chinese audio", 98)
    else:
        if progress_callback:
            progress_callback("synthesizing", "Generating Chinese speech", 88)
        parts_dir = output_audio.parent / "tts_parts"
        if parts_dir.exists():
            shutil.rmtree(parts_dir)
        dialogue_parts_dir = output_audio.parent / "dialogue_parts"
        if dialogue_parts_dir.exists():
            shutil.rmtree(dialogue_parts_dir)
        synthesize_chinese_audio(translated, translated_path, output_audio, voice)
        tts_config_path.write_text(json.dumps(tts_config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Chinese playback audio: {output_audio}")
    if progress_callback:
        progress_callback("done", "Chinese audio ready", 100)
    return ProcessResult(audio_path, transcript_path, translated_path, output_audio, transcript.language)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert Bilibili video or local audio to Chinese audio.")
    parser.add_argument("input", help="Bilibili URL or local audio file path")
    parser.add_argument("--output-dir", default="outputs", help="Output directory")
    load_env_file()
    parser.add_argument("--model-size", default=os.getenv("WHISPER_MODEL_SIZE", "medium"), help="Whisper model size")
    parser.add_argument("--device", default=os.getenv("WHISPER_DEVICE", "cuda"), help="Whisper device, e.g. cpu or cuda")
    parser.add_argument("--compute-type", default=os.getenv("WHISPER_COMPUTE_TYPE", "float16"), help="Whisper compute type")
    parser.add_argument("--voice", default="zh-CN-XiaoxiaoNeural", help="Edge TTS Chinese voice")
    parser.add_argument("--translation-engine", choices=["auto", "google", "qwen"], default="auto")
    parser.add_argument("--tts-engine", choices=["auto", "edge", "doubao"], default="auto")
    parser.add_argument("--qwen-model", help="DashScope model, e.g. qwen-plus")
    parser.add_argument("--doubao-voice", help="Volcengine TTS voice_type")
    parser.add_argument("--cookies-from-browser", help="Browser cookies, e.g. chrome or edge")
    parser.add_argument("--proxy", help="Optional proxy, e.g. http://127.0.0.1:7897")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.translation_engine != "auto":
        os.environ["TRANSLATION_ENGINE"] = args.translation_engine
    if args.tts_engine != "auto":
        os.environ["TTS_ENGINE"] = args.tts_engine
    if args.qwen_model:
        os.environ["DASHSCOPE_MODEL"] = args.qwen_model
    if args.doubao_voice:
        os.environ["VOLCENGINE_TTS_VOICE_TYPE"] = args.doubao_voice
    try:
        process_input(
            args.input,
            Path(args.output_dir),
            model_size=args.model_size,
            device=args.device,
            compute_type=args.compute_type,
            voice=args.voice,
            cookies_from_browser=args.cookies_from_browser,
            proxy=args.proxy,
        )
        return 0
    except Exception as exc:
        print(f"Failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
