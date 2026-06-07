from __future__ import annotations

import socket
import threading
import time
import uuid
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from flask import Flask, Response, jsonify, redirect, render_template_string, request, send_file, url_for

from bilibili_audio_translate import ProcessResult, load_env_file, process_input


OUTPUT_DIR = Path("outputs")
MODEL_SIZE = "small"
HOST = "0.0.0.0"
PORT = int(os.getenv("PORT", "7860"))
APP_VERSION = "Qwen + Doubao 新版"

load_env_file()

app = Flask(__name__)
executor = ThreadPoolExecutor(max_workers=1)
jobs_lock = threading.Lock()
jobs: dict[str, "Job"] = {}


@dataclass
class Job:
    id: str
    url: str
    status: str = "queued"
    stage: str = "queued"
    message: str = "等待处理"
    progress: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    result: ProcessResult | None = None
    error: str | None = None


PAGE = """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Bilibili 中文音频生成器 - {{ app_version }}</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #202124;
      --muted: #5f6368;
      --line: #d7dce2;
      --accent: #1677ff;
      --ok: #16833a;
      --warn: #a05a00;
      --bad: #b3261e;
      --bg: #f6f8fb;
      --panel: #ffffff;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
      color: var(--ink);
      background: var(--bg);
    }
    main {
      width: min(920px, calc(100vw - 32px));
      margin: 0 auto;
      padding: 32px 0 56px;
    }
    h1 {
      margin: 0 0 8px;
      font-size: 28px;
      line-height: 1.2;
      letter-spacing: 0;
    }
    .sub {
      margin: 0 0 24px;
      color: var(--muted);
      font-size: 15px;
      line-height: 1.6;
    }
    .badges {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin: 0 0 18px;
    }
    .badge {
      display: inline-flex;
      min-height: 28px;
      align-items: center;
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 0 10px;
      background: #fff;
      color: var(--muted);
      font-size: 13px;
      font-weight: 600;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px;
      box-shadow: 0 1px 2px rgba(20, 28, 38, 0.04);
    }
    form {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 10px;
      align-items: stretch;
    }
    input[type="url"] {
      width: 100%;
      min-height: 46px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 0 12px;
      font-size: 15px;
      background: #fff;
    }
    button, .button {
      min-height: 46px;
      border: 0;
      border-radius: 6px;
      padding: 0 16px;
      background: var(--accent);
      color: #fff;
      font-size: 15px;
      font-weight: 600;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      white-space: nowrap;
    }
    .ghost {
      background: #eef3f8;
      color: var(--ink);
    }
    .jobs {
      margin-top: 20px;
      display: grid;
      gap: 10px;
    }
    .job {
      display: grid;
      gap: 9px;
      border-top: 1px solid var(--line);
      padding-top: 14px;
    }
    .meta {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      align-items: center;
      color: var(--muted);
      font-size: 13px;
    }
    .status {
      font-weight: 700;
      color: var(--warn);
    }
    .done { color: var(--ok); }
    .failed { color: var(--bad); }
    .url {
      overflow-wrap: anywhere;
      color: var(--ink);
      font-size: 14px;
    }
    .progress-row {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 10px;
      align-items: center;
    }
    .progress-track {
      height: 10px;
      overflow: hidden;
      border-radius: 999px;
      background: #e9edf3;
    }
    .progress-fill {
      height: 100%;
      width: var(--progress);
      background: var(--accent);
      transition: width 0.25s ease;
    }
    .progress-number {
      width: 44px;
      text-align: right;
      font-variant-numeric: tabular-nums;
      color: var(--muted);
      font-size: 13px;
    }
    audio {
      width: 100%;
      margin-top: 6px;
    }
    .actions {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }
    @media (max-width: 640px) {
      main { width: min(100vw - 24px, 920px); padding-top: 20px; }
      h1 { font-size: 23px; }
      form { grid-template-columns: 1fr; }
      button, .button { width: 100%; }
    }
  </style>
  {% if active %}<meta http-equiv="refresh" content="3">{% endif %}
</head>
<body>
  <main>
    <h1>Bilibili 中文音频生成器</h1>
    <p class="sub">粘贴 B 站视频链接，系统会下载音频、识别语言；中文直接保留原音频，英文转写翻译后生成中文朗读 MP3。</p>
    <div class="badges">
      <span class="badge">{{ app_version }}</span>
      <span class="badge">翻译：{{ translation_engine }}</span>
      <span class="badge">语音：{{ tts_engine }}</span>
      <span class="badge">音色：{{ tts_voice }}</span>
    </div>
    <section class="panel">
      <form method="post" action="{{ url_for('submit') }}">
        <input name="url" type="url" inputmode="url" value="{{ prefill }}" placeholder="https://www.bilibili.com/video/... 或 https://b23.tv/..." required>
        <button type="submit">生成音频</button>
      </form>
      <div class="jobs">
        {% for job in jobs %}
        <div class="job">
          <div class="meta">
            <span class="status {{ 'done' if job.status == 'done' else 'failed' if job.status == 'failed' else '' }}">{{ job.status }}</span>
            <span>{{ job.stage }}</span>
            <span>{{ job.message }}</span>
          </div>
          <div class="progress-row">
            <div class="progress-track"><div class="progress-fill" style="--progress: {{ job.progress }}%"></div></div>
            <div class="progress-number">{{ job.progress }}%</div>
          </div>
          <div class="url">{{ job.url }}</div>
          {% if job.status == 'done' and job.result %}
            <audio controls src="{{ url_for('job_file', job_id=job.id, kind='audio') }}"></audio>
            <div class="actions">
              <a class="button" href="{{ url_for('job_file', job_id=job.id, kind='audio') }}">下载音频</a>
              {% if job.result.translated_path %}
              <a class="button ghost" href="{{ url_for('job_file', job_id=job.id, kind='translation') }}">查看译文</a>
              {% endif %}
              <a class="button ghost" href="{{ url_for('job_file', job_id=job.id, kind='transcript') }}">查看转写</a>
            </div>
          {% endif %}
          {% if job.error %}<div class="url failed">{{ job.error }}</div>{% endif %}
        </div>
        {% endfor %}
      </div>
    </section>
  </main>
</body>
</html>
"""


def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def update_job(job_id: str, stage: str, message: str, progress: int) -> None:
    with jobs_lock:
        job = jobs[job_id]
        job.stage = stage
        job.message = message
        job.progress = max(job.progress, max(0, min(100, int(progress))))
        job.updated_at = time.time()


def run_job(job_id: str) -> None:
    with jobs_lock:
        job = jobs[job_id]
        job.status = "running"
        job.stage = "starting"
        job.message = "开始处理"
        job.progress = 1
        job.updated_at = time.time()

    try:
        result = process_input(
            job.url,
            OUTPUT_DIR,
            model_size=MODEL_SIZE,
            progress_callback=lambda stage, message, progress: update_job(job_id, stage, message, progress),
        )
        with jobs_lock:
            job.status = "done"
            job.stage = "done"
            job.message = f"已完成，检测语言：{result.language}"
            job.progress = 100
            job.result = result
            job.updated_at = time.time()
    except Exception as exc:
        with jobs_lock:
            job.status = "failed"
            job.stage = "failed"
            job.message = "处理失败"
            job.error = str(exc)
            job.updated_at = time.time()


@app.get("/")
def index() -> str:
    with jobs_lock:
        ordered = sorted(jobs.values(), key=lambda item: item.created_at, reverse=True)
        active = any(job.status in {"queued", "running"} for job in ordered)
    return render_template_string(
        PAGE,
        jobs=ordered,
        active=active,
        prefill=request.args.get("url", ""),
        app_version=APP_VERSION,
        translation_engine=os.getenv("TRANSLATION_ENGINE", "google"),
        tts_engine=os.getenv("TTS_ENGINE", "edge"),
        tts_voice=os.getenv("VOLCENGINE_TTS_VOICE_TYPE", "zh-CN-XiaoxiaoNeural"),
    )


@app.post("/submit")
def submit() -> Response:
    url = request.form["url"].strip()
    create_job(url)
    return redirect(url_for("index"))


@app.get("/add")
def add_from_query() -> Response:
    url = request.args.get("url", "").strip()
    if not url:
        return redirect(url_for("index"))
    create_job(url)
    return redirect(url_for("index"))


def create_job(url: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        jobs[job_id] = Job(id=job_id, url=url)
    executor.submit(run_job, job_id)
    return job_id


@app.get("/files/<job_id>/<kind>")
def job_file(job_id: str, kind: str):
    with jobs_lock:
        job = jobs.get(job_id)
        result = job.result if job else None
    if not result:
        return "File is not ready", 404

    paths = {
        "audio": result.output_audio,
        "transcript": result.transcript_path,
        "translation": result.translated_path,
    }
    path = paths.get(kind)
    if not path or not Path(path).exists():
        return "File not found", 404
    return send_file(Path(path).resolve(), as_attachment=(kind != "audio"))


@app.get("/api/jobs")
def api_jobs() -> Response:
    with jobs_lock:
        payload = []
        for job in jobs.values():
            payload.append(
                {
                    "id": job.id,
                    "url": job.url,
                    "status": job.status,
                    "stage": job.stage,
                    "message": job.message,
                    "progress": job.progress,
                    "error": job.error,
                    "result": {
                        "language": job.result.language,
                        "output_audio": str(job.result.output_audio),
                        "transcript_path": str(job.result.transcript_path),
                        "translated_path": str(job.result.translated_path) if job.result.translated_path else None,
                    }
                    if job.result
                    else None,
                }
            )
    return jsonify({"jobs": payload})


@app.get("/api/health")
def api_health() -> Response:
    return jsonify(
        {
            "app": "bilibili-audio-web",
            "version": APP_VERSION,
            "translation_engine": os.getenv("TRANSLATION_ENGINE", "google"),
            "tts_engine": os.getenv("TTS_ENGINE", "edge"),
            "tts_voice": os.getenv("VOLCENGINE_TTS_VOICE_TYPE", "zh-CN-XiaoxiaoNeural"),
        }
    )


if __name__ == "__main__":
    lan_ip = get_lan_ip()
    print(f"Local: http://127.0.0.1:{PORT}")
    print(f"Phone on same Wi-Fi: http://{lan_ip}:{PORT}")
    app.run(host=HOST, port=PORT, threaded=True)
