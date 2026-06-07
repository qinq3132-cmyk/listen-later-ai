from __future__ import annotations

import socket
import sqlite3
import threading
import time
import uuid
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from flask import Flask, Response, jsonify, redirect, render_template_string, request, send_file, url_for

from bilibili_audio_translate import ProcessResult, load_env_file, process_input


load_env_file()

OUTPUT_DIR = Path("outputs")
DB_PATH = OUTPUT_DIR / "listen_later_ai.sqlite3"
MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "medium")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cuda")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "float16")
HOST = "0.0.0.0"
PORT = int(os.getenv("PORT", "7860"))
APP_VERSION = "Qwen + Doubao 新版"
DEFAULT_TTS_SPEED = os.getenv("VOLCENGINE_TTS_SPEED", "0.85")
TTS_SPEED_OPTIONS = [
    ("0.8", "舒缓", "0.80x"),
    ("0.85", "推荐", "0.85x"),
    ("0.9", "偏慢", "0.90x"),
    ("1.0", "正常", "1.00x"),
    ("1.1", "偏快", "1.10x"),
]

app = Flask(__name__)
executor = ThreadPoolExecutor(max_workers=1)
jobs_lock = threading.Lock()
jobs: dict[str, "Job"] = {}


def normalize_tts_speed(value: str | float | None) -> str:
    try:
        speed = float(value if value not in {None, ""} else DEFAULT_TTS_SPEED)
    except (TypeError, ValueError):
        speed = float(DEFAULT_TTS_SPEED)
    speed = max(0.6, min(1.4, speed))
    return f"{speed:.2f}".rstrip("0").rstrip(".")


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
    title: str | None = None
    restored: bool = False
    tts_speed: str = field(default_factory=lambda: normalize_tts_speed(DEFAULT_TTS_SPEED))


def now_ts() -> float:
    return time.time()


def db_connect() -> sqlite3.Connection:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with db_connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                url TEXT NOT NULL,
                title TEXT,
                status TEXT NOT NULL,
                stage TEXT NOT NULL,
                message TEXT NOT NULL,
                progress INTEGER NOT NULL,
                language TEXT,
                source_audio_path TEXT,
                transcript_path TEXT,
                translated_path TEXT,
                output_audio_path TEXT,
                tts_speed TEXT,
                error TEXT,
                restored INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
        if "tts_speed" not in columns:
            conn.execute("ALTER TABLE jobs ADD COLUMN tts_speed TEXT")


def result_from_row(row: sqlite3.Row) -> ProcessResult | None:
    output_audio = row["output_audio_path"]
    transcript = row["transcript_path"]
    source_audio = row["source_audio_path"] or output_audio
    if not output_audio or not transcript or not source_audio:
        return None
    output_path = Path(output_audio)
    transcript_path = Path(transcript)
    source_path = Path(source_audio)
    if not output_path.exists() or not transcript_path.exists() or not source_path.exists():
        return None
    translated = Path(row["translated_path"]) if row["translated_path"] else None
    if translated and not translated.exists():
        translated = None
    return ProcessResult(
        source_audio=source_path,
        transcript_path=transcript_path,
        translated_path=translated,
        output_audio=output_path,
        language=row["language"] or "unknown",
    )


def job_from_row(row: sqlite3.Row) -> Job:
    result = result_from_row(row)
    return Job(
        id=row["id"],
        url=row["url"],
        status=row["status"],
        stage=row["stage"],
        message=row["message"],
        progress=int(row["progress"]),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
        result=result,
        error=row["error"],
        title=row["title"],
        restored=bool(row["restored"]),
        tts_speed=normalize_tts_speed(row["tts_speed"] or DEFAULT_TTS_SPEED),
    )


def save_job(job: Job) -> None:
    result = job.result
    with db_connect() as conn:
        conn.execute(
            """
            INSERT INTO jobs (
                id, url, title, status, stage, message, progress, language,
                source_audio_path, transcript_path, translated_path, output_audio_path,
                tts_speed, error, restored, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                url=excluded.url,
                title=excluded.title,
                status=excluded.status,
                stage=excluded.stage,
                message=excluded.message,
                progress=excluded.progress,
                language=excluded.language,
                source_audio_path=excluded.source_audio_path,
                transcript_path=excluded.transcript_path,
                translated_path=excluded.translated_path,
                output_audio_path=excluded.output_audio_path,
                tts_speed=excluded.tts_speed,
                error=excluded.error,
                restored=excluded.restored,
                updated_at=excluded.updated_at
            """,
            (
                job.id,
                job.url,
                job.title,
                job.status,
                job.stage,
                job.message,
                job.progress,
                result.language if result else None,
                str(result.source_audio) if result else None,
                str(result.transcript_path) if result else None,
                str(result.translated_path) if result and result.translated_path else None,
                str(result.output_audio) if result else None,
                job.tts_speed,
                job.error,
                1 if job.restored else 0,
                job.created_at,
                job.updated_at,
            ),
        )


def load_jobs_from_db() -> None:
    init_db()
    with db_connect() as conn:
        rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC").fetchall()
    with jobs_lock:
        needs_save: list[Job] = []
        for row in rows:
            job = job_from_row(row)
            if job.status == "running":
                job.status = "failed"
                job.stage = "interrupted"
                job.message = "服务重启后任务中断"
                job.error = job.error or "任务在服务重启时中断，请重新生成。"
                job.updated_at = now_ts()
                needs_save.append(job)
            jobs[job.id] = job
    for job in needs_save:
        save_job(job)


def delete_jobs_from_db(job_ids: list[str]) -> None:
    if not job_ids:
        return
    with db_connect() as conn:
        conn.executemany("DELETE FROM jobs WHERE id = ?", [(job_id,) for job_id in job_ids])


PAGE = """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>listen-later-ai - {{ app_version }}</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #101828;
      --muted: #667085;
      --subtle: #98a2b3;
      --line: #d7dde8;
      --paper: #ffffff;
      --soft: #f7f9fc;
      --canvas: #eef3f7;
      --night: #101820;
      --night-2: #172331;
      --accent: #0e7c86;
      --accent-2: #0f6fdb;
      --gold: #c4892c;
      --ok: #147a3f;
      --warn: #a35d00;
      --bad: #b42318;
      --shadow: 0 18px 50px rgba(16, 24, 40, 0.12);
      --shadow-soft: 0 8px 24px rgba(16, 24, 40, 0.08);
    }
    * { box-sizing: border-box; }
    html { min-width: 320px; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
      color: var(--ink);
      background: var(--canvas);
    }
    button, input { font: inherit; }
    .top-band {
      background:
        linear-gradient(135deg, rgba(16, 24, 32, 0.98), rgba(18, 43, 50, 0.98) 54%, rgba(44, 39, 30, 0.98));
      color: #fff;
      border-bottom: 1px solid rgba(255,255,255,0.14);
    }
    .shell {
      width: min(1180px, calc(100vw - 32px));
      margin: 0 auto;
    }
    .nav {
      min-height: 68px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 18px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }
    .brand-mark {
      width: 40px;
      height: 40px;
      display: grid;
      place-items: center;
      border-radius: 8px;
      background: #f2f7f7;
      color: var(--accent);
      font-weight: 900;
      letter-spacing: 0;
      box-shadow: inset 0 0 0 1px rgba(16,24,40,0.08);
    }
    .brand-name {
      font-size: 16px;
      font-weight: 800;
      letter-spacing: 0;
      white-space: nowrap;
    }
    .nav-status {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      justify-content: flex-end;
    }
    .pill {
      min-height: 30px;
      display: inline-flex;
      align-items: center;
      border: 1px solid rgba(255,255,255,0.18);
      border-radius: 999px;
      padding: 0 11px;
      color: rgba(255,255,255,0.84);
      background: rgba(255,255,255,0.08);
      font-size: 12px;
      font-weight: 700;
      white-space: nowrap;
    }
    .hero {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 370px;
      gap: 28px;
      align-items: end;
      padding: 30px 0 44px;
    }
    .eyebrow {
      margin: 0 0 12px;
      color: #c7e7e5;
      font-size: 13px;
      font-weight: 800;
      letter-spacing: 0;
    }
    h1 {
      max-width: 760px;
      margin: 0;
      font-size: 42px;
      line-height: 1.12;
      letter-spacing: 0;
    }
    .lead {
      max-width: 690px;
      margin: 16px 0 0;
      color: rgba(255,255,255,0.76);
      font-size: 16px;
      line-height: 1.72;
    }
    .signal-row {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-top: 22px;
    }
    .signal {
      min-height: 34px;
      display: inline-flex;
      align-items: center;
      border: 1px solid rgba(255,255,255,0.16);
      border-radius: 8px;
      padding: 0 12px;
      background: rgba(255,255,255,0.08);
      color: rgba(255,255,255,0.9);
      font-size: 13px;
      font-weight: 700;
    }
    .visual {
      border: 1px solid rgba(255,255,255,0.14);
      border-radius: 8px;
      background: rgba(255,255,255,0.07);
      padding: 18px;
      box-shadow: var(--shadow);
    }
    .wave-title {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      color: rgba(255,255,255,0.9);
      font-size: 13px;
      font-weight: 800;
      margin-bottom: 16px;
    }
    .wave-badge {
      color: #0b2d31;
      background: #bdf2e8;
      border-radius: 999px;
      padding: 4px 9px;
      font-size: 12px;
      font-weight: 900;
    }
    .wave {
      height: 116px;
      display: grid;
      grid-template-columns: repeat(34, 1fr);
      gap: 4px;
      align-items: end;
      padding: 10px 0;
    }
    .bar {
      min-width: 0;
      border-radius: 4px 4px 0 0;
      background: #7fe1d4;
      opacity: 0.95;
      height: var(--h);
    }
    .pipeline {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8px;
      margin-top: 14px;
    }
    .step {
      border-radius: 8px;
      background: rgba(255,255,255,0.1);
      padding: 10px;
      color: rgba(255,255,255,0.84);
      font-size: 12px;
      line-height: 1.35;
    }
    .step strong {
      display: block;
      color: #fff;
      font-size: 13px;
      margin-bottom: 2px;
    }
    main.shell {
      padding: 22px 0 56px;
    }
    .workbench {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 330px;
      gap: 18px;
      align-items: start;
    }
    .creator {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--paper);
      padding: 20px;
      box-shadow: var(--shadow-soft);
    }
    .section-head {
      display: flex;
      justify-content: space-between;
      gap: 16px;
      align-items: start;
      margin-bottom: 16px;
    }
    .section-title {
      margin: 0;
      font-size: 19px;
      line-height: 1.3;
      letter-spacing: 0;
    }
    .section-note {
      margin: 5px 0 0;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.5;
    }
    .form-grid {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 10px;
      align-items: stretch;
    }
    .voice-control {
      grid-column: 1 / -1;
      display: grid;
      gap: 10px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #f8fbfd;
      padding: 12px;
    }
    .control-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      color: var(--muted);
      font-size: 13px;
      font-weight: 800;
    }
    .speed-options {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 8px;
    }
    .speed-option input {
      position: absolute;
      opacity: 0;
      pointer-events: none;
    }
    .speed-card {
      min-height: 58px;
      display: grid;
      place-items: center;
      gap: 2px;
      border: 1px solid #d8e0ea;
      border-radius: 8px;
      background: #fff;
      color: var(--ink);
      cursor: pointer;
      transition: border 0.14s ease, box-shadow 0.14s ease, background 0.14s ease;
    }
    .speed-card strong {
      font-size: 13px;
      line-height: 1;
    }
    .speed-card span {
      color: var(--muted);
      font-size: 12px;
      font-weight: 800;
    }
    .speed-option input:checked + .speed-card {
      border-color: var(--accent);
      background: #ecfbf8;
      box-shadow: 0 0 0 3px rgba(14,124,134,0.12);
    }
    input[type="url"] {
      width: 100%;
      min-height: 52px;
      border: 1px solid #cfd7e4;
      border-radius: 8px;
      padding: 0 15px;
      font-size: 15px;
      color: var(--ink);
      background: #fff;
      outline: none;
      box-shadow: inset 0 1px 0 rgba(16,24,40,0.03);
    }
    input[type="url"]:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 4px rgba(14,124,134,0.14);
    }
    button, .button {
      min-height: 44px;
      border: 0;
      border-radius: 8px;
      padding: 0 16px;
      background: var(--accent);
      color: #fff;
      font-size: 14px;
      font-weight: 800;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      white-space: nowrap;
      transition: transform 0.14s ease, box-shadow 0.14s ease, background 0.14s ease;
    }
    button:hover, .button:hover {
      transform: translateY(-1px);
      box-shadow: 0 8px 18px rgba(14,124,134,0.18);
    }
    button:disabled {
      cursor: wait;
      opacity: 0.65;
      transform: none;
      box-shadow: none;
    }
    .primary-action {
      min-height: 52px;
      padding: 0 22px;
      background: #0e7c86;
    }
    .ghost {
      background: #edf3f7;
      color: var(--ink);
      box-shadow: none;
    }
    .danger {
      background: #fff0ed;
      color: var(--bad);
      box-shadow: none;
    }
    .status-line {
      min-height: 22px;
      margin-top: 11px;
      color: var(--muted);
      font-size: 13px;
    }
    .status-line.bad { color: var(--bad); }
    .stats {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px;
      margin: 18px 0 0;
    }
    .metric {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--soft);
      padding: 13px;
    }
    .metric-label {
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      margin-bottom: 6px;
    }
    .metric-value {
      color: var(--ink);
      font-size: 24px;
      font-weight: 900;
      line-height: 1;
    }
    .jobs {
      margin-top: 18px;
      display: grid;
      gap: 12px;
    }
    .job {
      display: grid;
      gap: 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 15px;
      background: var(--paper);
      box-shadow: 0 6px 20px rgba(16,24,40,0.06);
    }
    .job-top {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 12px;
      align-items: start;
    }
    .job-title {
      margin: 0 0 8px;
      font-size: 15px;
      line-height: 1.45;
      overflow-wrap: anywhere;
    }
    .meta {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      align-items: center;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.5;
    }
    .meta span {
      min-height: 24px;
      display: inline-flex;
      align-items: center;
      border-radius: 999px;
      background: var(--soft);
      padding: 0 9px;
    }
    .status {
      font-weight: 900;
      color: var(--warn);
    }
    .done { color: var(--ok); }
    .failed { color: var(--bad); }
    .running { color: var(--accent-2); }
    .queued { color: var(--warn); }
    .job-tools {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      justify-content: flex-end;
    }
    .tool-button {
      min-height: 34px;
      border-radius: 8px;
      padding: 0 10px;
      background: #edf3f7;
      color: var(--ink);
      font-size: 12px;
      font-weight: 800;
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
      background: #e8edf3;
    }
    .progress-fill {
      height: 100%;
      width: var(--progress);
      background: linear-gradient(90deg, #0e7c86, #0f6fdb 72%, #c4892c);
      transition: width 0.25s ease;
    }
    .progress-number {
      width: 46px;
      text-align: right;
      font-variant-numeric: tabular-nums;
      color: var(--muted);
      font-size: 13px;
      font-weight: 800;
    }
    audio {
      width: 100%;
      margin-top: 2px;
    }
    .actions {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }
    details.error-box {
      border: 1px solid #ffd2cc;
      border-radius: 8px;
      background: #fff7f5;
      color: var(--bad);
      padding: 10px 12px;
      font-size: 13px;
    }
    details.error-box pre {
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      margin: 8px 0 0;
      color: var(--bad);
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    }
    .empty {
      border: 1px dashed #cbd5e1;
      border-radius: 8px;
      padding: 34px 18px;
      text-align: center;
      color: var(--muted);
      background: #f8fafc;
    }
    .side {
      position: sticky;
      top: 16px;
      display: grid;
      gap: 12px;
    }
    .side-panel {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--paper);
      padding: 16px;
      box-shadow: var(--shadow-soft);
    }
    .quick-list {
      display: grid;
      gap: 9px;
      margin: 0;
      padding: 0;
      list-style: none;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.45;
    }
    .quick-list strong {
      color: var(--ink);
      font-weight: 800;
    }
    .divider {
      height: 1px;
      background: var(--line);
      margin: 14px 0;
    }
    @media (max-width: 900px) {
      .hero, .workbench { grid-template-columns: 1fr; }
      .visual, .side { position: static; }
      .nav { align-items: flex-start; flex-direction: column; }
      .nav-status { justify-content: flex-start; }
    }
    @media (max-width: 640px) {
      .shell { width: min(100vw - 24px, 1180px); }
      .hero { padding-top: 20px; }
      h1 { font-size: 30px; }
      .form-grid { grid-template-columns: 1fr; }
      .speed-options { grid-template-columns: 1fr 1fr; }
      button, .button { width: 100%; }
      .stats { grid-template-columns: 1fr; }
      .job-top { grid-template-columns: 1fr; }
      .job-tools { justify-content: stretch; }
      .tool-button { flex: 1; }
      .pipeline { grid-template-columns: 1fr 1fr; }
    }
  </style>
</head>
<body>
  <section class="top-band">
    <div class="shell">
      <nav class="nav" aria-label="应用导航">
        <div class="brand">
          <div class="brand-mark">LL</div>
          <div class="brand-name">listen-later-ai</div>
        </div>
        <div class="nav-status">
          <span class="pill">{{ app_version }}</span>
          <span class="pill">Qwen Translation</span>
          <span class="pill">Doubao TTS 2.0</span>
        </div>
      </nav>
      <div class="hero">
        <div>
          <p class="eyebrow">AI listen-later 工作台</p>
          <h1>把来不及看的长视频，变成随时可听的中文音频。</h1>
          <p class="lead">自动下载音频、识别语言、生成中文口播稿，并用豆包语音合成自然中文 MP3。适合把英文访谈、技术演讲和长视频整理成随时可听的内容资产。</p>
          <div class="signal-row">
            <span class="signal">Whisper {{ whisper_model }}</span>
            <span class="signal">{{ translation_engine }} 改写</span>
            <span class="signal">{{ tts_engine }} 合成</span>
            <span class="signal">{{ tts_voice }}</span>
          </div>
        </div>
        <div class="visual" aria-label="处理流程预览">
          <div class="wave-title">
            <span>Live Audio Pipeline</span>
            <span class="wave-badge">Ready</span>
          </div>
          <div class="wave">
            <span class="bar" style="--h: 34%"></span><span class="bar" style="--h: 62%"></span><span class="bar" style="--h: 44%"></span><span class="bar" style="--h: 82%"></span><span class="bar" style="--h: 52%"></span><span class="bar" style="--h: 74%"></span><span class="bar" style="--h: 38%"></span><span class="bar" style="--h: 88%"></span><span class="bar" style="--h: 58%"></span><span class="bar" style="--h: 69%"></span><span class="bar" style="--h: 45%"></span><span class="bar" style="--h: 92%"></span><span class="bar" style="--h: 70%"></span><span class="bar" style="--h: 55%"></span><span class="bar" style="--h: 80%"></span><span class="bar" style="--h: 42%"></span><span class="bar" style="--h: 64%"></span><span class="bar" style="--h: 96%"></span><span class="bar" style="--h: 48%"></span><span class="bar" style="--h: 76%"></span><span class="bar" style="--h: 53%"></span><span class="bar" style="--h: 86%"></span><span class="bar" style="--h: 40%"></span><span class="bar" style="--h: 68%"></span><span class="bar" style="--h: 94%"></span><span class="bar" style="--h: 50%"></span><span class="bar" style="--h: 72%"></span><span class="bar" style="--h: 46%"></span><span class="bar" style="--h: 84%"></span><span class="bar" style="--h: 60%"></span><span class="bar" style="--h: 78%"></span><span class="bar" style="--h: 43%"></span><span class="bar" style="--h: 66%"></span><span class="bar" style="--h: 90%"></span>
          </div>
          <div class="pipeline">
            <div class="step"><strong>01</strong>下载音频</div>
            <div class="step"><strong>02</strong>语音识别</div>
            <div class="step"><strong>03</strong>中文口播</div>
            <div class="step"><strong>04</strong>生成 MP3</div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <main class="shell">
    <div class="workbench">
      <section>
        <div class="creator">
          <div class="section-head">
            <div>
              <h2 class="section-title">创建新音频</h2>
              <p class="section-note">粘贴 Bilibili 长链接或 b23.tv 短链接，任务会在后台排队处理；历史音频会自动显示在下方。</p>
            </div>
          </div>
          <form id="submit-form" class="form-grid">
            <input id="url-input" name="url" type="url" inputmode="url" value="{{ prefill }}" placeholder="https://www.bilibili.com/video/... 或 https://b23.tv/..." required>
            <button id="submit-button" class="primary-action" type="submit">生成音频</button>
            <div class="voice-control" aria-label="豆包语速设置">
              <div class="control-head">
                <span>豆包语速</span>
                <span id="speed-current">{{ tts_speed }}x</span>
              </div>
              <div class="speed-options">
                {% for value, label, display in tts_speed_options %}
                <label class="speed-option">
                  <input type="radio" name="tts_speed" value="{{ value }}" {% if value == tts_speed %}checked{% endif %}>
                  <span class="speed-card"><strong>{{ label }}</strong><span>{{ display }}</span></span>
                </label>
                {% endfor %}
              </div>
            </div>
          </form>
          <div id="form-status" class="status-line"></div>
          <div class="stats" aria-label="任务概览">
            <div class="metric"><div class="metric-label">进行中</div><div class="metric-value" id="count-active">0</div></div>
            <div class="metric"><div class="metric-label">已完成</div><div class="metric-value" id="count-done">0</div></div>
            <div class="metric"><div class="metric-label">失败</div><div class="metric-value" id="count-failed">0</div></div>
          </div>
        </div>
        <div class="jobs" id="jobs"></div>
      </section>

      <aside class="side">
        <section class="side-panel">
          <h2 class="section-title">运行配置</h2>
          <ul class="quick-list">
            <li><strong>版本</strong> {{ app_version }}</li>
            <li><strong>翻译</strong> {{ translation_engine }}</li>
            <li><strong>语音</strong> {{ tts_engine }}</li>
            <li><strong>音色</strong> {{ tts_voice }}</li>
            <li><strong>默认语速</strong> {{ tts_speed }}x</li>
            <li><strong>识别</strong> {{ whisper_model }} / {{ whisper_device }}</li>
          </ul>
        </section>
        <section class="side-panel">
          <h2 class="section-title">任务管理</h2>
          <div class="actions">
            <button class="button ghost" id="refresh-button" type="button">刷新状态</button>
            <button class="button danger" id="clear-button" type="button">清空已结束</button>
          </div>
          <div class="divider"></div>
          <div id="poll-status" class="status-line">等待刷新</div>
        </section>
      </aside>
    </div>
  </main>
  <script>
    const jobsEl = document.querySelector("#jobs");
    const form = document.querySelector("#submit-form");
    const input = document.querySelector("#url-input");
    const submitButton = document.querySelector("#submit-button");
    const formStatus = document.querySelector("#form-status");
    const pollStatus = document.querySelector("#poll-status");
    const speedCurrent = document.querySelector("#speed-current");
    const refreshButton = document.querySelector("#refresh-button");
    const clearButton = document.querySelector("#clear-button");
    const counts = {
      active: document.querySelector("#count-active"),
      done: document.querySelector("#count-done"),
      failed: document.querySelector("#count-failed"),
    };

    function escapeHtml(value) {
      return String(value ?? "").replace(/[&<>"']/g, (char) => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;",
      }[char]));
    }

    function formatDuration(seconds) {
      const value = Math.max(0, Math.floor(seconds || 0));
      const mins = Math.floor(value / 60);
      const secs = value % 60;
      if (mins <= 0) return `${secs}s`;
      return `${mins}m ${String(secs).padStart(2, "0")}s`;
    }

    function selectedTtsSpeed() {
      return document.querySelector('input[name="tts_speed"]:checked')?.value || "{{ tts_speed }}";
    }

    function statusLabel(status) {
      return {
        queued: "排队中",
        running: "处理中",
        done: "已完成",
        failed: "失败",
      }[status] || status;
    }

    function fileLinks(job) {
      if (!job.result) return "";
      const links = [];
      if (job.result.audio_url) links.push(`<a class="button" href="${job.result.audio_url}">下载音频</a>`);
      if (job.result.translation_url) links.push(`<a class="button ghost" href="${job.result.translation_url}">查看译文</a>`);
      if (job.result.transcript_url) links.push(`<a class="button ghost" href="${job.result.transcript_url}">查看转写</a>`);
      return links.length ? `<div class="actions">${links.join("")}</div>` : "";
    }

    function renderJob(job) {
      const statusClass = escapeHtml(job.status || "");
      const elapsed = formatDuration(job.elapsed_seconds);
      const title = job.title || job.url;
      const restored = job.restored ? `<span>历史记录</span>` : "";
      const audio = job.result && job.result.audio_url
        ? `<audio controls src="${job.result.audio_url}"></audio>`
        : "";
      const error = job.error
        ? `<details class="error-box"><summary>错误详情</summary><pre>${escapeHtml(job.error)}</pre></details>`
        : "";
      return `
        <article class="job" data-job-id="${escapeHtml(job.id)}">
          <div class="job-top">
            <div>
              <h3 class="job-title">${escapeHtml(title)}</h3>
              <div class="meta">
                <span class="status ${statusClass}">${statusLabel(job.status)}</span>
                ${restored}
                <span>${escapeHtml(job.stage)}</span>
                <span>${escapeHtml(job.message)}</span>
                <span>语速 ${escapeHtml(job.tts_speed || "{{ tts_speed }}")}x</span>
                <span>耗时 ${elapsed}</span>
                ${job.result ? `<span>语言 ${escapeHtml(job.result.language)}</span>` : ""}
              </div>
            </div>
            <div class="job-tools">
              <button class="tool-button" type="button" data-copy="${escapeHtml(job.restored ? title : job.url)}">复制${job.restored ? "标题" : "链接"}</button>
              ${job.restored ? "" : `<button class="tool-button" type="button" data-retry-id="${escapeHtml(job.id)}">重新生成</button>`}
            </div>
          </div>
          <div class="progress-row">
            <div class="progress-track"><div class="progress-fill" style="--progress: ${Number(job.progress || 0)}%"></div></div>
            <div class="progress-number">${Number(job.progress || 0)}%</div>
          </div>
          ${audio}
          ${fileLinks(job)}
          ${error}
        </article>
      `;
    }

    function renderJobs(jobs) {
      const active = jobs.filter((job) => job.status === "queued" || job.status === "running").length;
      counts.active.textContent = active;
      counts.done.textContent = jobs.filter((job) => job.status === "done").length;
      counts.failed.textContent = jobs.filter((job) => job.status === "failed").length;
      if (!jobs.length) {
        jobsEl.innerHTML = `<div class="empty">暂无任务</div>`;
        return;
      }
      jobsEl.innerHTML = jobs.map(renderJob).join("");
    }

    function hasPlayingAudio() {
      return Array.from(document.querySelectorAll("audio")).some((audio) => !audio.paused && !audio.ended);
    }

    async function refreshJobs(options = {}) {
      if (options.auto && hasPlayingAudio()) {
        pollStatus.textContent = "正在播放音频，已暂停自动刷新";
        pollStatus.classList.remove("bad");
        return;
      }
      try {
        const response = await fetch("{{ url_for('api_jobs') }}", { cache: "no-store" });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();
        renderJobs(data.jobs || []);
        pollStatus.textContent = `已刷新 ${new Date().toLocaleTimeString()}`;
        pollStatus.classList.remove("bad");
      } catch (error) {
        pollStatus.textContent = `刷新失败：${error.message}`;
        pollStatus.classList.add("bad");
      }
    }

    async function submitUrl(url) {
      const formData = new FormData();
      formData.set("url", url);
      formData.set("tts_speed", selectedTtsSpeed());
      const response = await fetch("{{ url_for('api_create_job') }}", {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        const text = await response.text();
        throw new Error(text || `HTTP ${response.status}`);
      }
      return response.json();
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const url = input.value.trim();
      if (!url) return;
      submitButton.disabled = true;
      formStatus.textContent = "已提交，正在加入队列";
      formStatus.classList.remove("bad");
      try {
        await submitUrl(url);
        input.value = "";
        await refreshJobs();
        formStatus.textContent = "任务已创建";
      } catch (error) {
        formStatus.textContent = `提交失败：${error.message}`;
        formStatus.classList.add("bad");
      } finally {
        submitButton.disabled = false;
      }
    });

    form.addEventListener("change", (event) => {
      if (event.target.matches('input[name="tts_speed"]')) {
        speedCurrent.textContent = `${selectedTtsSpeed()}x`;
      }
    });

    jobsEl.addEventListener("click", async (event) => {
      const copyButton = event.target.closest("[data-copy]");
      const retryButton = event.target.closest("[data-retry-id]");
      if (copyButton) {
        await navigator.clipboard.writeText(copyButton.dataset.copy);
        pollStatus.textContent = "链接已复制";
      }
      if (retryButton) {
        const formData = new FormData();
        formData.set("tts_speed", selectedTtsSpeed());
        await fetch(`/api/jobs/${encodeURIComponent(retryButton.dataset.retryId)}/retry`, {
          method: "POST",
          body: formData,
        });
        await refreshJobs();
        pollStatus.textContent = "已重新提交";
      }
    });

    refreshButton.addEventListener("click", refreshJobs);
    clearButton.addEventListener("click", async () => {
      const response = await fetch("{{ url_for('api_clear_finished_jobs') }}", { method: "POST" });
      if (response.ok) await refreshJobs();
    });

    refreshJobs();
    setInterval(() => refreshJobs({ auto: true }), 3000);
  </script>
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
        save_job(job)


def run_job(job_id: str) -> None:
    with jobs_lock:
        job = jobs[job_id]
        job.status = "running"
        job.stage = "starting"
        job.message = "开始处理"
        job.progress = 1
        job.updated_at = time.time()
        save_job(job)

    previous_tts_speed = os.environ.get("VOLCENGINE_TTS_SPEED")
    os.environ["VOLCENGINE_TTS_SPEED"] = job.tts_speed
    try:
        result = process_input(
            job.url,
            OUTPUT_DIR,
            model_size=MODEL_SIZE,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
            progress_callback=lambda stage, message, progress: update_job(job_id, stage, message, progress),
        )
        with jobs_lock:
            job.status = "done"
            job.stage = "done"
            job.message = f"已完成，检测语言：{result.language}"
            job.progress = 100
            job.result = result
            job.title = job.title or infer_title_from_audio(result.source_audio, job.url)
            job.updated_at = time.time()
            save_job(job)
    except Exception as exc:
        with jobs_lock:
            job.status = "failed"
            job.stage = "failed"
            job.message = "处理失败"
            job.error = str(exc)
            job.updated_at = time.time()
            save_job(job)
    finally:
        if previous_tts_speed is None:
            os.environ.pop("VOLCENGINE_TTS_SPEED", None)
        else:
            os.environ["VOLCENGINE_TTS_SPEED"] = previous_tts_speed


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
        whisper_model=MODEL_SIZE,
        whisper_device=WHISPER_DEVICE,
        whisper_compute_type=WHISPER_COMPUTE_TYPE,
        translation_engine=os.getenv("TRANSLATION_ENGINE", "google"),
        tts_engine=os.getenv("TTS_ENGINE", "edge"),
        tts_voice=os.getenv("VOLCENGINE_TTS_VOICE_TYPE", "zh-CN-XiaoxiaoNeural"),
        tts_speed=normalize_tts_speed(DEFAULT_TTS_SPEED),
        tts_speed_options=TTS_SPEED_OPTIONS,
    )


@app.post("/submit")
def submit() -> Response:
    url = request.form["url"].strip()
    create_job(url, request.form.get("tts_speed"))
    return redirect(url_for("index"))


def add_token_is_valid() -> bool:
    expected = os.getenv("LISTEN_LATER_ADD_TOKEN", "").strip()
    if not expected:
        return True
    supplied = request.args.get("token", "").strip() or request.headers.get("X-Listen-Later-Token", "").strip()
    return supplied == expected


@app.get("/add")
def add_from_query() -> Response:
    if not add_token_is_valid():
        return "Unauthorized", 401
    url = request.args.get("url", "").strip()
    if not url:
        return "Missing url", 400
    job_id = create_job(url, request.args.get("tts_speed"))
    accept = request.headers.get("Accept", "")
    if "application/json" in accept or request.args.get("format") == "json":
        return jsonify({"job_id": job_id, "status": "queued"})
    return redirect(url_for("index"))


def create_job(url: str, tts_speed: str | None = None) -> str:
    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        jobs[job_id] = Job(id=job_id, url=url, tts_speed=normalize_tts_speed(tts_speed))
        save_job(jobs[job_id])
    executor.submit(run_job, job_id)
    return job_id


def retry_job(job_id: str, tts_speed: str | None = None) -> bool:
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return False
        job.status = "queued"
        job.stage = "queued"
        job.message = "等待重新处理"
        job.progress = 0
        job.error = None
        if tts_speed is not None:
            job.tts_speed = normalize_tts_speed(tts_speed)
        job.updated_at = now_ts()
        save_job(job)
    executor.submit(run_job, job_id)
    return True


def is_source_audio(path: Path) -> bool:
    return path.suffix.lower() == ".mp3" and path.name != "translated_zh.mp3" and path.stat().st_size > 0


def infer_title_from_audio(path: Path | None, fallback: str) -> str:
    if not path:
        return fallback
    title = path.stem
    for marker in ("_BV", "-BV"):
        if marker in title:
            title = title.split(marker, 1)[0]
            break
    return title.strip(" _-") or fallback


def infer_title_from_text(path: Path | None) -> str | None:
    if not path or not path.exists():
        return None
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text:
        return None
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if not first:
        return None
    return first[:56] + ("..." if len(first) > 56 else "")


def restore_history_from_outputs() -> None:
    if not OUTPUT_DIR.exists():
        return
    restored: list[Job] = []
    for job_dir in OUTPUT_DIR.iterdir():
        if not job_dir.is_dir() or job_dir.name in {"hf_cache", "api_test"}:
            continue
        transcript_path = job_dir / "transcript.txt"
        translated_path = job_dir / "translated_zh.txt"
        translated_audio = job_dir / "translated_zh.mp3"
        source_candidates = sorted(
            [path for path in job_dir.iterdir() if path.is_file() and is_source_audio(path)],
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        source_audio = source_candidates[0] if source_candidates else translated_audio
        if not source_audio.exists() or not transcript_path.exists():
            continue
        output_audio = translated_audio if translated_audio.exists() and translated_audio.stat().st_size > 0 else source_audio
        translated = translated_path if translated_path.exists() else None
        language = "unknown"
        if translated:
            language = "en"
        result = ProcessResult(
            source_audio=source_audio,
            transcript_path=transcript_path,
            translated_path=translated,
            output_audio=output_audio,
            language=language,
        )
        updated_at = max(path.stat().st_mtime for path in [source_audio, transcript_path, output_audio] if path.exists())
        restored.append(
            Job(
                id=job_dir.name,
                url=f"历史记录 / {job_dir.name}",
                status="done",
                stage="restored",
                message="已从本地输出目录恢复",
                progress=100,
                created_at=job_dir.stat().st_ctime,
                updated_at=updated_at,
                result=result,
                title=(
                    infer_title_from_audio(source_audio if source_candidates else None, job_dir.name)
                    if source_candidates
                    else infer_title_from_text(translated or transcript_path) or job_dir.name
                ),
                restored=True,
            )
        )
    with jobs_lock:
        for job in restored:
            jobs.setdefault(job.id, job)
    for job in restored:
        save_job(job)


def serialize_job(job: Job) -> dict:
    result = None
    if job.result:
        result = {
            "language": job.result.language,
            "output_audio": str(job.result.output_audio),
            "transcript_path": str(job.result.transcript_path),
            "translated_path": str(job.result.translated_path) if job.result.translated_path else None,
            "audio_url": url_for("job_file", job_id=job.id, kind="audio"),
            "transcript_url": url_for("job_file", job_id=job.id, kind="transcript"),
            "translation_url": url_for("job_file", job_id=job.id, kind="translation") if job.result.translated_path else None,
        }
    return {
        "id": job.id,
        "url": job.url,
        "title": job.title or job.url,
        "status": job.status,
        "stage": job.stage,
        "message": job.message,
        "progress": job.progress,
        "error": job.error,
        "restored": job.restored,
        "tts_speed": job.tts_speed,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "elapsed_seconds": round((job.updated_at if job.status in {"done", "failed"} else time.time()) - job.created_at),
        "result": result,
    }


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
        ordered = sorted(jobs.values(), key=lambda item: item.created_at, reverse=True)
        payload = [serialize_job(job) for job in ordered]
    return jsonify({"jobs": payload})


@app.post("/api/jobs")
def api_create_job() -> Response:
    if request.is_json:
        payload = request.get_json(silent=True) or {}
        url = str(payload.get("url") or "").strip()
        tts_speed = payload.get("tts_speed")
    else:
        url = (request.form.get("url") or "").strip()
        tts_speed = request.form.get("tts_speed")
    if not url:
        return jsonify({"error": "URL is required"}), 400
    job_id = create_job(url, tts_speed)
    with jobs_lock:
        job = jobs[job_id]
        payload = serialize_job(job)
    return jsonify({"job": payload}), 201


@app.post("/api/jobs/clear-finished")
def api_clear_finished_jobs() -> Response:
    with jobs_lock:
        removed = [job_id for job_id, job in jobs.items() if job.status in {"done", "failed"}]
        for job_id in removed:
            del jobs[job_id]
    delete_jobs_from_db(removed)
    return jsonify({"removed": removed})


@app.post("/api/jobs/<job_id>/retry")
def api_retry_job(job_id: str) -> Response:
    if request.is_json:
        payload = request.get_json(silent=True) or {}
        tts_speed = payload.get("tts_speed")
    else:
        tts_speed = request.form.get("tts_speed")
    if not retry_job(job_id, tts_speed):
        return jsonify({"error": "Job not found"}), 404
    with jobs_lock:
        payload = serialize_job(jobs[job_id])
    return jsonify({"job": payload})


@app.get("/api/health")
def api_health() -> Response:
    return jsonify(
        {
            "app": "bilibili-audio-web",
            "version": APP_VERSION,
            "whisper_model": MODEL_SIZE,
            "whisper_device": WHISPER_DEVICE,
            "whisper_compute_type": WHISPER_COMPUTE_TYPE,
            "translation_engine": os.getenv("TRANSLATION_ENGINE", "google"),
            "tts_engine": os.getenv("TTS_ENGINE", "edge"),
            "tts_voice": os.getenv("VOLCENGINE_TTS_VOICE_TYPE", "zh-CN-XiaoxiaoNeural"),
            "tts_speed": normalize_tts_speed(os.getenv("VOLCENGINE_TTS_SPEED", DEFAULT_TTS_SPEED)),
            "add_token_required": bool(os.getenv("LISTEN_LATER_ADD_TOKEN", "").strip()),
        }
    )


if __name__ == "__main__":
    init_db()
    load_jobs_from_db()
    restore_history_from_outputs()
    lan_ip = get_lan_ip()
    print(f"Local: http://127.0.0.1:{PORT}")
    print(f"Phone on same Wi-Fi: http://{lan_ip}:{PORT}")
    app.run(host=HOST, port=PORT, threaded=True)
