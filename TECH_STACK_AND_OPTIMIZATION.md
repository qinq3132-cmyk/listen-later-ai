# Bilibili 中文音频生成器技术栈与优化路线

## 1. 项目目标

本项目用于将 Bilibili 视频链接转换成可收听的中文音频。

当前能力：

- 输入 Bilibili 长链接或 `b23.tv` 短链接。
- 自动下载视频中的音频流。
- 自动识别音频语言。
- 如果是中文，直接输出原始音频。
- 如果是英文，先转写为英文文本，再翻译为中文文本，最后合成为中文语音 MP3。
- 提供本地网页界面，支持任务进度展示和音频下载。
- 对已下载过的原始音频进行缓存复用，避免重复下载。

## 2. 当前技术栈

### 2.1 后端服务

- Python 3.13
- Flask
- ThreadPoolExecutor

用途：

- Flask 提供本地 Web 服务。
- ThreadPoolExecutor 用于后台执行耗时任务，避免网页请求阻塞。
- 当前设置为 `max_workers=1`，也就是一次只处理一个视频，后续任务排队。

相关文件：

- `web_app.py`
- `start_web_app.bat`

### 2.2 视频/音频下载

- `yt-dlp`
- `ffmpeg`
- `imageio-ffmpeg`

用途：

- `yt-dlp` 负责解析 Bilibili 链接并下载最佳音频流。
- `ffmpeg` 负责音频抽取和 MP3 转码。
- `imageio-ffmpeg` 在系统没有安装 ffmpeg 时提供内置 ffmpeg。

当前下载策略：

```python
format = "bestaudio/best"
```

含义：

- 优先下载最佳音频流。
- 如果没有单独音频流，则选择可用媒体中的最佳格式。

针对 Bilibili 短链接，当前使用浏览器式请求头：

```text
User-Agent: Chrome-like User-Agent
Referer: https://www.bilibili.com/
```

这是为了解决 `b23.tv` 短链接可能返回 `HTTP 412 Precondition Failed` 的问题。

### 2.3 音频转写与语言识别

- `faster-whisper`
- Whisper model: 默认 `small`

用途：

- 将音频转写为文本。
- 自动检测音频语言，例如 `zh` 或 `en`。

当前缓存目录：

```text
outputs/hf_cache
```

这样可以避免模型默认写入用户目录时出现权限问题。

### 2.4 翻译

- `deep-translator`
- Google Translate 网页接口

用途：

- 将英文转写文本翻译成中文。

当前策略：

- 将长文本切分为较小片段。
- 每段最多约 1200 字符。
- 每段翻译失败后自动重试 3 次。

这样做是为了解决长文本请求 Google Translate 时可能出现的 SSL 中断、请求过长、限流等问题。

### 2.5 中文语音合成

当前采用两级方案：

1. 首选 `edge-tts`
2. 失败后使用 Windows 本地 `System.Speech`

#### Edge TTS

- Python 包：`edge-tts`
- 默认声音：`zh-CN-XiaoxiaoNeural`

优点：

- 音质自然。
- 中文朗读效果较好。

缺点：

- 依赖联网。
- 在某些网络环境下可能无法访问 `speech.platform.bing.com`。

#### Windows 本地 TTS 兜底

- PowerShell
- `.NET System.Speech.Synthesis.SpeechSynthesizer`
- 默认中文声音：`Microsoft Huihui Desktop`

优点：

- 可离线运行。
- 稳定，不依赖外部语音服务。

缺点：

- 音色较机械。
- 长文本合成体验一般。

### 2.6 前端界面

- 原生 HTML
- 原生 CSS
- Flask `render_template_string`

当前功能：

- 输入 Bilibili 链接。
- 显示任务状态。
- 显示进度条。
- 完成后提供在线播放和下载。
- 提供转写文本和译文文本下载。

当前页面刷新方式：

```html
<meta http-equiv="refresh" content="3">
```

也就是任务进行中时，页面每 3 秒自动刷新一次。

### 2.7 缓存机制

当前有两层缓存：

1. 当前任务目录中的原始 MP3 检查。
2. `outputs/download_cache.json` 全局下载缓存索引。

用途：

- 如果同一个链接之前已经下载过原始音频，再次提交时跳过下载。
- 直接从已有 MP3 开始转写、翻译或合成。

当前缓存主要解决：

- 重复下载 Bilibili 音频。
- 下载失败后重新提交造成浪费。

## 3. 当前处理阶段

### 阶段 1：任务提交

用户在网页中提交 Bilibili 链接。

使用技术：

- Flask route: `POST /submit`
- 后台任务队列：`ThreadPoolExecutor`

输出：

- 创建一个任务对象。
- 初始化状态、阶段、进度。

### 阶段 2：缓存检查

系统检查是否已有原始音频。

使用技术：

- 文件系统扫描
- JSON 缓存索引

检查对象：

- 当前任务目录中的 `.mp3`
- `outputs/download_cache.json`

如果命中：

- 跳过下载。
- 直接进入转写阶段。

如果未命中：

- 进入 Bilibili 下载阶段。

### 阶段 3：Bilibili 音频下载

系统使用 `yt-dlp` 下载最佳音频流。

使用技术：

- `yt-dlp`
- Bilibili extractor
- 浏览器式请求头
- 可选代理

输出：

- 原始音频 MP3。

### 阶段 4：音频抽取与转码

下载完成后转成 MP3。

使用技术：

- `ffmpeg`
- `imageio-ffmpeg`

输出：

- 192 kbps MP3 文件。

### 阶段 5：Whisper 转写与语言识别

系统将 MP3 输入 Whisper。

使用技术：

- `faster-whisper`
- Whisper `small` 模型

输出：

- `transcript.txt`
- 检测语言，例如 `en` 或 `zh`

### 阶段 6：语言分支

如果语言是中文：

- 直接返回原始 MP3。

如果语言是英文：

- 进入翻译阶段。

如果语言既不是中文也不是英文：

- 当前版本保留原始音频和转写文本，不自动翻译。

### 阶段 7：英文转中文

系统将英文文本分块翻译为中文。

使用技术：

- `deep-translator`
- Google Translate
- 文本分块
- 失败重试

输出：

- `translated_zh.txt`

### 阶段 8：中文语音合成

系统将中文译文合成为中文语音。

使用技术：

- 首选：`edge-tts`
- 兜底：Windows `System.Speech`
- 最终转 MP3：`ffmpeg`

输出：

- `translated_zh.mp3`

### 阶段 9：网页播放与下载

任务完成后，网页显示播放器和下载按钮。

使用技术：

- Flask `send_file`
- HTML `<audio controls>`

输出：

- 在线播放
- 下载 MP3
- 下载转写文本
- 下载中文译文

## 4. 当前进度展示方式

当前进度是阶段估算，不是每个底层组件的真实百分比。

大致分配：

```text
0-5%     创建任务、准备环境
5-25%    下载并抽取音频
25-70%   Whisper 转写
70-85%   翻译
85-98%   中文语音合成
100%     完成
```

下载阶段：

- 使用 `yt-dlp progress_hooks` 获得真实下载进度。

转写阶段：

- 使用 Whisper segment 的结束时间估算。

估算方式：

```python
percent = 30 + int(segment.end / duration * 40)
```

翻译阶段：

- 按文本分块数估算。

合成阶段：

- 当前主要是阶段提示，暂未提供真实 TTS 进度。

## 5. 后续体验优化方案

### 5.1 下载阶段优化

可选方案：

1. 更强缓存：按 BV 号或视频 CID 建立缓存，而不是只按输入链接。
2. 保存 yt-dlp metadata，记录标题、BV 号、CID、时长、音频路径。
3. 支持浏览器 Cookie 设置，处理需要登录的视频。
4. 支持自动更新 `yt-dlp`，适配 B 站接口变化。

推荐优先级：

1. BV 号级别缓存。
2. Cookie 配置入口。
3. yt-dlp 更新按钮。

### 5.2 转写阶段优化

可选方案：

1. 模型选择：
   - `tiny`：最快，质量最低。
   - `base`：速度快，质量一般。
   - `small`：当前默认，质量和速度折中。
   - `medium`：质量更好，CPU 很慢。
   - `large-v3`：质量最好，资源要求高。

2. GPU 加速：
   - 如果电脑有 NVIDIA GPU，可使用 CUDA。
   - 参数可切换为 `device="cuda"`。

3. 音频切片并行转写：
   - 将长音频切成多个片段。
   - 多线程或多进程转写。
   - 需要处理上下文连续性。

4. 使用云端 ASR：
   - OpenAI Whisper API
   - Azure Speech
   - Google Speech-to-Text
   - 阿里云/腾讯云语音识别

推荐优先级：

1. 在网页加入模型选择。
2. 加入 `tiny/base/small` 快速切换。
3. 如果有 GPU，再做 CUDA 加速。

### 5.3 翻译阶段优化

当前最大不稳定点是 Google Translate 网页接口。

可选方案：

1. 继续使用 Google Translate，但加强重试、代理、分块。
2. 接入 OpenAI API 进行翻译。
3. 接入 DeepL API。
4. 接入 Azure Translator。
5. 使用本地大语言模型翻译。

各方案比较：

#### Google Translate 网页接口

优点：

- 免费。
- 简单。

缺点：

- 稳定性一般。
- 容易 SSL 失败、限流或被网络阻断。

#### OpenAI API

优点：

- 翻译质量高。
- 可以保留语气、术语和上下文。
- 可以顺便做摘要、分段、去口语化。

缺点：

- 需要 API Key。
- 有调用成本。

#### DeepL API

优点：

- 翻译质量好。
- 稳定性比网页接口更高。

缺点：

- 需要 API Key。
- 对中文科技口语内容不一定总是最佳。

#### 本地大模型

优点：

- 数据不出本机。
- 可离线。

缺点：

- 需要较强硬件。
- 长文本速度较慢。

推荐优先级：

1. 增加 OpenAI 翻译后端选项。
2. 保留 Google Translate 作为免费默认方案。
3. 增加翻译失败后手动重试功能。

### 5.4 TTS 阶段优化

可选方案：

1. Edge TTS
2. Windows 本地 TTS
3. OpenAI TTS
4. Azure Neural TTS
5. ElevenLabs
6. 本地 TTS 模型，例如 ChatTTS、CosyVoice、GPT-SoVITS

#### Edge TTS

优点：

- 音质不错。
- 免费或低成本。

缺点：

- 依赖网络。
- 访问 Bing 语音服务可能失败。

#### Windows 本地 TTS

优点：

- 离线稳定。

缺点：

- 音色机械。

#### OpenAI TTS / Azure Neural TTS

优点：

- 音质更自然。
- 稳定性更好。

缺点：

- 需要 API Key。
- 有成本。

#### 本地 TTS 模型

优点：

- 可离线。
- 可定制音色。

缺点：

- 部署复杂。
- 对显卡和环境要求较高。

推荐优先级：

1. 增加 TTS 引擎选择。
2. 增加语速、音色选择。
3. 如追求收听体验，优先接入 OpenAI TTS 或 Azure TTS。

### 5.5 Web 界面优化

可选方案：

1. 将自动刷新改为 AJAX 轮询。
2. 使用 Server-Sent Events 实时推送进度。
3. 使用 WebSocket 实时推送进度。
4. 增加任务历史列表。
5. 增加取消任务按钮。
6. 增加失败后从某一阶段重试。
7. 增加模型、翻译引擎、TTS 引擎选择。

推荐优先级：

1. AJAX 轮询替代 meta refresh。
2. 增加任务历史持久化。
3. 增加失败重试按钮。
4. 增加用户可配置参数。

### 5.6 手机使用体验优化

当前手机使用方式：

- 电脑运行服务。
- 手机和电脑处于同一网络。
- 手机浏览器访问电脑 IP 和端口。

进一步优化方案：

1. iOS 快捷指令
   - 分享 B 站链接到快捷指令。
   - 快捷指令请求：

```text
http://电脑IP:7860/add?url=视频链接
```

2. Android Tasker 或 Automate
   - 分享链接后自动发送 HTTP 请求到本地服务。

3. Telegram Bot
   - 把 B 站链接发给机器人。
   - 机器人调用本地或云端服务生成音频。

4. 微信/企业微信机器人
   - 更贴近日常使用。
   - 实现复杂度比 Telegram 高。

5. 部署到云服务器
   - 手机无需和电脑同一网络。
   - 可以随时提交链接。

6. 打包成桌面应用
   - 使用 PyInstaller 或 Electron。
   - 双击启动，减少命令行操作。

7. 打包成手机 App
   - 需要后端服务配合。
   - 单纯手机本地运行 Whisper/TTS 成本较高，不推荐作为第一步。

推荐优先级：

1. iOS 快捷指令或 Android 自动化。
2. 桌面端一键应用化。
3. 云端服务或机器人。

### 5.7 稳定性与任务恢复优化

可选方案：

1. 任务状态写入 JSON 或 SQLite。
2. 服务重启后恢复历史任务。
3. 每个阶段的产物都可复用。
4. 翻译失败后只重试失败分块。
5. TTS 失败后只重试语音合成阶段。
6. 增加日志文件。

推荐优先级：

1. SQLite 任务表。
2. 阶段产物复用。
3. 失败阶段重试。

### 5.8 数据结构优化

当前主要依赖文件目录和简单 JSON 缓存。

后续可改为 SQLite：

建议字段：

```text
jobs
- id
- input_url
- canonical_url
- bv_id
- title
- status
- stage
- progress
- language
- source_audio_path
- transcript_path
- translation_path
- output_audio_path
- created_at
- updated_at
- error
```

优势：

- 任务历史更清晰。
- 缓存命中更可靠。
- 可以支持重试和检索。

## 6. 推荐的下一阶段开发路线

### 第一阶段：增强稳定性

- 改成 BV 号级别缓存。
- 增加任务历史持久化。
- 增加失败后从翻译或 TTS 阶段重试。
- 增加日志文件。

### 第二阶段：优化用户体验

- AJAX 实时进度替代页面刷新。
- 增加模型选择。
- 增加 TTS 音色和语速选择。
- 增加完成后自动播放。

### 第三阶段：优化翻译和语音质量

- 接入 OpenAI 翻译。
- 接入 OpenAI TTS 或 Azure Neural TTS。
- 支持摘要版音频，而不是只做全文翻译朗读。

### 第四阶段：手机转发工作流

- 增加 `/add?url=...` 的稳定接口。
- 配置 iOS 快捷指令或 Android 自动化。
- 后续可升级为 Telegram/微信机器人。

## 7. 当前方案的优缺点

### 优点

- 本地运行，数据主要保留在本机。
- 不需要搭建服务器。
- 已支持 Bilibili 链接、短链接、音频抽取、英文翻译和中文合成。
- 有基础网页界面和进度展示。
- 已加入原始音频缓存，避免重复下载。

### 缺点

- 翻译依赖 Google Translate 网页接口，稳定性有限。
- Edge TTS 依赖网络，可能被阻断。
- CPU 转写长音频较慢。
- 当前任务状态未持久化，服务重启后网页任务列表会丢失。
- 手机访问依赖电脑开机并运行服务。

## 8. 总结

当前版本已经具备一个完整的本地 MVP 流水线：

```text
Bilibili 链接
  -> yt-dlp 下载音频
  -> ffmpeg 转 MP3
  -> faster-whisper 转写并识别语言
  -> 中文直接输出 / 英文翻译
  -> TTS 生成中文 MP3
  -> Web 页面播放和下载
```

后续最值得优先优化的是：

1. 翻译服务稳定性。
2. 任务状态持久化。
3. 手机分享入口。
4. 更自然的中文 TTS。
5. 更清晰的实时进度和失败重试体验。
