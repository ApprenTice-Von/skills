# Skills 架构瘦身、缺陷修复与测试精简开发计划

状态：已完成（2026-12-26 归档）

本文档记录全部 5 个 Skill 的架构瘦身、缺陷修复、测试精简及最终验收结果，供后续维护查阅；当前生产行为以各 Skill 目录内的 `SKILL.md`、`README.md` 与 `references/` 为准。

## 一、仓库前提与已确认的边界决策

本仓库存放个人使用的 Agent Skills（Python 3.12 + `uv`，Windows 运行环境），无历史版本向后兼容需求（`audio-transcribe-contract==0.6.0` 公开两文件合同除外）。实施中必须保持**各 Skill 独立分发、不依赖相邻目录关系**的前提。以下决策已最终拍板，直接遵循：

1. **总原则（主动契约调整）**：主动放宽面向多进程并发与极端防御的重型保护（文件锁、私有恢复层、重型日志劫持等），仅保留单写入者临时文件原子替换，并同步更新各 Skill 文档与测试。
2. **`audio-transcribe`**：
   - 在隔离环境实测通过后，移除未使用的 `librosa` 与 `soundfile` 依赖。
   - 移除 `scripts/input_cache.py`，缓存命中时直接比对原文件 SHA-256 与请求参数，**信任 `manifest.json` 中的 `sample_count`/`duration`（跳过重新解码音频）**。
   - `benchmark/` **保留核心 CER/WER 评分、耗时/RTF/显存统计、公版样本制备与固定参考文本**，移除硬件指纹锁、自定义持久 RPC 协议、重型续跑校验器与参考文本审计脚手架。
3. **`bili-audiosummary`**：移除 `.superseded` 旧总结归档与 `job_lock` 文件锁；发起重总结时**直接删除旧总结文件**，防止完成检查误把旧文件当成新结果通过。
4. **`subtitle-creator`**：放宽“严格等长且固定标点才能切分”的保守限制（同时必须保留既有等长替换快速路径避免退化）。

> 实施建议：建议按「基础设施 → 单 Skill 逐个收口」分批提交。注意 `skills/AGENTS.md` 中的 Windows 测试环境要求：Pytest 须在沙箱外执行，并通过 `--basetemp` 与 `-o cache_dir=...` 指向仓库 `.cache/test-runs/<run-id>/<skill>/` 独立目录。

---

## 二、跨 Skill 基础设施瘦身

适用范围：`audio-transcribe`、`bili-audiosummary`、`subtitle-creator`。由于各 Skill 需保持独立分发，允许保留极简、稳定的独立副本（如 ~40 行 `runtime_paths.py` 与简短 `.bat`），但需将当前 ~370 行且已漂移的重量级设施做第一性原理瘦身：

### 1. 收敛三份漂移的 `scripts/process_logging.py`

- **目标**：将三份各自约 363–399 行的自定义日志框架精简为 ~60–80 行标准 `logging` + 简单 `subprocess.run` 辅助。
- **具体动作**：
  - 用标准库 `logging.captureWarnings(True)` 替代全局 `warnings.showwarning` monkey-patch 及当前用于转发 `py.warnings` 的 `ForwardingHandler`（注意 `ForwardingHandler` 当前承担警告转发职责，需随警告机制整体替换而非裸删）。
  - 移除单例 `LoggingSession` 状态机、生产零调用的 `exception()` 辅助及 `TerminalFilter`/`ConsoleFilter` 复杂分流。
  - 确保依赖检查报告落盘（若保留）使用唯一文件名与隔离临时文件，避免同路径写冲突。

### 2. 移除两份 `contract_check.py` 与运行时依赖 `packaging>=24`

- **涉及文件**：
  - `bili-audiosummary/pyproject.toml`、`scripts/contract_check.py`、`scripts/check_dependencies.py`、`scripts/setup/bootstrap.py`、`tests/test_contract_check.py`
  - `subtitle-creator/pyproject.toml`、`scripts/contract_check.py`、`scripts/check_dependencies.py`、`scripts/setup/bootstrap.py`、`tests/test_contract_check.py`
- **具体动作**：
  - 直接在 `check_dependencies.py` **及两处 `scripts/setup/bootstrap.py`** 中以轻量内联检查替代 `python -m scripts.contract_check`：`import audio_transcribe_contract` 并核对 `PUBLIC_SCHEMA_VERSION == 6` 及核心导出符号（`load_result`、异常类等）可用。
  - 删除两份 `contract_check.py`、`test_contract_check.py`、运行时依赖 `packaging>=24`，以及 `subtitle-creator/scripts/check_dependencies.py` 中重复的 `python -c "import audio_transcribe_contract..."` 子进程探针。
- **护栏**：严禁只改 `check_dependencies.py` 而遗漏 `bili-audiosummary/scripts/setup/bootstrap.py` 与 `subtitle-creator/scripts/setup/bootstrap.py`（两者当前直接调用 `scripts.contract_check`）。

### 3. 精简依赖自检、Windows 无效目录 `fsync` 与启动器笛卡尔积测试

- `audio-transcribe/scripts/check_dependencies.py`：当前正常环境因独立探针 + `torchaudio` 间接导入共在 4 个独立 Python 进程中冷加载 `torch`；合并为单次探测子进程（在子进程内按模块 `try/except` 依次导入并收集各模块状态、CUDA/BF16 与 transformers 版本，既消除 4 次冷启动又保留单模块错误定位），同时主动移出生产请求入口（`pipeline.py` / `batch.py`）重读 `pyproject.toml` 的 `verify_contract()`。
- **删除 Windows 必败目录 `fsync` 块**：清理 5 处原子写路径中的 `os.open(path.parent, os.O_RDONLY)` + `os.fsync` + `except OSError: pass`（Windows Python 3.12 对目录 `os.open` 恒抛 `PermissionError`）：
  - `audio-transcribe/scripts/io_utils.py`
  - `bili-audiosummary/scripts/utils.py`（2 处：`write_json_atomic` 与 `write_text_atomic`）
  - `subtitle-creator/scripts/subtitle_job.py`、`scripts/generate_subtitle.py`
  - **护栏**：删除目录 `os.open` 时保留文件级 `flush()` + `os.fsync()`。
- 删除 2 处非 Windows `fcntl` 锁分支（`audio-transcribe/scripts/artifacts.py`、`bili-audiosummary/scripts/summary_job.py`）与 2 处 Python <3.12 兼容垫片 `_is_junction`（`bili-audiosummary/scripts/remove_summary_job.py`、`subtitle-creator/scripts/remove_subtitle_job.py`，直接调用原生 `Path.is_junction()`）。
- 将 `bili-audiosummary/tests/test_windows_launchers.py` 与 `subtitle-creator/tests/test_windows_launchers.py` 各 120 组合（`2×3×4×5`）的真实 `cmd.exe` 笛卡尔积压减为 ~8–10 个覆盖空格、尾反斜杠、特殊字符与传参方式的正交边界用例；`bili-audiosummary` 参照 `subtitle-creator` 移除 `scripts/setup/environment.py` 中冗余的子进程 Python 版本探测。

---

## 三、`audio-transcribe` 改造计划

### 3.1 移除 `input_cache`、私有 `workspace` 恢复层与文件锁（主动契约调整）

- **涉及文件**：`scripts/input_cache.py`、`scripts/artifacts.py`、`scripts/pipeline.py`、`scripts/batch.py`、`scripts/transcribe.py`、`scripts/io_utils.py`、`tests/test_public_artifacts.py`。
- **实施方案**：
  - 保持公开两文件合同（`audio-transcribe-contract==0.6.0` 的 `manifest.json` + `transcript.json`）不变。
  - 删除 `scripts/input_cache.py`：缓存查找时直接计算原音频 SHA-256 并比对请求参数，命中则直接信任 `manifest.json` 中的 `sample_count`/`duration` 与正文校验结果（免重新解码音频）。
  - 删除私有 `workspace/result.json` 快照恢复层（同步移除 CLI / `BatchReport` 可见的 `restored` 状态与字节级精确恢复分支）、`result_lock` 文件锁及 `.publication-*` 暂存二次回读回滚逻辑；未命中或缓存损坏时直接推理，随后原子写 `transcript.json` 再原子写 `manifest.json`。

### 3.2 实测并移除未使用依赖 `librosa` 与 `soundfile`

- **涉及文件**：`audio-transcribe/pyproject.toml`、`audio-transcribe/uv.lock`。
- **实测与实施结论**：已在干净隔离虚拟环境（去掉 `librosa` 与 `soundfile` 重新 `uv sync --python 3.12 --no-dev --extra cuda`，确认 `librosa`/`soundfile`/`scipy` 均未安装）实测 `cohere-nano`（CPU FP32）与 `cohere`（CUDA 12.6 BF16）对真实中英文 10s 音频的完整 `run_transcribe` + `load_result` 链路，退出码均为 `0` 且正常输出分段、时间戳与语种。确认无隐藏引用后，已从 `pyproject.toml` 移除 `librosa` 与 `soundfile` 并重锁 `uv.lock`（移除含 `scipy`/`scikit-learn`/`numba`/`llvmlite` 在内的 17 个传递包）。

### 3.3 清理死代码、简化对齐与合并 `scripts/setup/`

- 删除真正无引用的符号：`scripts/asr/alignment.py` 中的 `TranscriptWord` 与 `CleanupReport.validate()`；将仅 15 行的 `scripts/model_artifacts.py` 合并进 `scripts/model_identity.py`。
- 内联薄包装 `load_verified_result`（`scripts/artifacts.py`）至其两处调用点（`scripts/pipeline.py`、`scripts/artifacts.py`），**保留调用点所需的正文摘要校验**；将 `AlignmentEndOutOfBoundsError` 按需合并至 `AlignmentContractError`（同步更新 `alignment.py` 抛出点）。
- 主动收缩至 Cohere 专用边界：清理 `alignment.py` 中 Cohere 恒为 `None` 的 `probability` 聚合逻辑与 `import_compat.py` 中的 `k2` 诊断规则；消除成功转写路径上紧邻重复的 `validate_alignment` 扫描。
- 将 `scripts/setup/` 下 5 个模块（`bootstrap.py`、`environment.py`、`install_core.py`、`install_model.py`、`download_models.py`）合并为清晰的单模块/两入口脚本，**保留“环境同步 (`setup_windows.bat`)”与“独立模型安装”两个命令入口**以及模型下载暂存校验；避免在 `uv sync` 前顶层导入尚未安装的依赖，在已安装环境中直接进程内调用 `huggingface_hub.snapshot_download`。

### 3.4 瘦身 `benchmark/` 并精简测试套件

- **必须保留的核心测量与生成逻辑**：
  - `benchmark/metrics.py`：中英文 NFKC 归一化、CER/WER 编辑距离与标点统计；
  - `benchmark/cohere.py`：解码/切片/推理阶段耗时与 CUDA 显存统计；
  - **正式 wall time 与 RTF 计算**：当前位于 `benchmark/worker.py:108–134`（不在 `cohere.py`），**移除 `worker.py` 时必须将计时与 RTF 计算迁出至主 runner**；
  - `benchmark/prepare_audio.py`：4/16/64 分钟公版样本制备（保留 `benchmark` 依赖组中的 `faster-whisper` 专用于 Silero VAD 切点制备）；
  - `benchmark/references/` 固定参考文本及 `benchmark/reference.py:260–303` 的累积参考文本构造逻辑；
  - `benchmark/report.py:367–467` 的 JSON/Markdown 汇总输出。
- **移除的外围脚手架与残留**：
  - 移除 `benchmark/runner.py` 中的跨机硬件指纹锁（`winreg`/`GlobalMemoryStatusEx`/`nvidia-smi`）；
  - 移除 `benchmark/worker.py` 的自定义 `@@benchmark-worker@@` 持久子进程 RPC 协议，改为按模型顺序进程内加载/释放（或简单单次调用）；
  - 移除 `benchmark/report.py` 中的断点续跑强反序列化校验器与旧时代字段拒绝分支（`mode`、`output_comparison`、`peak_rss_bytes` 等）；
  - 移除 `benchmark/reference.py` 中对仓库固定参考文本的底层字节/BOM/symlink/多层 SHA-256 审计层及对应重型测试；
  - 解耦生产 `scripts/asr/cohere.py` 中的 `TranscriptionTrace` 非异常双轨控制流（benchmark 自行捕获异常/统计诊断，不改变生产推理异常路径）。
- **测试精简护栏**：删除白盒调用次数计数、日志顺序 hook 与纯静态文本镜像测试，但保留发布失败、身份隔离、CPU/CUDA extra 互斥及下载失败恢复等有效行为测试。
- **延后项（本次不动）**：`packages/audio-transcribe-contract` 内部 `_validate_shape` 与手写结构校验的局部重复及 `vad_parameters: {}` 留待下次合同大版本升级（schema 7）处理。

---

## 四、`bili-audiosummary` 改造计划

### 4.1 修复明确实现缺陷

1. **SRT 解析与轻微重叠容忍（主动契约调整）**（`scripts/subtitle_transcript.py`）：
   - 分块正则改为 `re.split(r"\r?\n[ \t]*\r?\n+", ...)`，修复含空格空行导致两条字幕粘连的问题；时间戳同时支持 `,`/`.` 毫秒与行尾附加属性。
   - 收窄本文件内 `probe_srt` 的异常捕获范围至 `(OSError, UnicodeDecodeError, ValueError)`（保留重抛 `PermissionError`）。
   - 对轻微时间戳重叠执行 `start = max(start, previous_end)` 夹紧，**必须处理退化反例**：若后一条完全落入前一条区间（如 `0→2` 后接 `1.99→1.995`），夹紧后 `end <= start`，此时应丢弃或合并该条文本到前一条而非输出倒置时间戳。
2. **修复中文拼接误插 ASCII 空格（两处同步改）**：
   - `scripts/subtitle_transcript.py`（L44–47）：同一 cue 内多行拼接，对 CJK 字符相邻及标点前不插空格；
   - `scripts/transcript_output.py`（L62–72）：跨 segment 拼接同理，仅在拉丁字母/数字词间插空格。
3. **修复 URL 规范化与提取漏洞（三处同步核查）**：
   - `scripts/utils.py`：`/list/watchlater` 兼容无尾斜杠并保留 `?p=`；仅对 `parts.path` 做 BV 正则，避免误匹配 query 参数中的 `/video/BV...`；收窄 `resolve_ffmpeg_binaries_location` 的裸 `except Exception` 以暴露真实 `ffmpeg.init()` 错误。
   - `scripts/run_pipeline.py`（`_video_id_from_normalized_url`）与 `scripts/fetch_audio.py`：同步限制仅从 `parts.path` 提取视频 ID。
4. **改善失败诊断、前置重定向状态检查与持久化总结语言**：
   - `scripts/run_pipeline.py`：`_failed_job` 在维持现有 `stage`/`type` 与脱敏原则前提下，让持久化 `error.message` 区分受控常见错误（Cookie 412、缺 ffmpeg、文件/网络异常摘要）；当 `yt-dlp` 返回不同 `video_id` 时，在写入目标目录资源前检查目标 job 是否已处于 `prompt_ready`/`complete`/`needs_transcription` 并清理临时空目录。
   - `scripts/run_pipeline.py`、`scripts/summary_prompt.py`、`scripts/continue_summary.py`：首次创建 prompt 与续跑两条路径均将已确定的 `summary_language` 直接写入 `summary_job.json`，移除从文件名反推语言的逻辑。

### 4.2 移除已确认简化项、演进残留与冗余测试（主动契约调整）

- 移除 `.superseded` 旧总结事务归档与全部 4 处 `job_lock` 入口（`prepare_audio.py`、`continue_summary.py`、`complete_summary.py`、`run_pipeline.py`）；**在发起重总结时直接删除旧总结文件**，确保 `complete_summary` 不会把未更新的旧总结误判为有效结果。
- 收缩未文档化接口与残留：删除 `scripts/manifest_io.py`、`subtitle_transcript.py` 独立 CLI、`fetch_audio.py` 写入无人读取的 `resource/metadata.raw.json` 与违背文档的 `--playlist` 参数、`pyproject.toml` dev 组未用的 `pyyaml` 与 `check_dependencies.py` 中的 `"providers": {}`。
- 退场 74 行的独立 CLI 模块 `scripts/validate_summary.py`，将其约 10 行核心校验内联进 `scripts/complete_summary.py`；抽取统一分段校验、ffmpeg 解析、`remove_summary_job` 复用 `summary_job.require_configured_job_path` 与 `VIDEO_ID_PATTERN`、`write_json_atomic` 委托 `write_text_atomic`。
- 清理测试：删除 10 处被 `conftest.py` 环境变量架空的无效 `SKILL_ROOT` monkeypatch（分布于 `test_validate_summary.py`、`test_remove_summary_job.py`、`test_complete_summary.py`、`test_continue_summary.py`）、`test_run_pipeline.py` 重复 autouse fixture、旧模板校验残留用例及全 Mock `test_setup_setup.py` 调用序断言。

---

## 五、`subtitle-creator` 改造计划

### 5.1 简化持久化布局（主动契约调整）

- **涉及文件**：`scripts/subtitle_job.py`、`scripts/bind_transcription.py`、`scripts/transcript.py`。
- **实施方案**：将本地基准与工作副本固定为 `<job_dir>/normalized_transcript.before_correction.json`（或统一简名）与 `<job_dir>/normalized_transcript.json`，编辑/重置直接单文件原子替换工作副本并更新 `subtitle_job.json`；移除随机 `transcript-<uuid>/` 子目录、`_create_snapshot_directory`、`_cleanup_transcript_files` 及异常后回读 `subtitle_job.json` 保留双份快照的状态机（单人串行工具中断后重新执行或重新绑定即可）。

### 5.2 调整短段告警策略并放宽校正后切分限制（主动契约调整）

- **涉及文件**：`scripts/subtitle_rendering.py`。
- **短段告警调整**：在 `rendered_subtitle_segments` 中，仅当原段达到需切分阈值（对齐现行非空白码点数 `>= target_chars` 或时长 `>= target_seconds` 规则）且无法细分时才计入 `fallback` 并输出警告（同步更新 `SKILL.md` 与 `references/SUBTITLE-RENDERING.md`）。
- **放宽切分算法规格与防退化护栏**：
  1. **保留原等长替换快速路径**：原 `_correction_keeps_offsets` 支持等长替换（例如 `甲乙 → 丙丁` 仍按原偏移切分），必须作为第一优先分支保留，避免纯改字场景退化。
  2. **非等长校正的保守确定锚点映射**：对增删改字或标点变动的校正，仅把能唯一确定对应关系的基准切点映射到校正文本（对重复字如 `甲甲甲 → 甲甲` 等存在歧义的局部区间保守跳过不猜测时间；新增标点归属前一条字幕）。
  3. **同步扩展 `_split_segment()`**：当前实现依赖稠密连续的 `offsets[i]..offsets[i+1]`，必须重构为支持基于“已映射的稀疏候选切点列表”按停顿与字数/时长阈值切分，保证文本完整无丢字。

### 5.3 去重与测试清理

- 按命令路径消除冗余读盘/哈希/校验：消除 `validate_job` 与 `validate_job_identity` 重复的 4 字段校验及双重 `validate_segment_timeline`、`_load_bound_baseline` 二次读盘、`edit`/`reset` 发布后重读哈希、`generate_subtitle` 与渲染函数的重复 `compare_normalized_correction`，以及 `transcript.py` `reset --id all` 写日志时的额外读盘。
- 将多态 `transcript.operate()` 拆分为 `show_segments`、`edit_segments`、`reset_segments` 三个独立函数，移除 37 行 `@overload` 与 CLI/业务双层参数校验；统一原子写、JSON 序列化格式、正则常量与 CLI 样板。
- 清理死代码（`subtitle_job.py` 的 `SKILL_DIR` 等）与测试残留（`test_check_dependencies.py` 的 `_ffmpeg_checks`、`test_runtime_data.py` 的 `"providers": {}`、`test_transcript.py` 的白盒读写/哈希次数断言与 Windows 不可达 `directory_sync` 分支），合并重复的 `test_transcript_reset.py`。

---

## 六、`subscription-orchestrator` 与 `article-format-correction` 改造计划

### 6.1 `subscription-orchestrator`（`scripts/orchestrator.py`）

- **修复限额误判**：`classify_quota_error` 仅在 `completed.returncode != 0` 时生效，收紧全部过宽正则（`\b429\b` 需附带 HTTP/status/error/Too Many Requests 上下文，收紧裸 `rate limit`/`quota exceeded` 等避免正文代码误触发），优先匹配 `stderr` 与末尾错误段同时保留真实 stdout 限额识别。
- **修复 `find_executable`**：默认 `shutil.which` 调用传入 `path=env_map.get("PATH")`（**兼容测试注入的单参数 `which` 回调**，或同步更新测试签名）；当 `ORCHESTRATOR_CODEX_BIN`/`ORCHESTRATOR_AGY_BIN` 非空但文件不存在时直接报 `OrchestratorError`，不再静默回退。
- **对齐计费 API Key 屏蔽契约**：修改 `build_child_env` 及全部 5 处调用点（`probe_codex`、`probe_agy`、`run-codex`、`codex-imagegen`、`run-agy`），默认忽略大小写统一剔除全部 `BILLING_ENV_KEYS`（`OPENAI_API_KEY`、`GEMINI_API_KEY`、`GOOGLE_API_KEY`），对齐 `README.md`。
- **修复参数校验、超时现场与精简透传封装**：
  - 将 `run-codex --sandbox` 默认值改为 `None`（非 review 模式解析时再回落 `read-only`），使 `review=True` 能准确识别并拒绝用户显式传入的 `--sandbox` 及 `--image`。
  - 保留自定义 model slug 路径上的 `--effort max` 透传（不误删）。
  - `probe` 与委派执行两条 `TimeoutExpired` 路径均兼容 `bytes`/`str`/`None` 输出截断后的已产生 `stdout`/`stderr`。
  - 将冷门上游 CLI 参数收敛为统一 `-- <extra_args>` 透传，合并 `probe_*` 与 `main()` 重复样板；8000 字符双路径因本次在 Antigravity 会话内执行、避免递归调用 `agy -p` 与消耗额度，已保留现有安全双路径。

### 6.2 `article-format-correction`（`scripts/check_format.py`）

- **修复行内公式与链接解析顺序**：重构行内代码、URL、行内公式 `$...$` 与 Markdown 链接的掩码次序，避免 `$dp[i](j)$` 被误报 `link-angle-brackets`，同时保证含 `$` 的 URL（如 `[a](https://example.com/$1)`）与链接文本中的公式不互相干扰。
- **修复展示公式闭合与同行正文漏检**：`_collect_display_math_lines` 在 `in_block` 为真时支持行尾 `$$` 闭合；对单行 `$$...$$ 正文` 不再翻转进入永久多行块，也不再整行跳过以正常检查同行正文。
- **修复英文句末专有名词漏报与清理死代码**：同时修正 `PROPER_NOUN_TOKEN_RE` 的主体与结尾否定前瞻，仅允许词内点号（保留 `Node.js` 与路径/文件名边界，修复 `github.`/`python.` 漏报）；删除未使用的 `CJK_RE`、`_mask_inline_code` 无用返回值 `spans` 与等价条件 `or len(stripped) == 2`。
- **已确认并补齐 Step 9（`no-space-fullwidth`）**：通过区分内容占位符（`CONTENT_PLACEHOLDER`，覆盖行内代码、行内/单行展示公式、Markdown 链接/图片目标及裸 URL）与结构占位符（`STRUCTURAL_PLACEHOLDER`，覆盖行首 Markdown 结构前缀与 HTML 标签），将行内代码、公式、链接/图片及裸 URL 紧邻全角标点的多余空格（如 `` `Python` 。``、`「 `Python` 」`、`$x$ ，$y$`、`[示例](<url>) 。`）纳入报错，同时继续豁免行首结构前缀（`- `、`> `、`# `、`1. `）、HTML 标签与表格竖线 `|`。

---

## 七、验证方式与常驻文档同步

1. **各 Skill 单测与静态检查**（Windows 下须在沙箱外执行 Pytest，指定独立 `.cache/test-runs/<run-id>/<skill>/`）：

   ```powershell
   # 在对应 Skill 目录下执行
   uv run --no-sync python -m pytest --basetemp ..\.cache\test-runs\<run-id>\<skill>\tmp -o cache_dir=..\.cache\test-runs\<run-id>\<skill>\pytest
   uv run --no-sync ruff check .
   uv run --no-sync pyright
   ```

2. **仓库级文档结构与链接检查**（根目录执行）：

   ```powershell
   uv run --script .github/scripts/check_docs.py
   ```

3. **需同步的常驻文档**：各 Skill 的 `SKILL.md`、`README.md` 与 `references/`（含 [audio-transcribe/references/ARCHITECTURE.md](../../audio-transcribe/references/ARCHITECTURE.md)、[audio-transcribe/references/ERROR-HANDLING.md](../../audio-transcribe/references/ERROR-HANDLING.md)、[audio-transcribe/benchmark/README.md](../../audio-transcribe/benchmark/README.md)、[bili-audiosummary/references/ARCHITECTURE.md](../../bili-audiosummary/references/ARCHITECTURE.md)、[bili-audiosummary/references/OPERATIONS.md](../../bili-audiosummary/references/OPERATIONS.md)、[subtitle-creator/references/ARCHITECTURE.md](../../subtitle-creator/references/ARCHITECTURE.md)、[subtitle-creator/references/SUBTITLE-RENDERING.md](../../subtitle-creator/references/SUBTITLE-RENDERING.md)、[subscription-orchestrator/README.md](../../subscription-orchestrator/README.md)）。

## 八、最终验收记录（2026-12-26）

全部 5 个 Skill 已完成改造、文档同步、跨 Skill `scripts/process_logging.py` 一致性核查与独立验证（均在独立 `.cache/test-runs/` 下执行并已清理，未触碰 `packages/audio-transcribe-contract/`）：

| Skill | Pytest | Ruff check / format | Pyright | 备注 |
| --- | ---: | --- | --- | --- |
| `audio-transcribe` | 400 passed | 通过 | 0 errors | 隔离实测确认移除 `librosa`/`soundfile`；`process_logging.py` 126 行 |
| `bili-audiosummary` | 258 passed | 通过 | 0 errors | `process_logging.py` 134 行；`test_windows_launchers.py` 压减至 10 用例 |
| `subtitle-creator` | 272 passed | 通过 | 0 errors | `process_logging.py` 95 行；保留等长快速路径与稀疏确定切点 |
| `subscription-orchestrator` | 38 passed | 通过 | 0 errors | 5 处调用点统一屏蔽计费 Key；保留 8000 字符安全双路径 |
| `article-format-correction` | 15 passed | 通过 | 0 errors | 含已确认补齐的 Step 9 内容/结构占位符区分检查 |

- 仓库级文档检查：`uv run --script .github/scripts/check_docs.py` 全仓通过，0 issues。
