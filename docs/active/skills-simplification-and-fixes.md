# Skills 架构瘦身、缺陷修复与测试精简计划

状态：进行中（已结合第二视角核查完成修订，待分阶段实施）

本工作文档记录基于第一性原理审查、跨模型核查及最终决策确认的跨 Skill 瘦身方案与缺陷修复项。实施过程中保持各 Skill 独立使用、不依赖相邻目录关系的前提；标记为「主动契约调整」的条目需同步更新各 Skill 常驻文档与测试。

## 已确认的边界决策

- **总原则（主动契约调整）**：主动放宽面向多进程并发与极端防御的重型保护（文件锁、私有恢复层等），仅保留单写入者临时文件原子替换，并同步更新文档与测试。
- **`audio-transcribe`**：
  - 在隔离环境实测无用后移除 `librosa` / `soundfile` 及其间接依赖。
  - 移除 `input_cache.py`，缓存命中时直接比对原文件哈希与请求参数并信任 `manifest.json` 中的音频长度（跳过重新解码）。
  - `benchmark/` 保留核心 CER/WER 计算、耗时/RTF/显存测量、公版样本与固定参考文本，移除重型外围脚手架与旧残留。
- **`bili-audiosummary`**：移除 `.superseded` 旧总结归档与 `job_lock` 文件锁；发起重总结时**直接删除旧总结文件**，防止完成检查误把旧文件当成新结果。
- **`subtitle-creator`**：放宽“严格等长且固定标点才能切分”的保守限制（同时保留既有等长替换路径避免退化）。

## 一、跨 Skill 基础设施瘦身（保持独立分发）

适用范围：`audio-transcribe`、`bili-audiosummary`、`subtitle-creator`。

1. **收敛三份漂移的 `process_logging.py`**
   - 将各自 ~370 行的自定义日志框架精简为 ~60-80 行标准 `logging` + 简单子进程辅助：用 `logging.captureWarnings(True)` 替代全局 `warnings.showwarning` 劫持及当前承担警告转发的 `ForwardingHandler`，移除单例会话状态机与生产零调用的 `exception()`，同时确保检查报告文件名与临时文件隔离。
2. **移除冗余 `contract_check.py` 与运行时依赖 `packaging>=24`（同步更新 `setup/bootstrap.py`）**
   - 涉及 `bili-audiosummary` 与 `subtitle-creator` 的 `check_dependencies.py` **及各自的 `scripts/setup/bootstrap.py`**（两者均直接以子进程运行 `scripts.contract_check`）。
   - 在两处检查与安装验证中直接 `import audio_transcribe_contract` 并核对 `PUBLIC_SCHEMA_VERSION == 6` 与核心导出符号可用性，移除独立 `contract_check.py`、`test_contract_check.py`、运行时依赖 `packaging>=24` 及 `subtitle-creator` 重复的子进程导入探针。
3. **精简依赖自检与纯 Windows 兼容残留**
   - `audio-transcribe/scripts/check_dependencies.py` 合并为单次导入探测子进程（当前正常环境因含 `torchaudio` 间接导入共在 4 个独立进程中加载 `torch`；在单进程内按模块捕获结果以保持清晰诊断），并主动移出生产入口每请求一次读 `pyproject.toml` 的 `verify_contract()`。
   - 删除原子写路径（三 Skill 共 5 处）中在 Windows 必然抛出 `PermissionError` 的目录 `os.open(..., os.O_RDONLY)` + `os.fsync` 静默块（保留文件级 `flush`/`os.fsync`），删除 2 处 `fcntl` 分支及 2 处删除脚本中 Python 3.12 多余的 `_is_junction` 包装（直接调用 `Path.is_junction()`）。
   - 将 `bili-audiosummary` 与 `subtitle-creator` 各 120 组合的 `test_windows_launchers.py` 笛卡尔积压减为少量正交边界用例；`bili-audiosummary` 参照 `subtitle-creator` 移除 `scripts/setup/environment.py` 冗余版本探测。

## 二、`audio-transcribe` 精简计划

1. **移除 `input_cache`、私有 `workspace` 恢复层与文件锁（主动契约调整）**
   - 保持公开两文件合同（`audio-transcribe-contract==0.6.0` 的 `manifest.json` + `transcript.json`）不变。
   - 删除 `scripts/input_cache.py`（缓存命中时直接比对原文件 SHA-256 与请求参数，信任 `manifest.json` 的 `sample_count`/`duration` 免重解码）。
   - 删除私有 `workspace/result.json` 快照恢复层（同步移除 CLI 可见的 `restored` 状态与字节级恢复分支）、`result_lock` 并发锁及 `.publication-*` 暂存二次回读验证；改为缓存命中直接复用，未命中或损坏则推理并原子写 `transcript.json` 后原子写 `manifest.json`。
2. **实测并清理未用重型依赖**
   - 在干净隔离环境移除 `librosa`、`soundfile` 后实测 Cohere 完整版与 Nano 推理，验证通过后从 `pyproject.toml` 删除并重锁 `uv.lock`。
3. **清理死代码、简化对齐与合并 `scripts/setup/`**
   - 删除真正无引用的 `TranscriptWord`、`CleanupReport.validate()`，将 15 行 `model_artifacts.py` 合并至 `model_identity.py`。
   - 内联薄包装 `load_verified_result` 至其两处调用点（保留正文哈希校验）；将 `AlignmentEndOutOfBoundsError` 按需合并至 `AlignmentContractError`；主动收缩至 Cohere 专用边界，简化 `probability` 聚合与 `import_compat.py` 中的 `k2` 诊断分支；消除推理成功路径上紧邻重复的 `validate_alignment`。
   - 合并 `scripts/setup/` 5 个模块为单脚本，保留“环境同步”与“独立模型安装”两个入口职责及下载暂存校验，避免在 `uv sync` 前顶层导入未安装包，并在已安装环境中进程内调用 `snapshot_download`。
4. **瘦身 `benchmark/` 并按职责精简测试套件**
   - **保留核心测量与生成职责**：保留 `metrics.py` 的 CER/WER 归一化与评分、`cohere.py` 的阶段耗时与显存统计、**从 `worker.py` 迁出的正式 wall time 与 RTF 计算**、`prepare_audio.py` 的 4/16/64 分钟样本制备（保留 `faster-whisper` Silero VAD 专用于样本制备）、固定 `references/` 及 `reference.py` 中的累积参考文本构造逻辑、`report.py` 中的 JSON/Markdown 报告汇总输出。
   - **移除外围脚手架与残留**：移除跨机硬件指纹续跑比对、自定义 `@@benchmark-worker@@` 持久 RPC 协议（改为按模型顺序进程内加载/释放或轻量单次调用）、断点续跑强反序列化校验与旧字段拒绝、参考文本底层审计校验层及对应重型测试；将 `TranscriptionTrace` 诊断逻辑与生产推理 `scripts/asr/cohere.py` 的异常控制流解耦。
   - 测试精简按行为筛选：删除白盒调用次数断言与静态依赖文本镜像，保留发布失败、身份隔离与 CPU/CUDA extra 互斥等有效契约覆盖。
   - 备注：`packages/audio-transcribe-contract` 内 `_validate_shape` 与手写结构校验的局部重复及 `vad_parameters: {}` 留待下次合同大版本升级一并清理。

## 三、`bili-audiosummary` 修复与精简计划

1. **修复字幕解析、中文拼接、URL 规范化与错误诊断缺陷**
   - `scripts/subtitle_transcript.py`：修复含空格空行切块粘连与 `,`/`.` 毫秒支持；调整重叠字幕策略（主动契约调整）为容忍轻微重叠并夹紧 `start = max(start, previous_end)`，对夹紧后出现 `end <= start` 的完全包含退化条目予以丢弃/合并而非产出倒置时间戳；同时修复同一 cue 内多行拼接（L44–47）的中文空格，并收窄本文件内 `probe_srt` 的异常捕获。
   - `scripts/transcript_output.py`：同步修复跨 segment 拼接在无标点中文间及标点前误插 ASCII 空格的问题。
   - `scripts/utils.py`、`scripts/run_pipeline.py`、`scripts/fetch_audio.py`：修复 `/list/watchlater` 无尾斜杠失效，并统一所有 URL 视频 ID 提取路径仅匹配 `parts.path`（修复 `run_pipeline.py` 中 `_video_id_from_normalized_url` 误匹配 query 参数）；收窄 `utils.py` 中 `resolve_ffmpeg_binaries_location` 的异常吞噬。
   - `scripts/run_pipeline.py`：保留 `_failed_job` 现有 `stage`/`type` 与脱敏原则，细化持久化 `error.message` 以区分常见受控错误（Cookie 412、缺 ffmpeg、文件/网络异常）；在 `fetch_audio` 写入目标目录前前置核查重定向后的已有任务状态（补齐 `"needs_transcription"`）并清理临时空目录。
   - `scripts/run_pipeline.py`、`scripts/summary_prompt.py`、`scripts/continue_summary.py`：在首次创建与续跑两条路径均直接持久化已生效的 `summary_language`，消除从文件名反推语言。
2. **移除已确认简化项与演进残留（主动契约调整）**
   - 移除 `.superseded` 旧总结归档与全部 4 处 `job_lock` 入口；发起重总结时**直接删除旧总结文件**，确保 `complete_summary` 不会误把旧内容当成新总结通过。
   - 收缩未文档化的多余接口与残留：删除 `scripts/manifest_io.py`、`subtitle_transcript` 独立 CLI、`resource/metadata.raw.json` 落盘、`--playlist` 参数、`pyproject.toml` dev 组未用的 `pyyaml` 与 `"providers": {}` 残留。
   - 退场 74 行的独立 CLI 模块 `validate_summary.py` 并将其约 10 行核心校验内联回 `complete_summary.py`；统一分段校验、ffmpeg 解析、`remove_summary_job` 复用 `require_configured_job_path` 及 `write_json_atomic` 委托 `write_text_atomic`；清理 10 处无效 `SKILL_ROOT` monkeypatch、旧模板校验残留用例与全 Mock setup 测试。

## 四、`subtitle-creator` 简化与切分改进计划

1. **简化持久化布局（主动契约调整）**
   - 将基准与工作副本固定为 `<job_dir>/normalized_transcript.before_correction.json`（或统一简名）与 `<job_dir>/normalized_transcript.json`，编辑/重置直接单文件原子替换工作副本并更新 `subtitle_job.json`，移除随机 `transcript-<uuid>/` 子目录及异常后回读 `subtitle_job.json` 保留双份快照的恢复状态机（主动简化为单写入者顺序写，中断后重执行或重新绑定即可）。
2. **调整短段告警策略并放宽校正后切分限制（主动契约调整）**
   - `scripts/subtitle_rendering.py`：仅当原段达到需切分阈值（对齐 `>= target_chars` 非空白码点数或 `>= target_seconds` 时长规则）且无法细分时才计入 `fallback` 并告警（同步修订 `SKILL.md` 与 `SUBTITLE-RENDERING.md`）。
   - 放宽 `_correction_keeps_offsets`：**保留现有等长替换快速路径**（避免 `甲乙 → 丙丁` 退化丢切点）；对非等长校正采用保守的唯一确定锚点映射，并同步扩展 `_split_segment()` 支持稀疏映射切点（保守处理重复字歧义，保持标点归前一条且不猜测时间）。
3. **去重与测试清理**
   - 按命令路径消除冗余 I/O 与校验：消除 `validate_job` 内部重复字段/时间轴校验、`_load_bound_baseline` 二次读盘、`edit`/`reset` 写入后的冗余重读哈希及 `generate_subtitle` 与渲染函数的重复 `compare_normalized_correction`。
   - 将多态 `transcript.operate()` 拆分为 `show_segments`/`edit_segments`/`reset_segments`，消除 `@overload` 与双层参数校验；统一原子写、JSON 序列化与 CLI 样板；删除死代码、测试拷贝残留（`_ffmpeg_checks`/`providers`）及白盒读写次数断言。

## 五、`subscription-orchestrator` 与 `article-format-correction` 修复计划

1. **`subscription-orchestrator`**（`scripts/orchestrator.py`）
   - 收紧非零退出时的全部宽泛限额正则（不仅 `\b429\b`，还包括裸 `rate limit`、`quota exceeded` 等），优先匹配 `stderr` 与结构化错误行同时保留真实 stdout 限额识别。
   - `find_executable` 将 `env_map.get("PATH")` 传入默认 `shutil.which`（同时兼容测试注入的单参数 `which` 回调），且对无效的非空 `ORCHESTRATOR_*_BIN` 显式报错而非静默回退。
   - `build_child_env` 及全部 5 处调用点统一忽略大小写剔除全部 `BILLING_ENV_KEYS`（对齐 `README.md` 契约）。
   - 将 `--sandbox` 默认值改为 `None` 以区分省略与显式传参，在 `build_codex_command(review=True)` 对显式传入的不兼容参数显式报错；保留自定义 model slug 的 `--effort max` 透传；两条 `TimeoutExpired` 路径（`probe` 与委派执行）均兼容输出截断后的 `stdout`/`stderr`；将冷门上游参数收敛为 `-- <extra_args>` 透传并消除重复样板（实测 `agy` stdin 稳定后再决定是否收敛 8000 字符双路径）。
2. **`article-format-correction`**（`scripts/check_format.py`）
   - 重构行内代码/URL/行内公式 `$...$`/Markdown 链接的词法掩码顺序，修复 `$dp[i](j)$` 误报为链接的同时不破坏含 `$` 的 URL 与链接内公式。
   - `_collect_display_math_lines` 支持行尾 `$$` 闭合，并对单行 `$$...$$ 正文` 不整行跳过以检查同行正文。
   - 同时修正 `PROPER_NOUN_TOKEN_RE` 的主体与结尾否定前瞻，仅允许词内点号（保留 `Node.js` 与路径边界，修复英文句末专有名词漏报）；删除死代码 `CJK_RE`、未用 `spans` 与等价条件 `len(stripped) == 2`。

## 待确认项

- **`article-format-correction` Step 9 占位符边界**：待确认行内代码/公式与全角标点间的多余空格（如 `` `Python` 。``）是否需要纳入检查。

## 验证与常驻文档同步

- 各 Skill 修改后在沙箱外执行对应 `uv run --no-sync python -m pytest`、Ruff 与 Pyright 检查。
- 同步受影响的 `SKILL.md`、`README.md` 与 `references/`（包括 [audio-transcribe/references/ARCHITECTURE.md](../../audio-transcribe/references/ARCHITECTURE.md)、[audio-transcribe/references/ERROR-HANDLING.md](../../audio-transcribe/references/ERROR-HANDLING.md)、[audio-transcribe/benchmark/README.md](../../audio-transcribe/benchmark/README.md)、[bili-audiosummary/references/ARCHITECTURE.md](../../bili-audiosummary/references/ARCHITECTURE.md)、[bili-audiosummary/references/OPERATIONS.md](../../bili-audiosummary/references/OPERATIONS.md)、[subtitle-creator/references/ARCHITECTURE.md](../../subtitle-creator/references/ARCHITECTURE.md)、[subtitle-creator/references/SUBTITLE-RENDERING.md](../../subtitle-creator/references/SUBTITLE-RENDERING.md) 及 [subscription-orchestrator/README.md](../../subscription-orchestrator/README.md)），并运行 `uv run --script .github/scripts/check_docs.py`。
