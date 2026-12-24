# Skills 架构瘦身、缺陷修复与测试精简计划

状态：进行中（待分阶段实施）

本工作文档记录基于第一性原理审查确认的跨 Skill 瘦身方案、已确认的业务边界调整及具体缺陷修复项。实施过程中保持各 Skill 独立使用、不依赖相邻目录关系的前提，完成后同步各 Skill 常驻文档并运行文档与测试检查。

## 已确认的边界决策

- `audio-transcribe`：在隔离环境实测无用后移除 `librosa` / `soundfile` 及其间接依赖；`benchmark/` 保留核心 CER/WER 计算、耗时/RTF/显存测量与公版样本/固定参考文本，移除旧切分、旧模型残留及重型外围脚手架。
- `bili-audiosummary`：移除 `.superseded` 旧总结事务归档与文件锁（`job_lock`）。
- `subtitle-creator`：放宽当前“严格等长且固定标点才能切分”的保守限制。

## 一、跨 Skill 基础设施瘦身（保持独立分发）

适用范围：`audio-transcribe`、`bili-audiosummary`、`subtitle-creator`。

1. **收敛三份漂移的 `process_logging.py`**
   - 将各自 ~370 行的自定义日志劫持框架精简为 ~60-80 行标准 `logging` + 简单子进程辅助，移除全局 `warnings.showwarning` 劫持、单例会话状态机、未用 `ForwardingHandler`/`exception()`，修复无隔离固定 `.tmp` 并发写问题。
2. **移除冗余 `contract_check.py` 与运行时依赖 `packaging>=24`**
   - 在 `bili-audiosummary` 与 `subtitle-creator` 的 `check_dependencies.py` 中直接 `import audio_transcribe_contract` 并核对 `PUBLIC_SCHEMA_VERSION == 6`，删除 `contract_check.py`、`test_contract_check.py`、运行时依赖 `packaging>=24` 及 `subtitle-creator` 重复的子进程导入探针。
3. **精简依赖自检与纯 Windows 兼容残留**
   - `audio-transcribe/scripts/check_dependencies.py` 合并为单次顺序导入探测子进程（避免单次检查冷导入 `torch` 3 遍），移出生产热路径 `pipeline.py` 中每次重读 `pyproject.toml` 的 `verify_contract()`。
   - 删除三个 Windows 专用 Skill 中每次落盘必抛 `PermissionError` 被静默吞掉的目录 `os.open(..., os.O_RDONLY)` + `os.fsync` 块、`fcntl` 分支及 Python 3.12 多余的 `_is_junction` 垫片。
   - 将 `bili-audiosummary` 与 `subtitle-creator` 的 120 组合 `test_windows_launchers.py` 笛卡尔积压减为少量正交边界用例；`bili-audiosummary` 参照 `subtitle-creator` 移除 `scripts/setup/environment.py` 冗余版本探测。

## 二、`audio-transcribe` 精简计划

1. **移除三层缓存与私有 `workspace` 恢复状态机**
   - 保持公开两文件合同（`audio-transcribe-contract==0.6.0` 的 `manifest.json` + `transcript.json`）不变。
   - 删除 `scripts/input_cache.py`、私有 `workspace/result.json` 快照恢复层（含 `restored` 状态与字节级精确恢复分支）、`result_lock` 及 `.publication-*` 暂存二次回读验证；改为缓存命中直接复用，未命中/损坏则推理并原子写 `transcript.json` 后原子写 `manifest.json`。
2. **实测并清理未用重型依赖**
   - 在干净隔离环境移除 `librosa`、`soundfile` 后实测 Cohere 完整版与 Nano 推理，验证通过后从 `pyproject.toml` 删除并重锁 `uv.lock`。
3. **清理死代码、重复对齐扫描与碎片化 setup 模块**
   - 删除 `TranscriptWord`、`CleanupReport.validate()`、`AlignmentEndOutOfBoundsError`、`load_verified_result`、旧 `k2` 残留；将 15 行 `model_artifacts.py` 合并至 `model_identity.py`。
   - 消除紧邻重复 `validate_alignment` 扫描与 Cohere 永不触发的 `probability` 聚合；合并 `scripts/setup/` 5 个模块为单脚本并在进程内直接调用 `snapshot_download`。
4. **瘦身 `benchmark/` 并精简测试套件**
   - **保留核心测量**：完整保留 `metrics.py` 的 CER/WER 归一化与评分、`cohere.py` 的耗时/RTF/显存统计、`prepare_audio.py` 的 4/16/64 分钟样本制备、固定 `references/` 文本及简明 JSON/Markdown 报告输出。
   - **移除外围脚手架与残留**：删除旧切分/旧模型报告字段残留、跨机硬件指纹锁（`winreg`/`GlobalMemoryStatusEx`/`nvidia-smi`）、自定义 `@@benchmark-worker@@` 持久 RPC 进程协议（改为按模型顺序进程内加载/释放或轻量单次调用）、467 行断点续跑强反序列化校验器、324 行参考文本深度审计层及 851 行配套参考文本测试；将 `TranscriptionTrace` 非异常诊断分支从生产推理代码 `scripts/asr/cohere.py` 中解耦。
   - 精简 `tests/`（删除白盒调用次数计数、日志顺序 hook、静态 `pyproject.toml` 镜像、全 Mock setup 测试及随 `workspace` 移除失效的变异测试）。
   - 备注：`packages/audio-transcribe-contract` 内 `_validate_shape` 与手写校验重复及 `vad_parameters: {}` 留待下次合同升级一并清理。

## 三、`bili-audiosummary` 修复与精简计划

1. **修复字幕解析、中文拼接、URL 规范化与错误诊断缺陷**
   - `scripts/subtitle_transcript.py`：支持空行含空格切块与 `,`/`.` 毫秒格式；对轻微时间戳重叠按 `start = max(start, previous_end)` 夹紧而非整份拒收强制走 ASR。
   - `scripts/transcript_output.py`：修复无标点中文字幕行间及标点前误插 ASCII 空格的问题。
   - `scripts/utils.py`：修复 `/list/watchlater` 无尾斜杠失效与正则扫全 URL 误匹配 query 的问题；收窄 `resolve_ffmpeg_binaries_location` 与 `probe_srt` 异常吞噬。
   - `scripts/run_pipeline.py`：`_failed_job` 保留受控诊断摘要（如 Cookie 412、缺 ffmpeg、文件/网络错误）而非全部抹平；补齐路径变更时 `"needs_transcription"` 检查与临时空目录清理；删除不可达防御分支。
   - `scripts/continue_summary.py`：创建 prompt 时直接持久化已生效的 `summary_language`，避免从文件名反推语言。
2. **移除已确认简化项与演进残留**
   - 移除 `.superseded` 旧总结事务归档与 `job_lock` 文件锁。
   - 删除 `scripts/manifest_io.py`、`subtitle_transcript` 独立 CLI、`resource/metadata.raw.json` 落盘、`--playlist` 参数、`pyproject.toml` 中未用的 `pyyaml` 与 `"providers": {}` 残留。
   - 将 10 行 `validate_summary.py` 内联回 `complete_summary.py`；统一分段校验、`require_configured_job_path`、ffmpeg 解析及 `write_json_atomic` 委托；清理重复与无效测试（如 10 处无效 `SKILL_ROOT` monkeypatch、旧模板校验残留用例与全 Mock setup 接线测试）。

## 四、`subtitle-creator` 简化与切分改进计划

1. **简化持久化布局**
   - 将基准与工作副本固定为 `<job_dir>/before_correction.json` 与 `<job_dir>/normalized_transcript.json`，编辑/重置直接单文件原子替换；移除随机 `transcript-<uuid>/` 子目录与提交中断双份读盘恢复状态机。
2. **修复短段误告警并放宽校正后切分限制**
   - `scripts/subtitle_rendering.py`：仅当原段达到需切分阈值（字数或时长超限）且无法细分时才计入 `fallback` 并输出警告。
   - 放宽 `_correction_keeps_offsets` 严格等长固定标点限制：采用 `difflib.SequenceMatcher` 仅认确定锚点的映射策略——仅将落入 `equal` 块的基准切点映射到校正后文本的新位置，落在替换/增删区间内的候选切点跳过，既不猜测时间又能兼容局部增删改字与标点调整。
3. **去重与测试清理**
   - 消除 `validate_job` 内部及单次命令内的重复读盘、二次 SHA-256 哈希与多次全量 `items` 校验。
   - 将多态 `transcript.operate()` 拆分为 `show_segments`/`edit_segments`/`reset_segments`，消除 `@overload` 与双层参数校验；统一原子写、JSON 序列化与 CLI 样板；删除死代码与 `audio-transcribe` 测试拷贝残留（`_ffmpeg_checks`/`providers`）及白盒读写次数断言。

## 五、`subscription-orchestrator` 与 `article-format-correction` 修复计划

1. **`subscription-orchestrator`**（`scripts/orchestrator.py`）
   - 收紧 `\b429\b` 限额正则（要求 HTTP/status/error 上下文）并优先匹配 `stderr`/尾部错误，避免正文内容触发误报。
   - `find_executable` 将 `path=env_map.get("PATH")` 传入 `shutil.which`，且对无效的 `ORCHESTRATOR_*_BIN` 显式报错而非静默回退。
   - `build_child_env` 默认忽略大小写剔除全部 `BILLING_ENV_KEYS`（与 `README.md` 契约一致）。
   - `build_codex_command(review=True)` 对显式传入的不兼容 `--image` / `--sandbox` 报错；移除未用 `--effort max`；`TimeoutExpired` 时输出截断后的 `stdout`/`stderr`；将冷门上游参数收敛为统一 `-- <extra_args>` 透传并消除重复样板（实测 `agy` stdin 稳定后收敛双传输路径）。
2. **`article-format-correction`**（`scripts/check_format.py`）
   - 调整行内公式 `$...$` 掩码早于 `_extract_inline_links`（同时保护含 `$` 的 URL），修复 `$dp[i](j)$` 误报为链接的问题。
   - `_collect_display_math_lines` 支持行尾 `$$` 闭合与单行 `$$...$$` 后接正文，防止未闭合导致整文漏检。
   - 修正 `PROPER_NOUN_TOKEN_RE` 仅允许词内点号，修复英文句末专有名词漏报；删除死代码 `CJK_RE`、未用 `spans` 与等价条件 `len(stripped) == 2`。

## 待确认项

- **`article-format-correction` Step 9 占位符边界**：待确认行内代码/公式与全角标点间的多余空格（如 `` `Python` 。``）是否需要纳入检查。

## 验证与常驻文档同步

- 各 Skill 修改后在沙箱外执行对应 `uv run --no-sync python -m pytest`、Ruff 与 Pyright 检查。
- 同步受影响的 `SKILL.md`、`README.md` 与 `references/`（包括 [audio-transcribe/references/ARCHITECTURE.md](../../audio-transcribe/references/ARCHITECTURE.md)、[bili-audiosummary/references/ARCHITECTURE.md](../../bili-audiosummary/references/ARCHITECTURE.md)、[subtitle-creator/references/ARCHITECTURE.md](../../subtitle-creator/references/ARCHITECTURE.md)、[subtitle-creator/references/SUBTITLE-RENDERING.md](../../subtitle-creator/references/SUBTITLE-RENDERING.md) 及 [subscription-orchestrator/README.md](../../subscription-orchestrator/README.md)），并运行 `uv run --script .github/scripts/check_docs.py`。
