# 错误处理

本地音频转写、Provider 执行、cache 复用或公共 artifact 验证失败时，使用此 reference。

## 运行目录与写入失败

`scripts/runtime_paths.py` 是本 Skill 的运行数据路径来源。CLI 的 `--data-dir` 优先于 `AUDIO_TRANSCRIBE_DATA_DIR`，未配置时使用 Skill 根目录。布局保留 `<data-dir>/.cache/logs/`、`<data-dir>/.cache/uv/` 和 `<data-dir>/results/`；转写 workspace 跟随结果目录，字幕和总结的任务内 artifact 跟随各自 job。所有 CLI 日志始终留在 `.cache/logs/`，不搬迁到结果目录。

所有命令启动时解析绝对路径，再传给业务入口。源码、模板、`.venv`、已安装模型、第三方库及系统临时目录不因数据目录设置而迁移。显式 `UV_CACHE_DIR` 优先；直接使用 `uv run` 时应在启动 uv 前设置它。历史任务在原目录继续可用；切换根目录不自动查找或迁移其他目录的任务，字幕 job 已保存的绝对 artifact 路径语义不变。

创建目录或打开日志失败时，最外层 CLI 直接向 stderr 输出操作、绝对失败路径、异常类型和原始系统错误，退出码为 `1`；明确日志未创建，不输出 `Full log`，不继续业务或安装依赖，不回退到未知目录。根据失败路径选择显式可写的数据目录再执行；不能仅凭访问被拒绝就断定是 Windows ACL 或沙箱，也不能把文件系统错误当作缺包并运行 setup。

依赖检查通过但 JSON 报告发布失败时仍返回 `1`，单独报告发布失败；只有已建立的日志才输出 `Full log`，没有成功发布的报告不得输出成功报告路径。检查器关键前置错误仍使用原有退出码。

数据目录可写只解决运行数据写入。依赖同步需要 `.venv` 可写，模型安装需要模型目录可写；应分别根据真实失败路径诊断。已有目录访问失败时不通过更改全局 ACL 或反复重试绕过。

## 快速索引

- [Setup 与依赖](#setup-与依赖)
- [模型安装](#模型安装)
- [输入音频与解码](#输入音频与解码)
- [VAD 与语言检测](#vad-与语言检测)
- [Provider 选择](#provider-选择)
- [Execution Policy](#execution-policy)
- [模型加载与推理](#模型加载与推理)
- [Alignment 与空结果](#alignment-与空结果)
- [公共 Artifact 验证](#公共-artifact-验证)
- [Cache 恢复](#cache-恢复)
- [日志](#日志)

## Setup 与依赖

- 使用 Python 3.12 和 `uv`，先运行只读检查器。已有环境配置授权时，对适用依赖失败执行一次对应 setup 并复查；模型缺失或安装校验失败时只安装所需模型并复查，不重复同步环境。复查仍失败则报告并停止自动修复。不得据此删除或替换现有 `.venv`。
- 合同包 0.4.1 从 GitHub tag `audio-transcribe-contract-v0.4.1` 的 `audio-transcribe/packages/audio-transcribe-contract` 子目录安装，锁文件固定解析到的提交。拉取失败时检查 Git、GitHub 网络访问和 setup 日志，不改回本地路径或复制合同实现。
- 从此 Skill 目录运行 `.\scripts\setup\setup_windows.bat --environment cpu|qwen3-asr`。默认 `cpu` 同步 CPU extra（CPU PyTorch wheel）并验证 `torch.version.cuda is None`；`qwen3-asr` 同步同名互斥 extra（CUDA 12.6 wheel），复用模型安装器的连续导入与 CUDA 检查，不下载模型。Python bootstrap 接受相同 `--environment`。`cpu` 与 `qwen3-asr` extra 互斥，切换或开发同步时只指定目标 extra，禁止同时启用或使用 `--all-extras`。
- 必需依赖缺失、已安装包不一致或所请求 Qwen 使用 CPU build，适用对应环境同步；可选模块误触发或其他导入兼容异常保留原始原因，不盲目重装。CUDA build 已正确但 GPU runtime 不可用时诊断 GPU/driver，不进入依赖重装。项目文件缺失、Python 版本错误、子进程启动失败、权限或日志/报告写入失败分别诊断，不作为缺包处理。
- 依赖安装完成后，使用 `uv run --no-sync python` 运行转写命令和 setup 子命令。
- 依赖同步失败时，检查 setup 日志、`pyproject.toml` 和 `uv.lock`，停止本轮自动修复，不重复 setup。
- 项目 setup 提供打包的 ffmpeg 支持。打包依赖缺失时按上述一次修复策略处理；路径或执行权限失败诊断真实原因，不得依赖无关的系统安装。

### 连续导入兼容

各模块独立检查通过但 `provider:qwen3-asr:combined-imports` 失败时，Qwen 仍未 ready；依据组合检查的原始异常和日志诊断，不忽略该失败。

必需依赖缺失、可选模块误触发或兼容异常分别诊断；不能把任意 ImportError 或子进程启动失败归为缺包，也不得把安装可选 `k2` 当作通用修复。CUDA build 与 GPU runtime 由独立 PyTorch 检查项区分，驱动或 GPU 问题不会由安装可选模块解决。

## 模型安装

转写前至少安装一个本地转写模型：

```powershell
uv run --no-sync python -m scripts.setup.install_model --model faster-whisper
```

对于 Qwen3-ASR，先安装可选依赖，并确保 CUDA 可用：

```powershell
uv sync --python 3.12 --no-dev --extra qwen3-asr
uv run --no-sync python -m scripts.setup.install_model --model qwen3-asr
```

Qwen 模型安装会在下载语言识别模型、ASR 模型或 aligner 前验证 `torch.version.cuda` 非空且 `torch.cuda.is_available()` 为 true。若 `pytorch:build` 显示 CPU build，重新同步 `qwen3-asr` extra；若已经是 CUDA build 但 `provider:qwen3-asr:cuda` 仍为 warning，先修复 NVIDIA driver、GPU 可见性或 runtime，不得开始模型下载。切回默认 CPU 环境时重新运行 `.\scripts\setup\setup_windows.bat`。

安装校验检查 `.model_identity.json` 是否与固定模型身份匹配，以及必需文件、权重和分片是否完整；模型加载仍负责识别文件内容是否可用。

marker 缺失、损坏、不匹配或模型文件不完整时，按环境策略安装所请求的模型，安装器跳过已有效的模型；不为模型问题重复 setup。禁止推测 revision 或手工补写 marker。显式 Provider 未 ready 时停止转写，但已有环境配置授权可执行适用修复与复查；解析完成后的加载或推理失败不切换 Provider。自动选择排除不合格候选。模型加载前复核；完整 cache 不能绕过请求身份前的模型检查。Whisper 自定义路径同样必须匹配固定身份；Qwen 的 ASR 与 aligner 独立校验。

这只证明目录具有匹配安装记录及基本文件结构，不证明安装后每个模型字节未变。项目不计算全量/抽样权重摘要，不以 mtime 或文件大小指纹冒充内容身份。运行期间不得替换模型目录。consumer loader 只验证 bundle，不访问模型。

省略 `--language` 时必须使用语言识别模型。如果该模型缺失，通过 setup 安装模型，或传入明确的 `--language` 重新运行。

## 输入音频与解码

- 如果输入路径不存在或不是文件，停止执行并要求提供有效的本地音频路径。
- 不得用下载的副本或其他媒体来源替代缺失的本地文件。
- 如果解码未返回 sample，停止执行。解码后的空音频不得发布完整 manifest。
- 如果解码失败，检查 faster-whisper 音频解码依赖和打包的 ffmpeg 是否可用。
- Audio identity 基于文件字节。不得仅根据文件名、标题或目录就假定两个路径是同一输入。

## VAD 与语言检测

- 自动语言检测最多使用 30 秒按 VAD 顺序排列的语音。VAD 未找到可用语音时跳过转写，诊断见[空结果处理](#alignment-与空结果)。
- 语言识别模型返回空分布或无效分布时停止执行。置信度低于 0.8 时记录警告，Provider 选择规则见下节。
- 显式 `--language` 直接用于解析请求，跳过语言检测。

## Provider 选择

- 受支持的公共 Provider 为 `faster-whisper` 和 `qwen3-asr`。
- 如果 `--provider` 指定了不受支持的 Provider，停止执行。
- 显式 `--provider qwen3-asr` 搭配不受支持的显式语言时，停止并报告受支持的语言集合。搭配自动语言时，使用原始分布中得分最高的受支持语言；分布里没有候选时才停止。显式 Whisper 使用检测首选语言。
- 自动选择仅考虑 ready 的 Provider。显式语言优先使用支持该语言的 Qwen，其次使用 Whisper。自动语言的首选受 Qwen 支持时优先用 Qwen；首选不受支持且置信度低于 0.8 或仅 Qwen ready 时，尝试使用 Qwen 支持的最高分候选。其余情况下使用 ready 的 Whisper 和检测首选。仅 Qwen ready 且分布无受支持候选时报告语言不受支持。
- 受支持候选同分时按语言代码排序取第一项。改选时日志记录原始和选定的语言与分数，以及选择原因。
- 如果没有 Provider ready，停止转写；已有环境配置授权时按环境策略修复并复查，仍未 ready 则报告失败。
- Provider 一旦解析完成，发生加载、推理、alignment 或 artifact 失败后，不得静默切换 Provider。

## Execution Policy

- faster-whisper 按 CPU policy 运行。提供 `--num-workers` 和 `--cpu-threads` 时，其值必须为正整数。
- faster-whisper 的 worker/thread 乘积必须处于计算得到的 CPU budget 内。如果超出 budget，减少 worker 或 thread 后重新运行。
- Qwen3-ASR 按 CUDA policy 运行，并要求 CUDA 可用，同时存在本地 ASR 和 forced-aligner 模型 artifact。
- Execution policy value 是 `config_digest` 的组成部分。不得编辑 manifest，伪装失败运行使用了不同的 policy。

## 模型加载与推理

- 如果 faster-whisper 未安装或其本地 `model.bin` 缺失，安装或修复 faster-whisper 后再重试。
- 如果缺少 Qwen3-ASR 依赖、CUDA、ASR weight 或 forced-aligner weight，安装或修复 Qwen3-ASR 后再重试。
- 如果 Provider 返回意外的结果 shape，先核对固定依赖版本并保留错误日志；需要修改 adapter 或公共合同的开发任务，参见[开发实现约束](DEVELOPMENT.md)。

## Alignment 与空结果

- 完整转写必须包含非空文本和 timestamp item。合并跳过修复后为空的 chunk。若最终没有可识别语音，或自动检测前 VAD 未找到可用语音，Python API 抛出 `NoSpeechDetectedError`，本次不发布 manifest。
- Qwen 单块隔离推理仍超出块尾容差时，[尝试沿停顿重新切分该块](ARCHITECTURE.md#alignment-与规范化)。日志记录各轮停顿阈值和找到的子块长度。块太短、没有合法切法或子块失败时，记录原因并尝试直接修复原块。
- 若时间戳、probability 或字符归属校验最终失败，停止转写并保留错误。检查 Provider 和依赖，不修改产物或放宽校验。
- 保留由标点驱动的分段行为。如果句子输出看起来有误，检查 alignment item 和 segmentation 规则，不得手动编辑已发布的 `transcript.json`。
- alignment 验证失败时，不得发布 `manifest.json`。
- 如果文本规范化失败，或规范化后的文本与 item 不再对齐，停止执行，不得回退到未规范化的公共文本。

排查或修改 alignment 实现时，阅读[接受与规范化约束](DEVELOPMENT.md#alignment-接受与规范化)；正常转写由脚本执行校验。

## 公共 Artifact 验证

读取已有转写时，把 `manifest.json` 路径传给 `audio_transcribe_contract.load_result()`。校验通过即可使用返回的正文，无需原音频、本地模型、日志或 workspace。校验失败时停止使用该结果。需要恢复时，用原音频重新运行转写命令，保留公共 JSON 原样。校验范围见[公共 contract 与发布](ARCHITECTURE.md#公共-contract-与发布)。

`load_manifest()` 只供生产端检查恢复所需的元数据，正文缺失或损坏时也可能成功。旧公共 schema 和旧入口/API 不迁移，需要当前格式时重新运行转写命令。

## Cache 恢复

恢复只由生产命令执行，consumer loader 不修复文件。输入音频仍需存在；命令计算 `audio_id` 和当前 resolved request 的 `config_digest`，定位本地结果目录及其固定 `workspace/result.json`。manifest 不记录或控制私有路径。自动 Provider、语言或其他配置变化会定位到不同结果，不能仅凭相同音频复用另一配置。

私有 ASR cache 只存储通过校验的结果。复用 plan 时，`alignment_policy` 必须匹配当前策略，重新计算的 `plan_id` 也必须与记录一致。读取 chunk 时核对所属的 `plan_id` 并重新验证 alignment。字段、格式或身份不匹配的条目失效，不迁移或手动编辑旧 cache。

有效且匹配当前请求的 bundle 直接命中 cache，无需日志或 workspace。有效 manifest 若与当前音频或 resolved request 不匹配，停止执行并保留文件。

manifest 或正文缺失、损坏时，优先严格读取 workspace snapshot；snapshot 不可用时进入 pipeline，从合法 plan/chunks 重建，缓存不足再执行正常推理。合法 plan 不依赖 VAD cache；只有 plan miss 时才读取或重算 VAD。已有完整 manifest 不再阻断 chunk 恢复。

- manifest 元数据有效且身份匹配：重建 SHA-256 相同时精确恢复，保留原 manifest 字节；不同时允许重新发布，仅更新 `artifact_sha256.transcript`，保留原 artifact 相对路径和其他元数据。SHA-256 覆盖整个正文文件，包括元数据、segments、items 和 JSON 字节格式。
- manifest 缺失或无效：允许使用当前音频、resolved request 和合法 snapshot 重新发布；不承诺复现历史结果字节。

发布前在临时 staging 目录验证完整两文件 candidate；loader 仍严格检查候选正文与候选 manifest 的 digest 一致。重建失败或 candidate 无效时保留已有公共文件。正式正文替换后才安装 manifest；安装失败时尝试恢复原正文。强制终止或磁盘持续故障可能阻断回滚，下次运行必须重新验证，不以部分文件判断成功。临时 staging 目录不属于公共入口。

result lock 覆盖检查、重建与发布。如果某个进程阻塞在 lock 上，删除锁文件前先检查运行中的转写进程。详细协议见 [架构](ARCHITECTURE.md#公共-contract-与发布)。

## 日志

- CLI 成功时输出耗时和 `manifest.json` 绝对路径。
- 不得根据部分文件、workspace 文件或结果目录名声称成功。
- 无可识别语音时，CLI 向 stderr 输出 `Transcription skipped (no speech): ...` 并以 `2` 退出。转写失败时输出 `Transcription failed: ...` 并以 `1` 退出。已建立日志时在 stderr 附上 `Full log` 路径。
- 报告失败时，应包含精确命令、简洁错误、可用的结果或日志路径，以及是否存在完整 manifest。
- 报告中不得包含 transcript 文本、其他 workflow 的 Cookie 内容、原始模型对象或不必要的敏感本地路径。
- CLI 每次调用在数据目录的 `.cache/logs/` 建立日志，包括解码和请求解析失败；`--results-dir` 不移动它。Python API 未指定日志路径时保留结果目录内的 `transcribe.log`：cache hit 不改写首次日志，已有 manifest 的恢复尝试追加，日志缺失时可重新创建。日志不属于公共结果合同。
