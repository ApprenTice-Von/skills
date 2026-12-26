# 错误处理

本地音频转写、Provider 执行、cache 复用或公共 artifact 验证失败时，使用此 reference。

## 运行目录与写入失败

`scripts/runtime_paths.py` 是本 Skill 的运行数据路径来源。CLI 的 `--data-dir` 优先于 `AUDIO_TRANSCRIBE_DATA_DIR`，未配置时使用 Skill 根目录。布局保留 `<data-dir>/.cache/logs/`、`<data-dir>/.cache/uv/` 和 `<data-dir>/results/`。所有 CLI 日志始终留在 `.cache/logs/`，不搬迁到结果目录。

所有命令启动时解析绝对路径，再传给业务入口。源码、模板、`.venv`、已安装模型、第三方库及系统临时目录不因数据目录设置而迁移。显式 `UV_CACHE_DIR` 优先；直接使用 `uv run` 时应在启动 uv 前设置它。历史任务在原目录继续可用；切换根目录不自动查找或迁移其他目录的任务，字幕 job 已保存的绝对 artifact 路径语义不变。

创建目录或打开日志失败时，最外层 CLI 直接向 stderr 输出操作、绝对失败路径、异常类型和原始系统错误，退出码为 `1`；明确日志未创建，不输出 `Full log`，不继续业务或安装依赖，不回退到未知目录。根据失败路径选择显式可写的数据目录再执行；不能仅凭访问被拒绝就断定是 Windows ACL 或沙箱，也不能把文件系统错误当作缺包并运行 setup。

依赖检查通过但 JSON 报告发布失败时仍返回 `1`，单独报告发布失败；只有已建立的日志才输出 `Full log`，没有成功发布的报告不得输出成功报告路径。检查器关键前置错误仍使用原有退出码。

数据目录可写只解决运行数据写入。依赖同步需要 `.venv` 可写，模型安装需要模型目录可写；应分别根据真实失败路径诊断。已有目录访问失败时不通过更改全局 ACL 或反复重试绕过。

## 快速索引

- [Setup 与依赖](#setup-与依赖)
- [模型安装](#模型安装)
- [输入音频与解码](#输入音频与解码)
- [Provider 选择](#provider-选择)
- [Execution Policy](#execution-policy)
- [模型加载与推理](#模型加载与推理)
- [Alignment 与空结果](#alignment-与空结果)
- [公共 Artifact 验证](#公共-artifact-验证)
- [Cache 恢复](#cache-恢复)
- [日志](#日志)

## Setup 与依赖

- 使用 Python 3.12 和 `uv`，先运行只读检查器。已有环境配置授权时，对适用依赖失败执行一次对应 setup 并复查；模型缺失或安装校验失败时只安装所需模型并复查，不重复同步环境。复查仍失败则报告并停止自动修复。不得据此删除或替换现有 `.venv`。
- 合同包 0.6.0 从 GitHub tag `audio-transcribe-contract-v0.6.0` 的 `audio-transcribe/packages/audio-transcribe-contract` 子目录安装，锁文件固定解析到的提交。安装与依赖检查核对已安装版本与项目固定版本、公共 schema 及生产所需 API。版本或接口不符时同步当前环境。拉取失败时检查 Git、GitHub 网络访问和 setup 日志，不改回本地路径或复制合同实现。
- 从此 Skill 目录运行 `.\scripts\setup\setup_windows.bat --environment cpu|cuda`。默认 `cpu` 同步 CPU extra（CPU PyTorch wheel）并验证 `torch.version.cuda is None`；`cuda` 同步同名互斥 extra（CUDA 12.6 wheel），验证 Cohere 导入与 CUDA/BF16 环境，不下载模型。Python bootstrap 接受相同 `--environment`。`cpu` 与 `cuda` extra 互斥，切换或开发同步时只指定目标 extra，禁止同时启用或使用 `--all-extras`。
- 必需依赖缺失、已安装包不一致或所请求的完整版使用 CPU build，适用对应环境同步；导入兼容异常保留原始原因，不盲目重装。CUDA build 已正确但 GPU runtime 不可用时诊断 GPU/driver，不进入依赖重装。项目文件缺失、Python 版本错误、子进程启动失败、权限或日志/报告写入失败分别诊断，不作为缺包处理。
- 依赖安装完成后，使用 `uv run --no-sync python` 运行转写命令和 setup 子命令。
- 依赖同步失败时，检查 setup 日志、`pyproject.toml` 和 `uv.lock`，停止本轮自动修复，不重复 setup。
- 生产解码使用 PyAV。只有 [benchmark 数据准备](../benchmark/README.md) 需要打包的 ffmpeg。

### 连续导入兼容

依赖检查器在单次子进程中按基础依赖、PyTorch、Cohere 依赖顺序逐模块探测，并同时收集 PyTorch/CUDA/BF16 与 transformers 固定提交状态。`cohere:imports` 失败时两个模型均未就绪；依据原始异常和日志诊断，不忽略该失败。

必需依赖缺失与导入兼容异常分别诊断；不能把任意 ImportError 或子进程启动失败归为缺包。CUDA build 与 GPU runtime 由独立 PyTorch 检查项区分，驱动或 GPU 问题不通过重装依赖解决。

## 模型安装

CPU 环境使用 Nano。CUDA 环境可同时安装两个模型。按需运行对应命令。

```powershell
uv run --no-sync python -m scripts.setup.install_model --model cohere-nano
uv run --no-sync python -m scripts.setup.install_model --model cohere
```

完整版要求 BF16 可用的 CUDA 设备。`provider:cohere:cuda` 提示异常时，先区分 CPU build、驱动和设备能力。Transformers 暂时固定在修复中文对齐的上游提交，运行时检查安装来源，切换条件见[正式版验收](../docs/active/transformers-release.md)。

安装校验检查 `.model_identity.json` 是否与固定模型身份匹配，以及固定清单中的单文件权重、配置和分词器文件是否存在且非空；模型加载仍负责识别文件内容是否可用。

marker 缺失、损坏、不匹配或模型文件不完整时，按环境策略安装所请求的模型，安装器跳过已有效的模型；不为模型问题重复 setup。禁止推测 revision 或手工补写 marker。显式 Provider 未 ready 时停止转写，但已有环境配置授权可执行适用修复与复查；解析完成后的加载或推理失败不切换 Provider。自动选择排除不合格候选。模型加载前复核；完整 cache 不能绕过请求身份前的模型检查。

这只证明目录具有匹配安装记录及基本文件结构，不证明安装后每个模型字节未变。项目不计算全量/抽样权重摘要，不以 mtime 或文件大小指纹冒充内容身份。运行期间不得替换模型目录。consumer loader 只验证 bundle，不访问模型。

## 输入音频与解码

- 输入必须是本地文件或[可扫描的目录](../README.md#文件夹输入)。单文件不接受 `--recursive`。
- 不得用下载的副本或其他媒体来源替代缺失的本地文件。
- 如果解码未返回 sample，停止执行。解码后的空音频不得发布完整 manifest。
- 如果解码失败，检查 PyAV 及输入音轨。
- Audio identity 基于文件字节。不得仅根据文件名、标题或目录就假定两个路径是同一输入。

## Provider 选择

- 优先选择就绪的 `cohere`，其次选择 `cohere-nano`。显式指定的模型不可用时停止。
- Lingua 无法判断语种时保留正文并标记 `und`。检测器加载或执行失败时停止发布，检查依赖和日志。
- 如果没有 Provider ready，停止转写；已有环境配置授权时按环境策略修复并复查，仍未 ready 则报告失败。
- Provider 一旦解析完成，发生加载、推理、alignment 或 artifact 失败后，不得静默切换 Provider。

## Execution Policy

| Provider | 设备与精度 | 默认每批最多切片数 | 默认 CPU 线程上限 |
| --- | --- | ---: | ---: |
| `cohere` | CUDA BF16 | 16 | 4 |
| `cohere-nano` | CPU FP32 | 8 | 24 |

默认线程数取逻辑处理器数量和表中上限的较小值。生产与 benchmark 均支持用正整数 `--batch-size` 和 `--cpu-threads` 独立覆盖默认值。前者控制一次推理的音频切片数，后者控制 PyTorch CPU 算子内部的并行线程数。显式线程数按指定值使用。Python API 对应参数为 `batch_size` 和 `cpu_threads`。实际生效值参与结果身份，即使只有线程数不同也会使用独立结果目录。

## 模型加载与推理

- 模型文件不完整时重新安装相应模型。显存不足时可减小 `--batch-size` 或关闭占用显存的应用，或在用户授权后改用 Nano。
- 如果 Provider 返回意外的结果 shape，先核对固定依赖版本并保留错误日志；需要修改 adapter 或公共合同的开发任务，参见[开发实现约束](DEVELOPMENT.md)。

## Alignment 与空结果

- 完整转写必须包含非空文本和 timestamp item。若没有可识别语音，Python API 抛出 `NoSpeechDetectedError`，本次不发布 manifest。
- Cohere 完整版和 Nano 都会自动对[异常分片重试一次](ARCHITECTURE.md#cohere-异常分片重试)。无法拆分或重试失败时，查看原始片号、时间范围、触发原因和子片诊断。帧数不足可能由模型循环生成过多文字引起，词边界失败表示无法按顺序放置时间边界。可按提示检查对应音频或向用户报告失败，无需反复运行相同命令。
- 若时间戳、probability 或字符归属校验最终失败，单文件返回 `1`，目录模式记为 `failed` 并继续下一项。Python API 抛出 `AlignmentContractError`。不将异常改判无语音，不修改产物或放宽校验。
- 保留由标点驱动的分段行为。如果句子输出看起来有误，检查 alignment item 和 segmentation 规则，不得手动编辑已发布的 `transcript.json`。
- alignment 验证失败时，不得发布 `manifest.json`。

排查或修改 alignment 实现时，阅读[接受与修复约束](DEVELOPMENT.md#alignment-接受与修复)；正常转写由脚本执行校验。

## 公共 Artifact 验证

读取已有转写时，把 `manifest.json` 路径传给 `audio_transcribe_contract.load_result()`。校验通过即可使用返回的正文，无需原音频、本地模型或日志。校验失败时停止使用该结果。需要重建时，用原音频重新运行转写命令，保留公共 JSON 原样。校验范围见[公共 contract 与发布](ARCHITECTURE.md#公共-contract-与发布)。

`load_manifest()` 只供生产端检查元数据，正文缺失或损坏时也可能成功。旧公共 schema 和旧入口/API 不迁移，需要当前格式时重新运行转写命令。

## Cache 恢复

缓存复用与重建只由生产命令执行，consumer loader 不修复文件。输入音频仍需存在；命令计算 `audio_id` 和当前 resolved request 的 `config_digest`，定位本地结果目录。Provider、语种检测策略或其他配置变化会定位到不同结果，不能仅凭相同音频复用另一配置。

缓存查找时直接比对原音频 SHA-256、字节大小、采样率与当前 resolved request，并通过 `load_result()` 校验正文摘要。有效且匹配当前请求的 bundle 直接命中 cache，信任 `manifest.json` 中的 `sample_count`/`duration` 并跳过音频解码，无需日志。有效 manifest 若与当前音频或 resolved request 不匹配，停止执行并保留文件。

manifest 或正文缺失、损坏时，重新解码并转写，随后先原子写入 `transcript.json`，再原子写入 `manifest.json`。不保留私有 workspace 快照或进程文件锁；写入中断后重新运行原命令即可重建。详细协议见[架构](ARCHITECTURE.md#公共-contract-与发布)。

## 目录汇总与退出码

目录模式在 stderr 逐文件输出序号、总数、相对路径和状态。开始时显示 `processing`，结束时显示最终状态及耗时，汇总时列出失败路径和原因。stdout 最后输出一个 JSON 对象。`counts` 给出各状态的路径数，`items` 按处理顺序列出绝对路径 `path` 和 `status`，顶层 `error` 记录整批停止的原因，未提前停止时为 `null`。

顶层 `elapsed_seconds` 从开始扫描计到汇总完成，含配置解析。每项的同名字段记录从处理该文件到返回结果或失败的秒数，包含按需加载模型的时间。未处理项为 `null`。

| 状态 | 含义 | 附加字段 |
| --- | --- | --- |
| `published` | 本次推理并发布 | `manifest` 绝对路径 |
| `cached` | 已验证的完整结果 | `manifest` 绝对路径 |
| `no_speech` | 无可识别语音 | `reason` |
| `failed` | 此文件处理失败 | `reason` |
| `unprocessed` | 整批停止后未执行 | `reason` |

至少一项成功且其余仅无语音时返回 `0`，全部无语音返回 `3`。任一失败或整批停止返回 `1`。参数错误返回 `2`。参数解析、日志初始化失败或用户中断时可能没有汇总。

- 没有候选或扫描出错时不处理任何文件。共享配置解析失败时全部标为未处理。
- 模型加载失败、系统报告磁盘已满，或 CUDA 推理出现已识别的非法内存访问、设备端断言、上下文销毁或 `unspecified launch failure` 时，当前文件标为失败，其余标为未处理。此前成功的结果仍可使用。
- 其他单文件解码、推理、验收或发布失败后继续下一项。单次推理显存不足保留原配置，不自动降低批量、重试或切换模型。

## 日志

- 单文件 CLI 成功时输出耗时和 `manifest.json` 绝对路径。
- 不得根据部分文件或结果目录名声称成功。
- 单文件无可识别语音时，CLI 向 stderr 输出 `Transcription skipped (no speech): ...` 并以 `3` 退出。参数解析失败返回 `2`，发生在日志创建前。单文件转写失败时输出 `Transcription failed: ...` 并以 `1` 退出。失败或无语音时，若已建立日志，在 stderr 附上 `Full log` 路径。
- 报告失败时，应包含精确命令、简洁错误、可用的结果或日志路径，以及是否存在完整 manifest。
- 报告中不得包含 transcript 文本、其他 workflow 的 Cookie 内容、原始模型对象或不必要的敏感本地路径。
- CLI 通过参数解析后在数据目录的 `.cache/logs/` 建立日志，包括解码和请求解析失败；`--results-dir` 不移动它。Python API 未指定日志路径时保留结果目录内的 `transcribe.log`：cache hit 不改写首次日志，已有 manifest 的重建尝试追加，日志缺失时可重新创建。日志不属于公共结果合同。
