# 转写 Benchmark

本文主要面向维护者、开发者和执行 benchmark 任务的 Agent，普通转写用户无需阅读。它是 benchmark 方法、数据、reference、运行、恢复、报告和维护规则的唯一详细说明；当前可观察行为由 `benchmark/` 实现和对应测试共同验证。

benchmark 使用 Cohere 原生切片，评测本地模型的转写速度和参考错误率。测试素材仅在独立的数据准备流程中下载。

## 数据来源与准备

先按[环境说明](#模型与环境)同步 benchmark 依赖组，再准备数据。

数据源记录在 [sources.json](sources.json)：LibriVox 的中文《呐喊》和英文 *The Great Gatsby*，均标记为 Public Domain Mark 1.0。首次正式准备必须显式下载并固定摘要：

```powershell
uv run --no-sync python -m benchmark.prepare_audio --pin-sha256
```

该命令会访问网络、写入本地测试音频并固定来源摘要。Agent 仅在用户明确要求首次准备或更新 benchmark 数据身份时运行它，不得把它作为普通测试或环境检查的一部分。

提交固定后的 `sources.json`。已有固定摘要时，运行 `uv run --no-sync python -m benchmark.prepare_audio` 校验缓存并重建全部样本。若本地样本档位与下文不符，先重建，再用新报告路径运行。下载和发布均使用临时文件；摘要不匹配会停止。

工具使用项目打包的 FFmpeg 生成 16 kHz 单声道 PCM WAV，再用 benchmark 专用 Silero VAD 为 4、16、64 分钟的嵌套前缀选择截点。每档从音频开头累计，达到目标时若处于静音就直接切分，若仍在说话就顺延到该段语音结束。实际时长记录在 `samples.json` 的 `actual_seconds`，RTF 按 WAV 实际时长计算。默认 300 秒范围内没有安全边界则停止，可用 `--lookahead-seconds` 增大范围。生成文件和原始音频位于被忽略的 `benchmark/data/`。

## 短音频回归样本

[huihui.wav](fixtures/huihui.wav) 是 [Cohere 讨论 #25](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/discussions/25) 的合成音频附件。Windows SAPI 的 Microsoft Huihui Desktop 以 Rate 9 朗读“淅淅沥沥，叮叮咚咚，噼里啪啦，稀里哗啦，叽叽喳喳。”文件为 16 kHz 单声道 16 位 PCM，共 40440 个样本，时长 2.5275 秒。SHA-256 为 `afea63bb5ab4e89ceef79185107fa8cb89e9597bdca7f7b35640247c917704ff`。复测直接读取仓库中的固定 WAV。

该样本用于观察重复循环、非法 UTF-8 和重试耗尽时的处理，详见[调查记录](../docs/active/cohere-generation-investigation.md#huihui-合成语音复现)。当前 benchmark 命令不运行该样本。它独立于长音频矩阵，不计入 RTF 或 CER/WER 汇总。

## 固定 Reference

提交到 [references/](references/) 的六个 UTF-8/LF 文本片段为中英文 4、16、64 分钟样本提供累积 reference。`manifest.json` 记录作品、作者、朗读者、音频和固定底本 URL，并把每个片段的原始 SHA256、每个 WAV 的 SHA256 与 `benchmark/data/samples.json` 绑定。运行期只读这些文件，不生成、修复或改写 reference。

Reference 以公版原著底本为正文来源，并用 Qwen3-ASR 的 `project-slicing` 和 `provider-native` 去重输出辅助定位，再对底本外口播、朗读/底本冲突和 16、64 分钟截点进行局部人工听校。4 分钟截点用本地 faster-whisper-small 分别转写切点两侧的短片段，与底本核对。人工听校并非对整段录音进行了全量逐字听写式校订；因此该 Reference 是固定评估基准，而不是完整录音 ground truth，Reference CER/WER 也不应表述为绝对准确率。

NFKC 仅用于评测，不改写转写结果。中文 hypothesis 与 reference 对称执行 NFKC，再删除 Unicode 空白和标点，以 reference 字符数为 CER 分母。英文两侧执行 NFKC、`casefold` 后提取 Unicode 单词，保留词内 `'` 和 `’`，以 reference 词数为 WER 分母。标点单独按 Unicode 标点计数。

## 模型与环境

开发环境使用 `uv sync --extra cuda --group benchmark`，另按[安装说明](../references/ERROR-HANDLING.md#模型安装)准备两个模型。仅验证 Nano 时也可用 `cpu` extra。benchmark 组为数据制备提供打包的 ffmpeg，并通过 faster-whisper 提供数据制备所需的 Silero VAD。常规转写不需要这个组。

模型与生产共用安装目录和[推理模块](../scripts/asr/cohere.py)。旧模型对照可在提交 `4529525` 复现，原 Cohere 对照对应 `0bb449d`。历史产物留作分析，切换代码或依赖后另开报告。

- 两个模型均使用[生产默认执行策略](../references/ERROR-HANDLING.md#execution-policy)，与生产共用原生切片、分批生成、逐词对齐、跨片时间换算和正文拼接。语言参数只选择样本和评分，模型使用自动语言。JSON 和 CER/WER 使用时间戳修复前的原始正文，简繁差异计入中文错误率。
- `status=succeeded` 表示评测完成。另看 JSON 的 `transcript_acceptance` 判断生产转写验收结果。通过对齐校验、修复和非空检查为 `accepted`，切片或整段对齐失败为 `alignment_error`，修复后无可识别语音为 `no_speech`。评测不执行全文语种检测、分句或 artifact 发布。缺少验收状态或模型配置中缺少 seed 的成功记录不能续跑，请使用新报告路径。
- JSON 分列解码、切片和推理耗时，记录切点、每片首尾词时间、对齐异常及未对齐词数。异常计入诊断，不自动丢弃正文。GPU 还记录模型加载后的可用显存与本轮 PyTorch 峰值已分配、预留显存（MiB）。预留值不包括驱动和其他进程。显存不足时保留失败记录，不降批量或换模型。

## 运行与恢复

真实 benchmark 会加载本地模型、执行预热并处理长音频，可能长时间占用 CPU、GPU、内存和磁盘。默认完整矩阵为 2 种语言 × 2 个生产 Provider × 3 档长度（4、16、64 分钟）× 1 次，即 12 个正式 run，另有各模型配置的预热：

```powershell
uv run --no-sync python -m benchmark
```

只有任务明确需要真实性能或准确率证据时，才运行覆盖目标行为的最小筛选矩阵；完整矩阵仅在用户明确要求时运行。未执行真实 benchmark 时，应说明验证范围，不得声称已验证真实性能、RTF 或转写准确率。

Provider、语言和时长可以重复提供。每份报告只使用一组执行参数，续跑省略的参数继承已有配置。比较不同组合时分别指定报告路径。

| 参数 | 期望输入形式 | 作用 |
| --- | --- | --- |
| `-h`、`--help` | 不接收值 | 显示命令帮助和可选参数后退出。 |
| `--provider` | `cohere` 或 `cohere-nano`；每次一个值，可重复提供 | 选择参与 benchmark 的 Provider；新报告省略时包含两个 Provider，续跑省略时继承已有报告。 |
| `--language` | `zh` 或 `en`；每次一个值，可重复提供 | 选择参与 benchmark 的语言；新报告省略时包含全部语言，续跑省略时继承已有报告。 |
| `--minutes` | `4`、`16` 或 `64`；每次一个整数，可重复提供 | 选择参与 benchmark 的音频长度；新报告省略时选择全部三档，续跑省略时继承已有报告。 |
| `--batch-size` | 正整数 | 覆盖每批最多处理的音频切片数。 |
| `--cpu-threads` | 正整数 | 覆盖 PyTorch CPU 算子内部线程数。 |
| `--repetitions` | 大于等于 `1` 的整数 | 设置每个 Provider、语言和时长组合的重复次数；新报告省略时为 `1`，续跑省略时继承已有报告。 |
| `--report` | JSON 文件路径，例如 `benchmark/reports/experiment.json` | 指定报告及恢复点；省略时为 `benchmark/reports/<当天日期>.json`，Markdown 摘要写入同路径、同文件名的 `.md` 文件。指向已有报告时进入续跑。 |

例如，固定 Nano 的批量和线程数，对中英文 4 分钟样本各测三次。

```powershell
uv run --no-sync python -m benchmark --provider cohere-nano --minutes 4 --batch-size 4 --cpu-threads 8 --repetitions 3 --report benchmark/reports/nano-b4-t8.json
```

同时选择两个模型时，显式参数对两者都生效，未指定的参数按各自默认值解析。终端逐项显示序号、模型、语言、时长，完成时显示耗时、RTF、参考错误率和可用的显存统计。

新报告会冻结 Provider、语言、时长、重复次数和显式指定的执行参数。续跑时，显式参数规范化后必须与完整 config 一致，成功记录中的模型配置也须匹配当前解析结果。变更矩阵或执行参数必须使用新报告路径。

全部组合成功时退出码为 `0`。仍缺少成功结果时，命令列出未完成的 run ID 并返回 `1`，使用原命令续跑。

当前格式 JSON 会原子保存恢复点，Markdown 摘要也通过原子替换发布：成功 run 按 identity 跳过，失败 attempt 保留并在下次执行时追加重试。报告中的 `comparison_policy` 必须与当前指标策略完全一致，否则必须使用新报告路径。旧格式不迁移、不重评分，也不为已有成功 run 重新计算指标；缺少当前硬件身份、session 或 warmup 信息的旧报告必须使用新路径。

每个仍有待执行项的 Provider 启动一个持久 worker 子进程。正式 run 所需的每种模型加载配置首次出现时，worker 使用该 run 相同的音频完成一次不计入统计的预热，然后在同一 session 中复用 prepared model。语言和时长不影响模型加载。worker 意外退出时当前 run 失败，后续 run 在新 session 中重新预热。续跑也总是创建新 session 并重新预热待执行配置；若没有待执行项，则不启动 worker。

worker 启动必须在 30 秒内返回协议握手。warmup 和正式 run 的响应超时为 300 秒与音频时长 5 倍中的较大值；超时的当前操作记为失败并终止复用该 worker，后续 run 在新 session 中重新预热。

顶层 `environment` 将 CPU 型号、逻辑核心数、物理内存总量以及按设备序号排序的 GPU 型号和总显存记录为硬件身份。续跑前会重新采集并严格比较这些字段；不同或缺失时，在 worker 启动前拒绝并要求使用新报告路径。不支持跨设备续跑。系统、Python、commit、依赖和代码声明的模型 revision 是只展示的审计信息，不参与自动续跑判断；代码、依赖或模型变化后仍应主动使用新报告路径。

模型加载前核对安装身份和权重 SHA256。顶层 `environment.audit.model_revisions` 是代码声明快照，实际加载配置见成功 run 的 `model_configuration`。每个 worker 只处理一个模型，预热成功后跨语言和时长复用。

## 计时与报告

正式 wall time 从读取 WAV 头前计到收到 worker 响应，包含实际转写、诊断和转写验收，不含模型预热和报告评分。`provider_stage_seconds` 从原生切片完成计到正文拼接完成，不含后续诊断统计与整段验收。

两个模型均与生产共用[异常分片重试](../references/ARCHITECTURE.md#cohere-异常分片重试)。计时和 `batch_count` 包含重试，切点和片数按替换后的子片统计。未解决的原始片计入 `alignment_errors`，诊断保留候选文本，`transcript_acceptance` 标为 `alignment_error`。

默认每段音频由两个模型各测一次，分别列在各自的表格中。Markdown 的 Runs 列记录该模型、语言、时长组合的成功次数。只有一次成功时直接显示实测值；多次成功时标注 median，耗时、RTF、参考错误率和标点数分别取中位数。需要评估波动时，用新报告路径筛选对应组合并增加重复次数。

JSON 保留冻结 config、原始 run、失败、预热、session、环境、模型 revision、wall/Provider stage 和 RTF。报告级 `reference_set` 固定 manifest、音频和规范化 reference 摘要；每个正式 run 记录 `audio_sha256`，每个成功 run 记录以 reference 为分母的 `reference_comparison`。报告与 reference manifest 都只支持当前结构，不包含内部 schema 版本。“测试设备”中的物理内存和 GPU 总显存仅表示硬件容量。

## 开发与维护

- 修改 runner、worker、预热、指标或报告摘要时，运行 `uv run --no-sync python -m pytest tests/test_benchmark.py tests/test_cli_output.py`。
- 修改固定 reference、样本身份、报告恢复或验证边界时，运行 `uv run --no-sync python -m pytest tests/test_benchmark_reference.py`；若同时改变 CLI、runner、worker、指标或报告摘要，再运行上一项中的对应测试。
- 变更跨越 benchmark 与生产 pipeline 或公开合同时，在聚焦测试通过后运行完整 `uv run --no-sync python -m pytest`，并同步检查相应的长期架构或错误处理文档。
- `benchmark/data/`、`benchmark/tmp/` 和 `benchmark/reports/` 是被忽略的本地或生成内容，不应提交。提交到 `benchmark/references/` 的固定 reference 和 manifest 属于 benchmark 数据合同，不得由运行期自动修复或改写。
