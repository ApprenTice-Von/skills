# 架构

`audio-transcribe` 拥有本地音频解析、转写和公共产物发布。总结与字幕 Skill 只通过公共 loader 导入结果，各自拥有导入后的本地快照。

## 控制流与数据流

```text
本地音频 -> ready Provider 与 resolved request -> 逐文件 SHA-256 与解析缓存
  -> config_digest -> 完整公共结果复用或 workspace 恢复
  -> 按需整段推理 -> alignment 校验与修复 -> 全文语种检测 -> 句子分段
  -> 候选 bundle 验证 -> 正文发布 -> manifest 最后发布
```

源码、模型和 `.venv` 独立于运行数据目录。CLI 日志始终位于 `<data-dir>/.cache/logs/`，不随结果搬迁。Python API 可以显式指定日志；未指定时保留结果目录内的 `transcribe.log`。路径配置见[运行目录](ERROR-HANDLING.md#运行目录与写入失败)。

目录 CLI 先收集候选路径，按绝对路径的 `casefold()` 排序，同值时按原路径排序。一次命令只解析一次 Provider 和执行配置，随后逐项进入单文件流程。首次需要推理时才加载 Runtime，后续文件复用实例。每次调用重新设置随机种子、切片和时间偏移，切片批次不跨文件。全命中或只需快照恢复时不加载模型。

目录、递归选项及处理顺序不参与结果身份。每项独立加锁、验收和发布，汇总只记录本轮各路径的处理结果，中断后仍按单文件缓存规则恢复。

## 模块边界

| 模块 | 职责 |
| --- | --- |
| `scripts/transcribe.py` | CLI 参数、进度显示、结果输出和退出码 |
| `scripts/pipeline.py` | Provider 与请求解析、按需加载 Runtime、单文件身份、结果复用、恢复与发布 |
| `scripts/batch.py` | 目录扫描、顺序调度、进度回调、共享故障识别与结构化汇总 |
| `scripts/input_cache.py` | 可再生的解码长度缓存 |
| `scripts/asr/errors.py` | 无可识别语音的共享异常 |
| `scripts/asr/cohere.py` | 模型加载、原生切片、生成、词级对齐及跨片时间偏移 |
| `scripts/asr/alignment.py` | alignment 接受、字符归属、时间戳修复与验证 |
| `scripts/language_detection.py` | Lingua 候选语种、检测策略和全文语种判断 |
| `scripts/artifacts.py` | 候选 bundle、自验证、锁与 manifest-last 发布 |
| `scripts/model_identity.py`、`model_artifacts.py`、`setup/` | 本地模型身份和环境安装校验 |
| `packages/audio-transcribe-contract/` | 独立于模型运行时的公共类型及只读 loader |

## 身份与缓存

- `audio_id` 是输入文件字节 SHA-256，与路径无关。
- `config_digest` 是 canonical resolved request 的 SHA-256，包含实际模型 revision、执行策略、原生处理配置、alignment 修复和语种检测策略。
- `audio_id + config_digest` 定位公共结果。正文 SHA-256 标识该次发布的完整文件字节；同身份的损坏修复可以重新发布不同正文。

默认 PyAV 解码为 16 kHz 单声道 PCM，`input.json` 只缓存采样数并绑定音频和解码依赖。命中仍核对模型安装和公共结果。Cohere 自动识别语音。请求的 `language_detection` 记录检测器、版本、候选语种及精度模式并参与配置摘要，检测结果只写入转写正文和私有快照。

生产调用 Cohere 的原生能量切片，逐批生成并对齐，按每片实际采样数累计全局时间偏移。以中日文字为主的正文直接拼接，其余使用空格。Silero VAD 仅用于准备 [benchmark](../benchmark/README.md) 音频样本。

### Cohere 异常分片重试

完整版 `cohere` 和 `cohere-nano` 都在拼接前检查各片。正文含 U+FFFD、对齐器报告错误或未对齐词、时间戳项无法按顺序覆盖正文，都会触发重试。另一个触发条件是生成序列缺少 EOS 且正文中有 1 至 8 个字符的单元连续重复至少 8 次，标点也参与匹配。单独缺少 EOS 或正常结束的重复文本不触发这条规则。

每个异常片只拆分重试一次。在片长的 40% 至 60% 之间每隔 10 ms 比较 80 ms 窗口的平均平方幅度，取能量最低的中心采样点。两个子片连续、无重叠，遵守原批量上限。保留其余原生片的首轮结果。子片按相同规则检查，整文件仍须通过最终验收。没有完整窗口、重试仍异常或两个子片都没有时间戳时，按[对齐失败](ERROR-HANDLING.md#alignment-与空结果)处理。

生产与 benchmark 共用 `execution_policy` 中的 `chunk_retry` 策略，策略参与配置摘要。原配置的结果仍可读取，新请求不会命中旧配置的缓存。

## Alignment 与分句

整段推理结果按音频总时长校验并修复时间戳，规则见[接受与修复约束](DEVELOPMENT.md#alignment-接受与修复)。修复后的正文和 items 保留原有字符形式。生产流程不执行 NFKC。句子分段从合法 alignment 生成，保留时间精度；SRT 毫秒取整属于字幕消费者。

Lingua 在 Cohere 支持的 14 种语言中对修复后的全文检测一次。`transcript.language` 使用小写 ISO 639-1 代码，无法判断时为 `und`。混合语音只记录全文主要语种，不影响转写和时间戳。

## 私有 workspace

`results/<audio_id>/<provider>-<config_digest>/workspace/result.json` 保存语种、修复后的正文和全局 items，损坏或结构不兼容时重新推理。

## 公共 contract 与发布

`audio-transcribe-contract` 0.6.0 接受公共 schema 6。两个公共文件可保持字节和相对路径一起移动，不依赖模型、原音频或 workspace。旧 schema 不自动迁移、不删除；需要新格式时重新运行生产入口。

manifest 包含音频身份、resolved request、正文相对路径及 SHA-256；正文包含一致的身份、Provider、语言、duration、`segments` 与 `items`。消费者必需字段严格验证；来源配置为有限 JSON 对象并参与 canonical digest，loader 不解释生产端模型、batch、worker 或切片策略。生产端负责实际配置合法性。

`load_result()` 完整校验形状、摘要、路径包含关系、时间轴和跨文件身份，返回内存 snapshot。`load_manifest()` 只校验元数据与路径，不能认证正文。修改返回对象不写回磁盘。

发布与恢复在 result lock 内进行：先验证 staging 中完整候选，再替换正文，最后原子发布 manifest。多文件替换不构成整体原子事务，异常后尝试回滚，下次读取必须完整验证。

有效完整 bundle 直接复用；有效但身份不匹配的 manifest 拒绝覆盖。损坏结果优先从合法 `workspace/result.json` 恢复，快照不可用时重新转写。恢复正文 digest 不变时保留原 manifest 字节，变化时仅更新正文摘要；候选验证失败保留旧公共文件。
