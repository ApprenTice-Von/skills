# 开发实现约束

本文面向修改本 Skill 的开发者，保存运行故障中已经确认的实现易错点。普通转写、安装和恢复使用 [SKILL.md](../SKILL.md) 与[错误处理](ERROR-HANDLING.md)；模块职责、数据流及公共合同见[架构](ARCHITECTURE.md)。修改相关实现时按对应章节读取，不要求运行 Skill 时加载全文。

## 暂存目录与日志初始化

Windows 下的模型下载暂存目录使用随机名称加独占 `mkdir` 创建，继承父目录 ACL；不得使用 `mkdtemp`、`TemporaryDirectory` 或 `mkdir(mode=0o700)` 创建这类业务目录，否则可能排除沙箱身份并导致创建后写入失败。现有实现入口为 `scripts/io_utils.py`。该规则不改变 Pytest 的沙箱外执行要求。

日志通过标准库 `logging` 与 `logging.captureWarnings(True)` 管理（见 `scripts/process_logging.py`）。打开日志文件失败时不改动 logger 状态，不继续业务，不回退到未知目录，也不输出未建立的 `Full log` 路径。setup 不为初始化 cache 或日志顺便创建模型或结果目录。依赖检查报告与日志文件均使用唯一时间戳与随机后缀，原子写通过 `tempfile.mkstemp` + `flush` + `os.fsync` + `os.replace` 完成（Windows 下不做目录级 `os.open` + `fsync`）。

## 依赖导入兼容

检查器在单次子进程中按基础依赖、PyTorch、Cohere 依赖顺序逐模块 `try/except` 探测，并收集 PyTorch/CUDA/BF16 与 transformers 固定提交状态。`cohere:imports` 失败时两个模型均不可用。探测失败保留正在导入的模块、异常类型、缺失模块名和原始异常链，完整 traceback 写入已建立的日志。

必需依赖、导入兼容异常及 CUDA build/runtime 的故障恢复边界见[连续导入兼容](ERROR-HANDLING.md#连续导入兼容)，不得通过吞掉异常消除表面失败。

## 模型身份校验

安装校验（`scripts/model_identity.py`）要求 `.model_identity.json` 是无重复键且仅包含字符串 repo/revision 的 JSON 对象，并与固定配置完全匹配；权重、配置、分词器和对齐分词器必须存在且非空。setup 复用、依赖检查、自动 Provider 候选检查和运行时使用相同规则。模型加载仍负责识别文件内容是否可用。

生产仅在公共缓存未命中或损坏时加载本地模型。benchmark 按 Provider 顺序在进程内加载一次模型，加载前核对模型权重 SHA256，预热成功后复用并在切换 Provider 前释放。安装修复见[模型安装](ERROR-HANDLING.md#模型安装)。

## Alignment 接受与修复

- 合并各片并换算到全局时间后，修复前校验整段 Provider candidate 的有限数值、`end >= start`、`probability is None` 和严格字符归属。
- 局部修复保留符合范围和顺序的原始精度，包括正时长亚毫秒 item。部分越界或重叠的 item 按整段音频边界和前一保留 item 的结束时间裁剪，完全越界或在音频末尾耗尽后无法保留的 item 直接移除。
- 边界内的零时长 item 和重叠后没有正时长的 item 组成连续串。每串至多四项时归入相邻的正时长 item，优先选择未被分句标点隔开的相邻项，其次比较时间距离，距离相同取前项。归并保留目标时间范围。超过四项或没有正时长邻项的串移除。
- 移除 item 时只移除它拥有的字符，保留其余标点和空白。归并时从清理后的源文本取连续片段，保留项间空格。只有可跳过字符残留且无 item 时，将整段文本和 items 置空。
- 修复只发生在接受 Provider candidate 时。accepted item 与公共结果中的 item 始终满足 `0 <= start < end <= duration`、`start >= previous_end`、`probability is None` 和非空 item 文本。读取公共产物时严格校验字段，禁止用强制转换修补错误。
- 句子分段的数据流见[架构](ARCHITECTURE.md#alignment-与分句)。
- Provider 返回意外的结果 shape 时，先检查固定依赖版本和 adapter，再考虑更改公共 artifact schema。不得在公共 artifact 中存储第三方模型对象、原始 Provider response 或大型内部 metadata。

完整结果的非空要求与发布停止边界见[错误处理](ERROR-HANDLING.md#alignment-与空结果)，不得通过放宽接受条件规避失败。

## 发布诊断与日志过滤

整段转写最多记录一次聚合修复警告，包含各类处理计数和被处理时间戳的原始范围，不包含正文。成功原子安装 `transcript.json` 和 `manifest.json` 后记录 INFO 级别发布诊断（包含 `audio_id`、`config_digest` 和正文 `digest`），不包含转写文本，失败不记录发布成功，不增加公共审计字段。

可以使用精确的 logger/message-prefix filter 过滤已知的嘈杂第三方警告（如 `transformers.generation.utils` 的 `pad_token_id` 提示）。不得抑制未知警告或异常。
