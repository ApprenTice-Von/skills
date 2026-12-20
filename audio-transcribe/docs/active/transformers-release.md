# 将 Transformers 切回正式版

项目仍固定在修复中文时间戳漏字的提交 `7e9e270`。切换前先确认 [PyPI 稳定版](https://pypi.org/project/transformers/)包含 [PR #51946](https://github.com/huggingface/transformers/pull/51946) 的修复。

## 验收条件

在隔离环境用候选版本复跑[迁移时的时间戳对照](../completed/cohere-transcribe-2.md#中文时间戳对照)。完整版和 Nano 都要逐段核对正文与时间戳字符覆盖，检查时间边界、真人长音频的局部偏移和跨片对齐。旧版漏字时接口也没有报错，仅检查错误计数无法发现回归。

原机复测脚本位于 `tmp/cohere-probe/`，包括 `fixed_probe.py`、`auto40_probe.py` 和 `audit_fixed.py`，未纳入版本控制。

验证通过后，记录实测版本和结果，更新 [依赖声明](../../pyproject.toml)、[锁文件](../../uv.lock)及安装说明。同步调整 [Runtime](../../scripts/asr/cohere.py) 和[依赖检查](../../scripts/check_dependencies.py)中的来源校验、[生产结果身份](../../scripts/pipeline.py)和 [benchmark 配置](../../benchmark/cohere.py)中的提交标识及相关测试。
