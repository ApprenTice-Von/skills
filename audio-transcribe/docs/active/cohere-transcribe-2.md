# Cohere Transcribe 2 迁移交接

分支 `refactor/new-model-for-transcribe`，起点 `a1c0d6e`。**旧模型基线收齐之前，保持生产代码、依赖锁、模型和推理策略不变。**

## 下一步

**待执行的下一步是旧模型完整基线。** 由用户在独立终端运行。确认全部 24 个组合成功后再继续 Cohere 能力验证，运行期间避免其他 CPU 或 GPU 密集任务。 先读 [开发约束](../../AGENTS.md) 和 [benchmark 方法](../../benchmark/README.md)。以下命令在 `audio-transcribe` 目录执行，使用项目 `.venv`，不要激活 Cohere 实验环境。

1. 检查工作树和提交号，确认两个旧模型及 Qwen 对齐器可用，核对固定音频和 reference。已有样本无需重新固定摘要。
2. 使用新报告路径启动。相同提交、环境、模型和样本下中断时原命令续跑。发生变化则另起报告。

```powershell
git status -sb
git rev-parse HEAD
.\scripts\check_dependencies.bat
uv run --no-sync python -m benchmark --report benchmark/reports/pre-cohere-20261218.json
```

3. 核对 faster-whisper-small（CPU）、Qwen3-ASR-0.6B + ForcedAligner（CUDA）各覆盖中英文、4/16/64 分钟、原生和项目切片并发，合计 24 个不同组合成功。缺项先修复再续跑。保存本地 JSON 和 Markdown，将提交号、环境、报告位置及分组结果摘要写回此文，生成报告不提交。
4. 每组比较耗时、RTF、推理阶段耗时、Reference CER/WER 和切片加速比。固定底本只做过局部听校。单次结果接近或异常时再定向复测。原生允许模型内部切片，项目路径还包含规划、合并和发布，两者差值不能全部归因于并发。

## 12 月 18 日样本准备

已用固定源重建中英文三档样本并校验全部六份 WAV 和累积 reference，16 和 64 分钟的音频摘要及累计正文保持一致。下方 12 月 17 日的耗时估算和并发配置只适用于当时的矩阵。

## 12 月 17 日交接状态

- `11d119b` 完成 benchmark 轻量化。默认 16 项，保留显式指定 16/32 分钟和多次重复。历史报告 `2026-09-04.json` 的 32 组内三次文本均一致。按历史计时估计正式运行从 416 分钟降至约 84 分钟，另留预热时间。Whisper 并发配置依赖时长，保留相同样本预热。
- 配置解析改读 WAV 头，旧计时口径的报告不能续跑。缺项退出码为 1，终端列出未成功项。已修正 Windows 子进程中文编码和无 pip 环境的依赖记录。71 项聚焦测试、Ruff、Pyright 通过。
- 本机 i9-13900HX、RTX 4060 Laptop 8 GB，按现有锁文件离线建立 Python 3.12 环境，从本机已安装 Skill 复制旧权重至项目忽略目录。25 项依赖检查通过，两个 Provider 就绪，4 份音频及对应 reference 校验通过。只解析了 16 项配置，未运行旧模型推理。Whisper 项目路径 8/64 分钟分别为 3×8、12×2（worker × 线程），原生 1×24。Qwen 为 BF16、batch 4。

## Cohere 短样本实测

隔离目录 `tmp/cohere-probe/` 仅本机可用，脚本和权重不提交。Transformers 5.27.1，复用已安装环境的 PyTorch 2.13.0+cu126 与 torchaudio 2.11.0+cu126。输入为固定中英文 8 分钟 WAV 各自开头 10 秒，指定语言，开启 `return_alignment_logits`，用 `align_word_timestamps` 对齐。耗时含预处理、推理与对齐，排除模型加载，无预热，不能据此推算长音频性能。

| 规格与 revision | 设备 | 中文 / 英文耗时 | 结果 |
| --- | --- | --- | --- |
| Nano `d99838e261282b5198596c33d7a106ca66230ff0` | CPU FP32，24 线程 | 1.61 / 1.29 秒 | 均返回正文与时间戳，未验证纯 CPU 依赖包 |
| Transcribe 2 `e7a14c47621a0b2f905fe22e42f601ac0e218201` | CUDA BF16 | 3.52 / 1.63 秒 | 均返回正文与时间戳，PyTorch 峰值分配约 4190 MiB |

两款权重均通过 SHA256 校验。完整版中文正文以「呐喊,秩序。这是」开头，第一个时间戳却是 3.12 秒的「这」，对齐接口未报错。短样本峰值不代表长音频批处理的显存需求。

**迁移前先解决中文时间戳漏字。** Nano 对中文前 40 秒自动分成两片，合并后的正文有 125 个汉字，时间戳仅覆盖 103 个，且未报告对齐错误。当前处理器逐个解码中文 token 时，字节回退的汉字可能无法映射到对齐标签。复用同一份 logits，把汉字逐字分隔、保留英文整词并走空格分词对齐，计数恢复为 125 个且无重叠。该实验尚未核对逐字时刻和完整字符归属，不能直接作为发布实现。保留原始正文，校验文字与时间戳的对应关系，禁止仅拼接时间戳片段生成正文。

Nano 自动语言模式能转写中文 40 秒和英文 10 秒，但当前输出没有明确语言标签。删除外部语言检测前，先解决 `request.language` 和中文规范化的语言来源。实验记录见隔离目录内的 `cpu.log`、`gpu.log`、`auto.log`、`alignment.log`。

## 基线完成后的开发顺序

- 旧基线完成后，使用同一套本地推理实现接入 [Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)（可用 GPU 优先）与 [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)（仅 CPU）。先验证原生语言检测、长音频切片、时间戳和静音处理。检查 8 GB 显存下的批量上限，避免重复切片。选定后失败不静默换模型。
- 用相同的六份音频和两种模式跑新模型 24 项，按设备与旧模型比较。仅在有实测收益或恢复、资源限制等具体需求时保留自建调度、VAD 和切片。删除旧接入前处理音频解码和 VAD 对 faster-whisper 的依赖。最终推理行为若变化，复测受影响组合。
- 验收覆盖 [结果身份、缓存与公共合同](../../references/ARCHITECTURE.md)、无语音退出、时间戳及下游读取。同步安装流程、CLI 和相关文档，运行完整测试、静态与文档检查。完成后归档交接记录。
