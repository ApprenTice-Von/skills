# Cohere Transcribe 2 迁移交接

分支 `refactor/new-model-for-transcribe`，起点 `a1c0d6e`。2026-12-17 先精简 benchmark，允许在独立环境用短音频验证新模型。**完整测试留到 12 月 18 日。旧模型基线收齐之前，保持生产代码、依赖锁、模型和推理策略不变。**

## 下一步

当前尚未运行本次基线。先读 [开发约束](../../AGENTS.md) 和 [benchmark 方法](../../benchmark/README.md)。以下命令在 `audio-transcribe` 目录执行，正式命令留到明天。

1. 检查工作树和提交号，确认两个旧模型及 Qwen 对齐器可用，核对固定音频和 reference。已有样本无需重新固定摘要。避免并行占用 CPU 或 GPU。
2. 使用新报告路径启动。相同提交、环境、模型和样本下中断时原命令续跑。发生变化则另起报告。

```powershell
uv run --no-sync python -m benchmark --minutes 8 --minutes 64 --repetitions 1 --report benchmark/reports/pre-cohere-20261218.json
```

3. 核对 faster-whisper-small（CPU）、Qwen3-ASR-0.6B + ForcedAligner（CUDA）各覆盖中英文、8/64 分钟、原生和项目切片并发，合计 16 个不同组合成功。缺项先修复再续跑。保存本地 JSON 和 Markdown，将提交号、环境、报告位置及分组结果摘要写回此文，生成报告不提交。
4. 每组比较耗时、RTF、推理阶段耗时、Reference CER/WER 和切片加速比。固定底本只做过局部听校。单次结果接近或异常时再定向复测。原生允许模型内部切片，项目路径还包含规划、合并和发布，两者差值不能全部归因于并发。

## 开发顺序与取舍

- 默认矩阵从 96 次缩到 16 次，保留按需筛选与重复、模型预热、独立工作区和恢复。历史报告 `2026-09-04.json` 中 32 组的三次文本均一致，按历史正式计时估计约从 416 分钟降到 84 分钟。历史数据只用于估算。
- 旧基线完成后，使用同一套本地推理实现接入 [Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)（可用 GPU 优先）与 [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)（仅 CPU）。先验证原生语言检测、长音频切片、时间戳和静音处理。检查 8 GB 显存下的批量上限，避免重复切片。选定后失败不静默换模型。
- 同口径跑新模型 16 项，按设备与旧模型比较。仅在有实测收益或恢复、资源限制等具体需求时保留自建调度、VAD 和切片。删除旧接入前处理音频解码和 VAD 对 faster-whisper 的依赖。最终推理行为若变化，复测受影响组合。
- 验收覆盖 [结果身份、缓存与公共合同](../../references/ARCHITECTURE.md)、无语音退出、时间戳及下游读取。同步安装流程、CLI 和相关文档，运行完整测试、静态与文档检查。完成后归档交接记录。
