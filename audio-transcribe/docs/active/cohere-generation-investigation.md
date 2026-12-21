# Cohere Transcribe 2 生成异常与时间戳调查

2026-12-21，基于 `a4932f2`。本文记录调查证据和待验证方案，不改变[生产验收规则](../../references/DEVELOPMENT.md#alignment-接受与修复)。上游议题尚未提交。

## 先看结论

生成阶段已经出现非法 UTF-8 或长串重复。解码时，一个坏字节又可能使同一串内的合法汉字丢失。随后，对齐器可能跳过损坏的字符，也可能因标签太多而无法分配时间。三个环节各有独立的复现和验收条件。

建议优先验证生成时的 UTF-8 约束，同时独立向 Tokenizers 讨论解码兼容性。重复循环另做模型实验。继续严格校验字符覆盖，不根据下一项猜字，不通过删除重复文本或放宽时间戳条件发布结果。

## 样本与环境

原批次含 40 条中文 B 站视频音频，27 条成功、4 条无语音、9 条失败。仅重跑失败的 9 条，不能据此估计其余样本的错误率。原命令在首个致命错误处停止，调查时继续统计每个原生分片，未发布结果。

- Windows、Python 3.12、RTX 4060 Laptop GPU，`cohere`，CUDA BF16，batch size 16，CPU 线程 4，seed 0，自动语种。
- Cohere Transcribe 2.0 revision `e7a14c47621a0b2f905fe22e42f601ac0e218201`，Transformers `5.28.0.dev0`（[固定提交](https://github.com/huggingface/transformers/tree/7e9e270f4cc745639346a7a334924d672c1866fd)），Tokenizers 0.23.3，PyTorch 2.13.0+cu126，Torchaudio 2.11.0+cu126。
- 在 Skill 目录运行 `uv run --no-sync python -m scripts.transcribe "<本地音频>" --provider cohere --data-dir "<隔离的数据目录>"` 可复现生产入口。逐片调查须另行保留 [infer](../../scripts/asr/cohere.py) 的生成 ID、解码正文和原始对齐行之间的对应关系，避免通过正文重新编码推断 EOS 或原始 token 数。

### 逐片清单

分片从 1 开始。第二列的括号表示该片正文中 U+FFFD 的数量。第三列的所有分片均返回零个时间戳项。第四列保留了 CTC 时间戳。不同分片的异常可能出现在同一个文件中。

| 样本 | 正文损坏 | CTC 容量不足 | 词边界优化失败 | 总片数 |
| --- | --- | --- | --- | ---: |
| BV1DM411J7SC | 2（5）、5（4）、6（2） | — | — | 8 |
| BV1Uj411X7Nq | 3（505）、7（2） | — | — | 17 |
| BV1qM4y1H7dg | 2（158） | — | — | 3 |
| BV1ZX4y167ST | 8（505）、15（470） | — | — | 20 |
| BV1E8411A7ec | 1（420） | — | — | 12 |
| BV1TX4y1e72J | — | 2、8 | — | 14 |
| BV1uM4y1s72J | — | 4 | — | 4 |
| BV1BF41127Pb | 2（72）、7（182）、15（130）、24（21） | 4、5、6、12、14、16、21、25、26 | 23、27 | 30 |
| BV1584y1V7uM | 11（373） | 5、13、17、21 | 12 | 22 |
| 合计 | 14 | 16 | 3 | 130 |

这三类共涉及 33 片。其余片未必识别正确，例如 BV1BF41127Pb 第 3 片出现长串重复标点，未触发上述三类错误。

## 非法字节在哪里产生

[字符归属校验](../../scripts/asr/alignment.py)中 `expected` 来自时间戳项，`actual` 来自完整正文。表中前五条的首个错位索引依次为 429、306、231、715、63，均与原日志一致。遇到片尾损坏时，下一项甚至可能来自下一片。

对以下两条另行截取生成 ID，确认重新解码的异常片正文与首次调查一致。其余样本仅确认正文含替换字符，尚未逐条验证原始字节。

- BV1DM411J7SC 第 2、5、6 片均有 EOS。分别出现缺少续字节、多余续字节和不完整字符。下节前三组字节来自这三片。
- BV1E8411A7ec 第 1 片长度达到 512 token，无 EOS，尾部循环生成 420 个非法字节 token，正文仅前段有 63 个时间戳项。日志中的“奶”来自后续项，不能用它填补 420 个替换字符。

[Transformers PR #51946](https://github.com/huggingface/transformers/pull/51946) 处理合法 byte fallback 字符在时间戳分词时被拆散的问题。本次捕获的字节在完整解码前已不合法。

### 复现一：ByteFallback 连带丢失合法字符

以下两段均在上述环境从 Skill 目录独立执行过，可分别将代码通过 PowerShell here-string 传给 `uv run --no-sync python -`。第一段只需 Tokenizers。

```python
from tokenizers.decoders import ByteFallback

for raw in ("E58AE5BC83", "E6839C9C", "E887", "E5BC83"):
    data = bytes.fromhex(raw)
    pieces = [f"<0x{b:02X}>" for b in data]
    print(
        raw, ascii(ByteFallback().decode(pieces)), ascii(data.decode(errors="replace"))
    )
```

| 输入 | ByteFallback | Python 容错解码 |
| --- | --- | --- |
| E5 8A E5 BC 83 | 5 个 U+FFFD | �弃 |
| E6 83 9C 9C | 4 个 U+FFFD | 惜� |
| E8 87 | 2 个 U+FFFD | � |
| E5 BC 83 | 弃 | 弃 |

[ByteFallback 实现](https://github.com/huggingface/tokenizers/blob/main/tokenizers/src/decoders/byte_fallback.rs)按整串验证，失败时逐字节替换。右列用于显示可保留的信息，不能证明缺失的语音内容或模型意图。更改默认行为会影响现有调用方。

### 复现二：对齐返回成功仍可能缺字

仅使用本地 Processor 和合成分数，无需模型权重、音频或 GPU。全零分数只用于检查流程，时间值不代表真实语音。

```python
import torch
from transformers import AutoProcessor
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import (
    CohereAsrV2AlignmentLogits,
)

p = AutoProcessor.from_pretrained("models/cohere-transcribe-2.0", local_files_only=True)
blank = p.alignment_tokenizer.convert_tokens_to_ids(p.word_start_token)
logits = CohereAsrV2AlignmentLogits(word_timestamp_logits=torch.zeros(1, 8, blank + 1))
mask = torch.ones(1, 64, dtype=torch.long)
for text in ("\ufffd", "奶", "\ufffd奶", "好" * 9):
    row = p.align_word_timestamps(text, logits, mask, language=None)
    print(
        ascii(text),
        ascii(row["chunks"]),
        len(row["unaligned_words"]),
        row["alignment_error"],
    )
```

单独的 U+FFFD 返回空项、零未对齐词和空错误。“奶”和“�奶”都只给“奶”打时间戳，错误字段相同。分词器将替换字符规范化为空白，上游错误字段只反映参与对齐的标签。是否需要另外诊断这种输入，须先与维护者确认。最后一组 9 个“好”有 8 次相邻重复，所需 17 帧超过拆帧后的 16 帧，返回 9 个未对齐词。

## 重复文本为什么不能靠零时长清理

[固定版本的对齐器](https://github.com/huggingface/transformers/blob/7e9e270f4cc745639346a7a334924d672c1866fd/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py)需要每个 CTC 标签至少一帧，相邻同标签间还要一帧空白。最多允许每帧拆二。下表列出四条原日志各自首个失败片，需求为标签数加相邻重复数。

| 样本与分片 | 最低需求 | 最大容量 | 未对齐词数 |
| --- | ---: | ---: | ---: |
| BV1TX4y1e72J 第 2 片 | 505 + 504 = 1009 | 814 | 505 |
| BV1uM4y1s72J 第 4 片 | 348 + 71 = 419 | 338 | 340 |
| BV1BF41127Pb 第 4 片 | 502 + 453 = 955 | 816 | 494 |
| BV1584y1V7uM 第 5 片 | 505 + 503 = 1008 | 868 | 505 |

16 片根本没有时间戳可清理。另 3 片无法在指定窗口内同时满足每词至少 60 ms 的边界约束，保留的 CTC 项分别有 498、478、481 个，最短均约 40 ms。正文损坏片中有时间戳的项也未观察到零时长。现有零时长规则无法识别这些异常，正时长也不能证明重复内容真实。

## 重切对照与局限

对 8 个失败片，在各自长度的 40%～60% 范围内用原生能量搜索切一次，16 个子片同批推理。12 个子片通过字符与时间轴校验，5 个原片的两半均通过。

- 两半通过的有 BV1DM411J7SC 第 2、5、6 片，BV1TX4y1e72J 第 2 片和 BV1uM4y1s72J 第 4 片。
- BV1BF41127Pb 第 4 片两半仍失败。BV1584y1V7uM 第 5 片前半仍循环，BV1E8411A7ec 第 1 片后半仍有非法字符。

批次组成也改变了。尚未控制单片推理的差异，未核对人工参考稿，不能将通过率当作准确率或整文件恢复率。

## 上游拆分与验证顺序

每条候选改动从对应上游独立分支开始，附自身的复现、测试和兼容性说明。先核对当前主线和已有议题。按 [Transformers 贡献指南](https://github.com/huggingface/transformers/blob/main/CONTRIBUTING.md)区分已有议题和可独立提交的小修复。以上复现基于项目固定版本，尚未证明上游主线需要同样的改动。公开材料优先使用合成输入和公开 checkpoint，去除个人路径、视频标识和原始音频。

| 候选 | 单独讨论的行为 | 进入 PR 前需要的证据 |
| --- | --- | --- |
| Transformers：生成约束 | 在选择 token 前约束 UTF-8 续字节、合法码点、EOS 与剩余长度。先试可选的 Cohere 解码约束 | 用可控分数复现非法候选，覆盖截断、批内独立状态和合法多字节序列。比较正常输入的生成 ID、识别质量与开销，检查循环是否转为合法字符重复 |
| Tokenizers：解码容错 | 保留坏字节两侧合法字符。先讨论默认行为、可选模式与流式解码兼容性 | 复现一加前后缀、连续坏字节、流式与整串对照。验证合法输入和既有默认输出兼容性 |
| Transformers：对齐诊断 | 确认 U+FFFD 被忽略是否符合接口约定，再决定诊断或文档变更 | 复现二加正常标点、空白和合法 byte fallback 对照。不能把无标签标点一概视作失败 |
| Transformers：带时间戳的 beam search | 固定版本限制单束生成。只有对照证明多束有效，才研究解除限制 | 验证每段音频与候选序列、对齐头输出的对应关系，覆盖单束回归、显存和速度。独立于 UTF-8 约束 |

重复循环先作为模型行为向 Cohere 调查。固定同一音频、切点、精度和种子，先比较原批次与单片，再分别改变解码策略和切点。记录 EOS、非法字节、重复长度、标签容量和耗时，人工核听真实重复、语气词和切点附近内容。抽查原成功样本，避免只在失败集上调参。

本仓库后续可独立评估逐片诊断和有限重试。保留正常片及真实采样偏移，重试耗尽仍失败时停止发布。若修改输出行为，按[身份与缓存](../../references/ARCHITECTURE.md#身份与缓存)同步生产和 benchmark 配置。
