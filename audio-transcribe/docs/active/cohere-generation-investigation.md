# Cohere Transcribe 2 生成异常与时间戳调查

2026-12-21，基于 `a4932f2` 开始调查并向 Cohere 提交[讨论 #25](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/discussions/25)。截至当日，讨论开放，尚无回复。2026-12-22 补充本地重试评估。

## 先看结论

生成阶段已经出现非法 UTF-8 或长串重复。解码时，一个坏字节又可能使同一串内的合法汉字丢失。随后，对齐器可能跳过损坏的字符，也可能因标签太多而无法分配时间。三个环节各有独立的复现和验收条件。

在 130 片对照中，Tokenizers #2627 将替换字符从 2849 个减少到 848 个，仍有 14 片含坏字节。UTF-8 约束消除了全部 49 串非法字节，但会改变后续文字。整文件通过验收的数量从 0/9 增至 5/9，但其中 4 个文件仍有共 5 片命中长重复筛查，最长 125 字。剩下的 1 个文件也未经听校。现阶段不能把通过验收的 5 个文件计为成功恢复。

## 本地重试对照

用生产固定版本复跑 9 个失败文件，130 片的生成 ID、正文和时间戳与之前默认组一致。对 33 个异常片分别做一次单片重跑（A）和低能量二分后合批重跑（B）。保留其他片，按采样偏移重新拼接并执行整文件验收。

| 指标 | A | B |
| --- | ---: | ---: |
| 通过的原始片（非法字节 / CTC 容量不足 / 词边界失败） | 2 / 1 / 0 | 8 / 7 / 2 |
| 通过且未命中扩展重复筛查 | 2/33 | 13/33 |
| 整文件通过 | 1/9 | 5/9 |
| 重试累计耗时 | 405.9 秒 | 260.9 秒 |

扩展筛查分别检查含标点的原文、连续汉字和提取汉字后的文本，标记长度至少 16 字符、单元长 1 至 8 字符且连续重复至少 4 次的片段，仅用于复核。B 组通过的 17 片都有 EOS，失败的 16 片均有子片耗尽生成预算。另有两个原本通过验收的片段连续生成 71 和 86 个逗号，均缺少 EOS。B 组消除了前者的长串逗号，后者变成 133 个逗号并对齐失败。

生产选择[方案 B](../../references/ARCHITECTURE.md#cohere-异常分片重试)。接缝可能改变识别结果，例如 BV1DM411J7SC 第 5 片原文“杀人机器”变成“杀人机”。BV1qM4y1H7dg 仍命中扩展重复筛查。通过验收不能保证文字准确。

### 40 条音频的一次性评估

2026-12-22，在隔离目录用 `--provider cohere` 和默认执行配置运行目录 CLI，耗时 413.1 秒，未命中缓存。32 条发布并通过 `load_result()`，4 条无语音，4 条失败，未处理 0 条，退出码 1。原来的 9 条失败音频共触发 15 次分片重试。生产遇到无法恢复的分片即停止当前文件，因此次数低于对照实验。原 27 条成功和 4 条无语音均保持状态，没有触发重试。26 条可比的旧 Cohere 结果与新结果的语种、时长、分段和时间戳项完全一致。BV13W4y1L7iV 只有旧 Qwen3-ASR 缓存，未作同版比较。

原失败样本中，BV1DM411J7SC、BV1Uj411X7Nq、BV1qM4y1H7dg、BV1TX4y1e72J 和 BV1uM4y1s72J 通过验收。其余 4 条在拆分后仍有替换字符（BV1E8411A7ec、BV1ZX4y167ST）、CTC 帧数不足（BV1BF41127Pb）或词边界无法确定（BV1584y1V7uM）。改进报错说明后回放 9 条模型输出，失败分类与通过文件的逐项文字和时间戳一致。未逐条听校，不统计识别准确率。

原机明细见 `tmp/retry-validation/validation.csv`。40 条音频不纳入回归测试或 benchmark。另用 Huihui 验证最终 CLI，首轮出现 U+FFFD，拆分后第一个子片仍因帧数不足失败，返回 1，未发布 manifest。

### Nano 小样本验证

2026-12-22，使用 Nano（CPU FP32、24 线程、默认批量上限 8）单独输入 Huihui 和 5 个真实音频分片。Huihui 和 BV1DM411J7SC 第 1 片首轮通过。BV1DM411J7SC 第 2 片、BV1E8411A7ec 第 1 片出现 U+FFFD，BV1TX4y1e72J 第 2 片出现 CTC 帧数不足，三片拆分一次后均通过验收。BV1BF41127Pb 第 4 片重试后仍然帧数不足，按预期报错。Nano 与完整版共用同一处理逻辑。该抽查只验证触发和退出行为，不代表整文件恢复率或文字准确率。

## 样本与环境

原批次含 40 条中文 B 站视频音频，27 条成功、4 条无语音、9 条失败。以下初期调查仅重跑失败的 9 条，不能据此估计其余样本的错误率。原命令在首个致命错误处停止，调查时继续统计每个原生分片，未发布结果。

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
- BV1E8411A7ec 第 1 片长度达到 512 token，无 EOS。尾部连续 420 个字节 token 组成的串无法整体通过 UTF-8 校验，正文仅前段有 63 个时间戳项。替换字符数不能当成坏字节数。日志中的“奶”来自后续项，不能用它填补 420 个替换字符。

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

## Transformers 主线复测

2026-12-21，GitHub API 与浅克隆的 `main` 均指向 [a2b1f58c0](https://github.com/huggingface/transformers/commit/a2b1f58c0e9a3d1762799cdb9b7a511976db0309)。仅在验证进程将检出的 `src` 放在导入路径首位，核对已加载的 Transformers 模块路径。沿用上述本地依赖和权重，未替换生产环境。两版均标记为 `5.28.0.dev0`，须按提交区分。

### 同一批生成 ID 与对齐结果

选取短异常和长循环各一个文件，各自全部 8 片和 12 片分别成批。沿用原生切点与每文件种子，直接调用 `apply_transcription_request(language=None)`、`generate(return_alignment_logits=True)`。从返回的原始 ID 逐项取 token，按连续的 `<0xNN>` 分组并严格解码 UTF-8。另用同一次生成的 `sequences` 整句解码，将正文和 CPU 上的对齐分数传入 `align_word_timestamps`。长度计入提示和首个 EOS，排除其后填充。

| 文件与片号 | 长度 | EOS | 严格解码失败的字节串 | 正文 U+FFFD | 时间戳项 |
| --- | ---: | --- | --- | ---: | ---: |
| BV1DM411J7SC 第 2 片 | 350 | 有 | E5 8A E5 BC 83 | 5 | 228 |
| BV1DM411J7SC 第 5 片 | 314 | 有 | E6 83 9C 9C | 4 | 205 |
| BV1DM411J7SC 第 6 片 | 343 | 有 | E8 87 | 2 | 227 |
| BV1E8411A7ec 第 1 片 | 512 | 无 | 420 字节，包含非法续接 | 420 | 63 |

四片的 `row["text"]` 均保留解码正文，时间戳项中的 U+FFFD 均为零，`unaligned_words=[]`、`alignment_error=None`。逐片调用 `source_character_owners` 均失败。前三片已有 EOS，排除仅因长度上限截断而损坏的解释。本次未比较其他模型或数值精度，不能将成因归到某一版 Transformers。

再次运行 BV1E8411A7ec 的完整批次，420 字节串首次解码错误起于偏移 381（从 0 开始），此前 381 字节可严格解出 127 个字符。整串用 Python `errors="replace"` 解出 142 个字符，含 119 个“奶”和 5 个 U+FFFD。可见整串替换掩盖了已经出现的重复循环。Python 按损坏子序列替换，#2627 按坏字节替换，同一片在下文的 PR 回放中有 9 个 U+FFFD。

### 隔离对齐器

主线重跑复现二，并加入尾部和中间位置。单独的 U+FFFD 得到空列表，前缀和后缀各带一个 U+FFFD 的“奶”均只返回一个“奶”。“奶�奶”和“奶， 奶”均返回两个“奶”。合法对照“弃”正常保留。上述情况均无错误，9 个“好”的容量负例仍报错。

[上游接口说明](https://github.com/huggingface/transformers/blob/a2b1f58c0e9a3d1762799cdb9b7a511976db0309/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py#L447-L454)允许省略无 CTC 标签的词。因此可以确认字符覆盖缺口，尚不能认定违反上游契约。优先讨论是否为损坏的输入单独提供诊断，保留正常标点和空白的处理。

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

## Huihui 合成语音复现

实际视频音频的再分发授权未确认，因此使用[合成短句](../../benchmark/fixtures/huihui.wav)公开复现。已核对讨论附件与仓库文件的 SHA-256 一致。合成参数、原文和摘要见[短音频回归样本](../../benchmark/README.md#短音频回归样本)。

### 重复与非法字节的先后顺序

在 [Transformers 8baeebb3](https://github.com/huggingface/transformers/commit/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6) 上使用原权重、CUDA BF16、单条输入、自动语言和默认贪心生成。关闭时间戳后，生成 ID 与此前开启 `return_alignment_logits=True` 时完全一致。指定中文也复现了下述现象。

连续 505 个字节 token 中，前 315 个字节为 105 组 `E5 98 BB`（“嘻”）。从偏移 315 开始出现 `E5 98 E5 98 E5 98 BB`，偏移 317 的 `E5` 不能作为续字节。首次损坏发生在序列第 325 个 token，早于 512 token 上限。重复先于损坏出现，不能据此断定两者有共同根因。

同一权重另用 [fast-gpu-asr 9f7e555](https://github.com/SoundsGoodAI/fast-gpu-asr/tree/9f7e555c0714e3aafadec54b25c2e69d9136e224/src/fast_gpu_asr/export/model/cohere) 的 PyTorch 特征提取、编码器和解码器逐步取最高分，不经过 Transformers。自动语言下两套实现前 371 个 token 一致，第 372 个开始出现差异。指定中文时全部 512 个 token 一致。四组均复现相同的首次损坏且无 EOS。独立解码器在第 325 步将 `E5` 排在合法的 `BB` 前面，自动语言下两者 logits 为 14.875 和 13.875，指定中文时为 14.75 和 13.9375。结果见原机 `tmp/official-compare/hui-*.json`。

### 合成短句的三组对照

重新推理后逐项核对生成 ID。默认组与 [Tokenizers #2627](https://github.com/huggingface/tokenizers/pull/2627) 组共用同一份 ID 和对齐分数。PR [9a73536](https://github.com/huggingface/tokenizers/commit/9a73536364750f1a3edddc3d2247cf48b4d29304) 构建为 1.0.0rc6.dev0，超出本次 Transformers 的依赖范围，故在独立进程用它加载同一份 tokenizer.json 解码，再交回原环境对齐。第三组使用下节的生成约束和原版解码器。

| 样本 | 默认生成 | 仅换 #2627 解码 | UTF-8 约束生成 |
| --- | --- | --- | --- |
| 合成短句 | 505 个 U+FFFD | 107 个“嘻”和 184 个 U+FFFD | 169 字，开头连续 124 个“嘻” |

合成短句三组都在 512 token 处耗尽长度，没有可用时间戳。默认组未报错，#2627 组和约束组分别有 107 和 169 个未对齐项。原机 `tmp/tk2627/transcripts.txt` 和 `aligned.json` 保存正文与对齐结果。

## 九文件生成对照与解码回放

2026-12-21，在较新的 Transformers [8baeebb3](https://github.com/huggingface/transformers/commit/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6) 上对上述 9 个失败文件各跑两次。两组使用相同的完整版权重、音频字节、原生切点、批次、随机种子与默认单束贪心生成。唯一改动是在实验组传入自定义 `LogitsProcessor`，不加重复惩罚，不强制 EOS。按文件摘要和分片采样数配对，直接校验生成 ID 中连续的字节串。原机临时目录 `tmp/utf8-8baeebb3/` 中的 `constraint.py`、`run.py`、`compare.py` 和 `comparison.csv` 未纳入版本控制。

另将默认组 ID 交给 #2627 回放，明细见原机 `tmp/tk2627/replay.csv`。11 片正文发生变化，原先没有非法字节的 116 片均未改变。此轮仅回放解码，没有重跑 PR 组的对齐与整文件验收。

| 指标 | 默认生成 | 仅换 #2627 解码 | UTF-8 约束生成 |
| --- | ---: | ---: | ---: |
| 非法 UTF-8 字节串 | 49 | 49 | 0 |
| 正文含 U+FFFD 的分片 | 14 | 14 | 0 |
| 正文 U+FFFD 数量 | 2849 | 848 | 0 |
| 到达上限且无 EOS 的分片 | 32 | 32 | 32 |

默认生成和约束生成分别有 97 片和 111 片通过对齐与字符覆盖检查，整文件验收从 0/9 变为 5/9。两组都有 16 片 CTC 容量不足、3 片词边界优化失败。

默认生成与约束生成之间，116 片的 token ID、正文与对齐结果完全相同。另 14 片首次分歧处的默认候选均违反字节或剩余长度约束。3 片局部异常仍正常结束，另外 11 片仍耗尽生成长度。整文件验收按生产方式累计采样偏移、拼接正文并调用 `accept_transcription`，未发布 bundle。未对照人工参考稿，不能据此推断识别准确率。

### 区分已有循环和新增循环

筛查连续重复至少 4 次、总长至少 16 个汉字、单元长度 1 至 8 字的精确重复，不跨标点。仅用于诊断，无法覆盖不规则重复或判定真实语音。对上述 14 片，默认正文命中 3 片。对默认 ID 中的连续字节串逐串用 Python 容错解码，保留合法部分后命中 8 片。约束正文命中 9 片。对全部 130 片，三种口径依次命中 23、28、29 片。

下表比较两组首个分歧之前的共同 token 前缀与约束后全文。数字为最长重复片段的汉字数，0 表示未达筛查条件。

| 文件与片号 | 重复单元 | 共同前缀 | 约束后 |
| --- | --- | ---: | ---: |
| BV1E8411A7ec 第 1 片 | 奶 | 107 | 107 |
| BV1Uj411X7Nq 第 3 片 | 软 | 107 | 107 |
| BV1ZX4y167ST 第 8 片 | 哇 | 107 | 124 |
| BV1ZX4y167ST 第 15 片 | 喂 | 113 | 125 |
| BV1584y1V7uM 第 11 片 | 蹬 | 57 | 76 |
| BV1BF41127Pb 第 7 片 | 瘦了 | 142 | 156 |
| BV1BF41127Pb 第 15 片 | 捡我 | 84 | 84 |
| BV1BF41127Pb 第 24 片 | 飞上去 | 36 | 36 |
| BV1qM4y1H7dg 第 2 片 | 坝 | 0 | 28 |

前八片在干预前就已重复，部分循环随后延长。最后一片的默认容错解码也未命中，约束后新增 28 个连续的“坝”。以上九片均通过逐片对齐与覆盖检查。编码有效不能替代生成质量检查。

### 建议的修复边界

仅针对已验证的 Cohere Transcribe 2.0 完整版，先讨论由 Processor 根据实际 tokenizer 构建可选约束，再由调用方显式传入 `generate`。核对解码链包含 `ByteFallback` 和 256 个独立、非特殊的字节 ID。不能仅凭 token 名称推广到其他 tokenizer。Nano 配置相似，尚未做同等推理验证。

每批新建处理器，逐行跟踪字符边界和未完成的 UTF-8 序列。边界处允许普通 token、EOS 与合法起始字节。字符未完成时只允许规定范围内的续字节，防止过长编码、代理码点和超出 U+10FFFF 的值。剩余预算不足时屏蔽无法写完的首字节。8 种状态与 256 个候选字节的 2048 个组合已对照合法 Unicode 前缀核验。合法字节 `EF BF BD` 本身可表示 U+FFFD，不能承诺输出永远不含该字符。

原型只验证了每步追加一个 token 的贪心生成。提交前还需处理外部停止、其他约束屏蔽全部候选和不支持的生成模式，补充默认行为不变的回归验证。多束、通用生成接口改动、重复抑制及解码器容错分别评估。

## 上游查重与验证顺序

以下为调查时的状态，提交前重新核对。

- Tokenizers [#2625](https://github.com/huggingface/tokenizers/issues/2625) 与复现一一致。开放的 [#2627](https://github.com/huggingface/tokenizers/pull/2627) 提议保留合法字符，每个坏字节仍输出一个替换字符，与表中 Python 容错列的替换数量可能不同。[#2697](https://github.com/huggingface/tokenizers/pull/2697) 和 [#2748](https://github.com/huggingface/tokenizers/pull/2748) 已因重复关闭。不另开同类 PR。
- Transformers [#51851](https://github.com/huggingface/transformers/issues/51851) 已由 #51946 修复。另有 [#52195](https://github.com/huggingface/transformers/issues/52195) 报告离线按仓库 ID 加载时误用根分词器。本地按模型目录加载，主词表和对齐词表分别为 16384 和 14716，未复现该误载。[#51929](https://github.com/huggingface/transformers/pull/51929) 关注对齐头的 FP32 初始化，不能据此解释解码前已有的坏字节。
- 重复停止条件已有 [#32902](https://github.com/huggingface/transformers/issues/32902)。相关 [#47271 的维护者回复](https://github.com/huggingface/transformers/pull/47271#issuecomment-6304293575) 建议使用自定义停止条件或 Hub 生成实现。该 PR 已关闭。UTF-8 约束与重复停止是两个独立需求，可先通过自定义接口评估，暂不假定上游会接受内置策略。
- Cohere 讨论 #25 已报告合成短句的重复和非法字节，并询问推荐解码策略。继续单独评估对齐诊断。

现有证据不足以认定 Transformers 实现有误。若模型作者建议支持可选约束，再向 Transformers 提 Feature Request。按[贡献指南](https://github.com/huggingface/transformers/blob/main/CONTRIBUTING.md)，自行提出的 Issue 获得 `triaged` 或 `contributions-welcome` 标签后再提交关联 PR。

| 候选 | 单独讨论的行为 | 进入 PR 前需要的证据 |
| --- | --- | --- |
| Transformers：生成约束 | 仅讨论上述可选方案，默认关闭 | 用可控分数覆盖截断、批内独立状态和合法多字节序列。在独立正常样本上比较生成 ID、识别质量与开销 |
| Tokenizers：跟踪 #2627 | 已验证能保留合法字符，仍会留下替换字符 | 若需反馈，另查流式解码与整串解码的一致性 |
| Transformers：对齐诊断 | 确认 U+FFFD 被忽略是否符合接口约定，再决定诊断或文档变更 | 复现二加正常标点、空白和合法 byte fallback 对照。不能把无标签标点一概视作失败 |
| Transformers：带时间戳的 beam search | 固定版本限制单束生成。只有对照证明多束有效，才研究解除限制 | 验证每段音频与候选序列、对齐头输出的对应关系，覆盖单束回归、显存和速度。独立于 UTF-8 约束 |
