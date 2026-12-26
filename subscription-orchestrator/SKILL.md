---
name: subscription-orchestrator
description: 盘点并统筹 ChatGPT Plus 与 Google AI Pro 两套订阅资源，覆盖 Codex CLI（gpt-6.3-astra）、Antigravity CLI（Gemini 4 Neon / Claude Opus 5.5）及各项订阅 Web 服务。适用于需要了解可用订阅能力、在当前 Harness 中便捷调用另一侧额度、执行跨模型交叉审查、通过浏览器/桌面操控使用订阅内视频/音乐/Notebook/Deep Research/Colab 服务，以及在遇到限额时安全切换降级的场景。
license: Apache-2.0
metadata:
  Github: https://github.com/Apprentice-Geo/skills/tree/main/subscription-orchestrator
---

# subscription-orchestrator

本 Skill 用于让 Agent 清晰掌握当前可用的 ChatGPT Plus 与 Google AI Pro 订阅资源，并在使用任一 Harness 时，能够安全、便捷地借用另一侧的订阅额度或模型能力。

## 可用订阅资源总览

日常主力为三个平级全栈模型（`astra`、`neon`、`opus`），按需选择思考强度即可，不按前后端或工种固定分工：

| 订阅与入口 | 日常主力模型与思考强度 | 内置常用能力 | 额度说明 |
| --- | --- | --- | --- |
| ChatGPT Plus — Codex CLI (`codex`) | `gpt-6.3-astra`（简称 `astra`，默认 `low`，支持 `low` / `medium` / `high` / `xhigh`） | 代码开发、`codex exec review`、`$imagegen` 本地生图、浏览器与桌面操控 | 与 ChatGPT Work 共享额度 |
| Google AI Pro — Antigravity CLI (`agy`) | `Gemini 4 Neon`（简称 `neon`，默认 `high`，支持 `low` / `medium` / `high` / `xhigh`） | 代码开发、Nano Banana 本地生图、浏览器操控 | Gemini 独立额度池，可用 `agy usage` 查看实时剩余比例 |
| Google AI Pro — Antigravity CLI (`agy`) | `Claude Opus 5.5`（简称 `opus`，默认 `high`，支持 `low` / `medium` / `high`） | 代码开发、规划与评审 | Claude 独立额度池（额度相对较少），可用 `agy usage` 查看实时剩余比例 |
| 订阅 Web 专项服务 | 视频（Google Flow）、音乐（Flow Music）、NotebookLM、Deep Research、Colab、AI Studio 等 | 见[订阅资源速查](references/subscription-catalog.md) | 两个 Harness 均可通过浏览器或电脑操控直接使用，无单侧专属集成 |

## 协作原则与思考强度

- **本地优先，双端对等**：常规全栈开发、UI/前端、重构、调试、单测、生图与 Web 服务操作一律直接在当前所处 Harness 完成，不为“偏好分工”做无谓跨端调度。
- **跨 Harness 调用场景**：
  1. **借用另一侧额度或限额切换**：当前 Harness 遇到限额（退出码 `3`）、剩余额度紧张，或用户主动要求把任务分流到另一侧；
  2. **跨模型交叉审查 / 第二视角**：主写完成后，由另一侧 Harness 以只读模式做代码审查、方案复核或疑难排错交叉验证；
  3. **显式指定模型或能力**：用户指定调用 `astra` / `neon` / `opus`，或希望借用对侧的 `$imagegen`、Nano Banana、`codex exec review` 等能力。
- **严禁递归套娃**：若环境存在 `ORCHESTRATOR_CHILD_HARNESS=1` 或提示词包含 `[Orchestrator Guard]`，不得再调用 `codex`、`agy` 或本 Skill 的 `run-*` 子命令。
- **思考强度按复杂度调整**：
  - `gpt-6.3-astra`：一般任务用 `low` 即可，复杂逻辑、深水区重构或关键审查按需上调至 `medium` / `high` / `xhigh`。
  - `Gemini 4 Neon` / `Claude Opus 5.5`：明确小改或轻量任务用 `low` / `medium`，常规多文件实现与审查默认 `high`，复杂架构或排错对 `Neon` 可上调至 `xhigh`（`Opus 5.5` 最高支持 `high`）。

## 探测与跨 Harness 调用脚本

本 Skill 提供仅依赖 Python 标准库的轻量脚本，用于探测双端 CLI 状态与 `agy` 实时额度、统一参数约定、注入防递归护栏、屏蔽易触发按量计费的 API Key 环境变量，并统一识别限额退出码。

首次使用前，在 Windows 下从本 Skill 目录运行 `scripts\setup\setup_windows.bat` 配置 Python 3.12 环境（需要 `uv`）。

### 1. 环境与额度探测

跨 Harness 调用前先运行探测，确认另一侧 CLI 已安装、已认证、目标模型可用，并查看 Antigravity 实时剩余额度：

```powershell
uv run --no-sync python -m scripts.orchestrator probe
```

- 加 `--format json` 输出结构化 JSON；加 `--fast` 跳过 `agy models` 与 `agy usage` 联网查询。
- 脚本除检索 `PATH` 外，还会自动回退查找 `%LOCALAPPDATA%\agy\bin\agy.exe` 与 Codex 默认安装路径，避免桌面端长生命周期进程 `PATH` 未刷新导致误报未安装。

### 2. 调用另一侧 Harness

调用 Codex CLI（默认 `gpt-6.3-astra`、`low`、`read-only`，按需调整 `--effort` 与 `--sandbox`）：

```powershell
# 只读分析或诊断
uv run --no-sync python -m scripts.orchestrator run-codex --cwd "<repo-dir>" --prompt "<自包含任务说明>"

# 编写或修改代码（显式开启 workspace-write）
uv run --no-sync python -m scripts.orchestrator run-codex --sandbox workspace-write --cwd "<repo-dir>" --prompt "<自包含任务说明>"

# 独立代码审查（调用原生 `codex exec review`，默认只读审查未提交变更）
uv run --no-sync python -m scripts.orchestrator run-codex --review --uncommitted --cwd "<repo-dir>"

# 命令行图像生成或参考图编辑（自动开启 workspace-write 并注入 $imagegen）
uv run --no-sync python -m scripts.orchestrator codex-imagegen --output "<out.png>" --ref-image "<ref.png>" --size "512x512" --cwd "<dir>" --prompt "<画面描述>"
```

调用 Antigravity CLI（`agy`，默认 `neon`、`high`、`accept-edits`，支持 `--profile opus`）：

```powershell
# 编写或修改代码（Gemini 4 Neon，按需改为 --profile opus）
uv run --no-sync python -m scripts.orchestrator run-agy --profile neon --effort high --mode accept-edits --cwd "<repo-dir>" --prompt "<自包含任务说明>"

# 只读规划、调研或独立代码审查（显式传 --mode plan，避免默认的 accept-edits）
uv run --no-sync python -m scripts.orchestrator run-agy --profile neon --effort high --mode plan --cwd "<repo-dir>" --prompt "<审查或规划要求>"

# 使用 Claude Opus 5.5（与 neon 参数一致，最高 effort 为 high）
uv run --no-sync python -m scripts.orchestrator run-agy --profile opus --effort high --mode accept-edits --cwd "<repo-dir>" --prompt "<自包含任务说明>"
```

- 长提示词或含多行代码块时，使用 `--prompt-file <path>` 或 `--prompt -`（stdin）传入，避免 PowerShell 转义问题。
- 冷门或进阶上游 CLI 参数（如 Codex 的 `--ephemeral`、`--skip-git-repo-check`、`--json`、`--output-schema`，或 `agy` 的 `--sandbox`、`--add-dir`、`--output-format`、`--continue` 等）统一放在 `-- ` 之后原样透传，例如 `run-codex ... -- --skip-git-repo-check` 或 `run-agy ... -- --sandbox --output-format json`。
- `run-codex --review` 为原生只读审查模式，显式传入 `--sandbox`、`--image` 或 `-- --output-schema` 会直接以退出码 `2` 拒绝。
- 详细 CLI 参数、原始命令及 `$imagegen`、会话续接等进阶用法，按需查阅：[Codex CLI 参考](references/codex-cli.md)、[Antigravity CLI 参考](references/antigravity-cli.md)。

### 3. 退出码约定

- `0`：执行成功（`probe` 表示至少有一个 Harness 就绪）。
- `1`：子进程执行失败或超时（非限额原因）。
- `2`：参数错误、CLI 未找到或递归调用拦截。
- `3`：检测到额度不足或速率限制（`QUOTA_EXHAUSTED`）。

## 跨 Harness 交接要求

- **自包含交接**：子 Harness 看不到父会话历史。提示词必须写清目标、涉及文件路径、项目约束与验收标准，避免只写“按上面说的改”。
- **权限与并发隔离**：只读调研与审查保持只读模式（Codex 默认 `read-only`，`agy` 显式传 `--mode plan`）；允许写代码时明确修改范围，不要让两个 Harness 并发编辑同一批文件。
- **结果验收**：子 Harness 返回后，由父 Agent 核对变更、测试或审查结论，再统一向用户汇报。

## Web 专项服务与浏览器操控

当任务需要视频生成、配乐、Notebook 多模态产物、Deep Research 或 Colab 等 Web 订阅服务时，先阅读[订阅资源速查](references/subscription-catalog.md)选择入口。

- **就地操作**：当前 Harness 具备浏览器或桌面操控能力（Codex 与 Antigravity 均支持）且用户未要求手动操作时，直接操控对应 Web 服务完成任务并取回产物。
- **Credits 保护**：在 Google Flow 等消耗独立月度 Credits 的页面发起生成前，先核对页面显示的剩余订阅额度；订阅额度不足或会触发额外付费 Google AI Credits 自动消耗时，停止并向用户报告。
- **阻塞即停**：遇到账户未登录、地区受限、人机验证（CAPTCHA）或付费确认页面时立即停止并请用户接管，不得尝试绕过。

## 额度不足与切换规则

- 任一模型或 Harness 返回退出码 `3`、限额报错或探测状态非 `ready` 时，**本轮任务内不再继续调用已限额的模型或不可用 Harness**，不盲目重试。
- 对等切换顺序：
  - Antigravity 内 `Claude Opus 5.5` 或 `Gemini 4 Neon` 单一额度池不足 → 先切换到同侧另一套独立额度池（`opus` ↔ `neon`），若整侧限额则切换至 Codex `gpt-6.3-astra`；
  - Codex 不可用或额度不足 → 切换至 Antigravity（优先 `Gemini 4 Neon`，必要时亦可使用 `Claude Opus 5.5`）。
- **严禁静默切付费 API**：不得在订阅额度不足时使用 `OPENAI_API_KEY`、`GEMINI_API_KEY` 或 `GOOGLE_API_KEY` 走独立计费接口，也不得未经确认启用额外付费 Credits。
- 发生切换时，向用户明确说明原因与替代执行方。
