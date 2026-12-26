---
name: subscription-orchestrator
description: 盘点并统筹 ChatGPT Plus 与 Google AI Pro 两套订阅资源，覆盖 Codex CLI（gpt-6.3-astra）、Antigravity CLI（Gemini 4 Neon / Claude Opus 5.5）及各项订阅 Web 服务。适用于需要了解可用订阅能力、在当前 Harness 中便捷调用另一侧额度、执行跨模型交叉审查、通过浏览器/桌面操控使用订阅内视频/音乐/Notebook/Deep Research/Colab 服务，以及在遇到限额时安全切换降级的场景。
license: Apache-2.0
metadata:
  Github: https://github.com/Apprentice-Geo/skills/tree/main/subscription-orchestrator
---

# 订阅资源与跨 Harness 协作

**禁止递归委派。** 若环境中有 `ORCHESTRATOR_CHILD_HARNESS=1` 或提示词包含 `[Orchestrator Guard]`，直接在当前权限内完成任务，不再调用 `codex`、`agy` 或本 Skill 的委派命令。

## 选择执行方

常规开发、调试、测试、生图和 Web 服务操作直接在当前 Harness 完成。三个模型都能承担全栈任务，不按工种分配。以下情况才跨 Harness 调用。

- 当前额度紧张、已达限额或用户要求分流。
- 需要独立复核代码、方案或排错结论。主任务完成后，交给另一侧只读审查。
- 用户指定另一侧的模型或能力，如 `$imagegen`、Nano Banana 或 `codex exec review`。

| 订阅与入口 | 模型 | 特色能力与额度 |
| --- | --- | --- |
| ChatGPT Plus · Codex CLI（`codex`） | `gpt-6.3-astra`（`astra`） | 原生代码审查、`$imagegen` 本地生图、浏览器与桌面操控。与 ChatGPT Work 共享额度 |
| Google AI Pro · Antigravity CLI（`agy`） | `Gemini 4 Neon`（`neon`） | Nano Banana 本地生图、浏览器操控。使用 Gemini 额度池 |
| Google AI Pro · Antigravity CLI（`agy`） | `Claude Opus 5.5`（`opus`） | 规划与评审。使用独立的 Claude 额度池，额度相对较少 |

按任务复杂度调整 `--effort`。两个 CLI 均支持 `low`、`medium` 和 `high`，只有 `astra` 和 `neon` 支持 `xhigh`。

- `astra` 默认用 `low`。复杂逻辑、大规模重构或关键审查可提高强度。
- `neon` 和 `opus` 默认用 `high`，适合多文件实现与审查。小改可用 `low` 或 `medium`，复杂架构或疑难排错可将 `neon` 调至 `xhigh`。

## 跨 Harness 调用

### 探测目标环境

Windows 首次使用需安装 `uv`，在本 Skill 目录运行 `scripts\setup\setup_windows.bat` 配置 Python 3.12。以下命令均在本 Skill 目录执行。

跨端调用前先探测，检查目标 CLI 是否已安装、已登录，目标模型是否可用。Antigravity 的两个额度池可通过 `agy usage` 查询，默认探测已包含这项查询。

```powershell
uv run --no-sync python -m scripts.orchestrator probe
```

- **检查目标侧的 `ready` 状态。** `probe` 返回 `0` 只表示至少一侧就绪。
- `--format json` 输出结构化结果。`--fast` 跳过 `agy models` 和 `agy usage` 联网查询，不能据此确认实时额度。
- 脚本查找 `PATH` 后还会检查 `%LOCALAPPDATA%\agy\bin\agy.exe` 与 Codex 默认安装路径。

### 交接任务与权限

子 Harness 看不到父会话历史。提示词须写清目标、文件路径、项目约束和验收标准。允许写入时明确修改范围，两个 Harness 不得并发修改同一批文件。

**调研、规划和审查保持只读。** Codex 默认 `read-only`，写入时显式指定 `--sandbox workspace-write`。Antigravity 默认 `accept-edits`，只读时必须指定 `--mode plan`。

```powershell
# Codex 只读分析
uv run --no-sync python -m scripts.orchestrator run-codex --cwd "<repo-dir>" --prompt "<任务说明>"

# Codex 原生只读审查未提交变更
uv run --no-sync python -m scripts.orchestrator run-codex --review --uncommitted --cwd "<repo-dir>"

# Antigravity 只读审查或规划
uv run --no-sync python -m scripts.orchestrator run-agy --mode plan --cwd "<repo-dir>" --prompt "<任务说明>"

# Antigravity 写入工作区，默认 neon，改用 Claude 时加 --profile opus
uv run --no-sync python -m scripts.orchestrator run-agy --mode accept-edits --cwd "<repo-dir>" --prompt "<任务说明>"
```

- 长提示词或多行代码用 `--prompt-file <path>` 或 `--prompt -`（stdin）传入。上游 CLI 参数放在 `--` 之后透传，如 `run-codex ... -- --skip-git-repo-check`。
- `run-codex --review` 不接受 `--sandbox`、`--image` 或 `-- --output-schema`，传入会返回 `2`。
- 生成或编辑图片时，`codex-imagegen` 自动启用 `workspace-write` 并调用 `$imagegen`。生图、会话续接和进阶参数见 [Codex CLI 参考](references/codex-cli.md)或 [Antigravity CLI 参考](references/antigravity-cli.md)。

### 核对结果

| 退出码 | 含义 |
| --- | --- |
| `0` | 执行成功，探测时仍需检查目标侧状态 |
| `1` | 执行失败、超时或探测时两侧均未就绪 |
| `2` | 参数错误、CLI 未找到、启动失败或递归调用被拦截 |
| `3` | 额度不足或触发速率限制（`QUOTA_EXHAUSTED`） |

子 Harness 返回后，由父 Agent 核对变更、测试结果或审查结论，再统一向用户汇报。

## 限额与切换

遇到退出码 `3`、限额报错或探测状态非 `ready` 时，本轮任务不再调用已限额的模型或不可用的 Harness。按以下顺序切换，并向用户说明原因和新的执行方。

- Antigravity 单个额度池耗尽时，先在 `opus` 与 `neon` 之间切换。两者均不可用时，改用 Codex 的 `astra`。
- Codex 不可用或额度不足时，优先切换至 `neon`，必要时使用 `opus`。

订阅额度不足时，严禁改用 `OPENAI_API_KEY`、`GEMINI_API_KEY` 或 `GOOGLE_API_KEY` 调用独立计费接口。脚本默认从子进程环境中移除这三个变量。未经用户确认，不得启用额外付费 Credits。

## Web 专项服务

使用 Google Flow、Flow Music、NotebookLM、Deep Research、Colab 或 AI Studio 等服务前，先查阅[订阅资源速查](references/subscription-catalog.md)选择入口。当前 Harness 能操控浏览器或桌面且用户未要求手动操作时，直接完成任务并取回产物。

- Google Flow 等服务消耗独立月度 Credits。发起生成前核对页面显示的剩余额度。订阅额度不足或将自动消耗额外付费 Google AI Credits 时，停止并报告。
- 遇到未登录、地区限制、人机验证或付费确认页面，立即停止并请用户接管，不得绕过。
