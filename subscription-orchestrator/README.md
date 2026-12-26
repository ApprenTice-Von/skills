# subscription-orchestrator

`subscription-orchestrator` 用于盘点 ChatGPT Plus 与 Google AI Pro 两套订阅资源，让 Agent 在使用 Codex CLI 或 Antigravity CLI（`agy`）时，可以便捷地查询可用能力与额度、借用另一侧订阅额度执行任务或交叉审查，并在遇限时安全切换。

## 可用资源概览

- **Codex CLI（`gpt-6.3-astra`）**：ChatGPT Plus 订阅入口，日常主力模型之一（默认 `low`，按需调高至 `medium` / `high` / `xhigh`），内置 `codex exec review`、`$imagegen` 与浏览器/桌面操控。
- **Antigravity CLI（`Gemini 4 Neon` / `Claude Opus 5.5`）**：Google AI Pro 订阅入口，拥有 Gemini 与 Claude 两套独立额度池（`Opus 5.5` 额度相对较少，日常与 `Neon`、`Astra` 平级按需选用），内置 Nano Banana 生图与浏览器操控，支持 `agy usage` 实时查额度。
- **Web 专项服务**：Google Flow、Flow Music、Gemini Notebook、Deep Research、Google Colab、AI Studio 等，任一具备浏览器或桌面操控能力的 Harness 均可直接使用。

## 安装与前置条件

- 环境依赖：Windows、Python 3.12、`uv`。
- 订阅 CLI（至少就绪其一，双向借用需两者均已登录）：
  - Codex CLI：已完成 ChatGPT 订阅登录（`codex login status`）。
  - Antigravity CLI（`agy`）：已完成 Google 账号登录（`agy models` 可列出模型）。
- 首次使用前，在本 Skill 目录运行：

```bat
scripts\setup\setup_windows.bat
```

- 探测本机状态与实时额度：

```powershell
uv run --no-sync python -m scripts.orchestrator probe
```

## 安全与计费边界

- 探测（`probe`）与各委派子命令（`run-codex`、`codex-imagegen`、`run-agy`）默认忽略大小写统一剔除子进程中的 `OPENAI_API_KEY`、`GEMINI_API_KEY` 和 `GOOGLE_API_KEY`，避免订阅限额时意外落到按量计费 API。
- 如设置 `ORCHESTRATOR_CODEX_BIN` 或 `ORCHESTRATOR_AGY_BIN` 但目标文件不存在，脚本会直接以退出码 `2` 报错，不静默回退到其他路径。
- 需要传递冷门上游 CLI 参数时，可在子命令末尾通过 `-- <extra_args>` 透传。
- 子进程自动携带 `ORCHESTRATOR_CHILD_HARNESS=1` 与防递归提示词，防止两个 Harness 互相嵌套调用。
- 检测到额度不足时返回退出码 `3`，立即停用已限额线路并切换至其他可用模型或 Harness。

## 进一步阅读

- [SKILL.md](SKILL.md)：订阅资源总览、跨 Harness 协作原则、脚本用法与切换规则。
- [references/codex-cli.md](references/codex-cli.md)：Codex CLI 实测参数、`codex exec review` 与 `$imagegen` 用法。
- [references/antigravity-cli.md](references/antigravity-cli.md)：Antigravity CLI（`agy`）实测模型 ID、`agy usage` 与进阶参数。
- [references/subscription-catalog.md](references/subscription-catalog.md)：ChatGPT Plus 与 Google AI Pro 专项 Web 服务速查及额度管理入口。
