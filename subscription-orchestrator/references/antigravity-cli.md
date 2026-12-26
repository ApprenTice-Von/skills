# Antigravity CLI (`agy`) 参考

本文档记录在本地验证过的 Antigravity CLI（`agy.exe 1.5.22`）调用约定、精确模型 ID 与额度查询方式，供跨 Harness 调用 Antigravity 时按需查阅。

## 本地验证基线

- Windows 默认安装位置：`%LOCALAPPDATA%\agy\bin\agy.exe`（若父桌面应用在安装 `agy` 前启动，当前进程 `PATH` 可能尚未包含该目录，封装脚本会自动回退查找）。
- 可用性及登录态检查：`agy models` 能正常返回模型列表即表明已登录并可访问服务。
- 实时额度检查：`agy usage` 可直接输出 **Gemini Models** 与 **Claude and GPT models** 两套独立额度池的 5 小时及周剩余比例（`orchestrator probe` 默认自动包含该信息，加 `--fast` 时跳过）。
- 重点日常模型（实测 `agy models` 输出的精确 slug）：

| 模型家族 | 实测可用 slug | 说明 |
| --- | --- | --- |
| Gemini 4 Neon | `gemini-4-neon-low`、`gemini-4-neon-medium`、`gemini-4-neon-high`、`gemini-4-neon-xhigh` | 全栈主力模型，归属 Gemini 额度池 |
| Claude Opus 5.5 | `claude-opus-5-5-low`、`claude-opus-5-5-medium`、`claude-opus-5-5-high` | 全栈主力模型，归属 Claude 独立额度池（额度相对较少） |

> 注意：这两组模型的推理强度已直接编码在模型 slug 后缀中（如 `-high`、`-xhigh`）。使用带后缀的精确 slug 时，无需再叠加可能冲突的 `--effort` 参数；封装脚本会自动处理这一映射。

## 推荐调用方式（通过封装脚本）

优先通过本 Skill 的 `run-agy` 调用，自动解析 `agy.exe` 路径、映射精确模型 slug、注入防递归护栏、统一屏蔽全部计费 API Key（`OPENAI_API_KEY` / `GEMINI_API_KEY` / `GOOGLE_API_KEY`）并检测限额退出码；冷门上游参数通过 `-- <extra_args>` 原样透传：

```powershell
# 代码实现或修改（默认 neon、high、accept-edits）
uv run --no-sync python -m scripts.orchestrator run-agy --profile neon --effort high --mode accept-edits --cwd "<repo-dir>" --prompt-file "<spec.md>"

# 只读调研、规划或独立代码审查（务必显式传 --mode plan）
uv run --no-sync python -m scripts.orchestrator run-agy --profile neon --effort high --mode plan --cwd "<repo-dir>" --prompt "<审查或规划要求>"

# 调用 Claude Opus 5.5（支持 low / medium / high，默认 accept-edits，只读传 --mode plan）
uv run --no-sync python -m scripts.orchestrator run-agy --profile opus --effort high --mode accept-edits --cwd "<repo-dir>" --prompt "<任务要求>"

# 预览将执行的精确命令（不实际调用，支持通过 `--` 透传上游参数）
uv run --no-sync python -m scripts.orchestrator run-agy --dry-run --profile opus --effort high --prompt "review module" -- --sandbox --output-format json
```

- `--mode` 对所有 profile 统一默认为 `accept-edits`（可写模式）；执行只读调研、规划或独立代码审查时，务必显式传入 `--mode plan`。
- 若传入自定义模型 slug（不带 effort 后缀），支持通过 `--effort` 透传（含 `max`）。
- 当提示词长度超过 8000 字符时，`run-agy` 自动通过 stdin 传入完整内容，避免触发 Windows 命令行长度限制。

## 原始 CLI 命令速查

| 场景 | 命令模板 |
| --- | --- |
| 查看全部可用模型 | `agy models` |
| 查看两套额度池实时剩余比例 | `agy usage` |
| 非交互只读规划或审查 | `agy -p "<prompt>" --model gemini-4-neon-high --mode plan --output-format text` |
| 非交互代码实现 | `agy -p "<prompt>" --model claude-opus-5-5-high --mode accept-edits --output-format text` |
| 结构化 JSON 输出 | 增加 `--output-format json`（或 `stream-json`）及 `--json-schema "<schema.json>"` |
| 续接最近或指定会话 | 增加 `--continue` 或 `--conversation "<SESSION_ID>"` |
| 扩展工作区目录 | 增加 `--add-dir "<extra-dir>"`（可重复） |
| 限制单轮超时 | 增加 `--print-timeout 5m` |
| 开启终端沙盒 | 增加 `--sandbox` |

## 实操注意事项

- **内置生图与浏览器**：Antigravity 内置基于 Nano Banana 的图像生成与浏览器子 Agent，可在会话中直接生图或操作 Web 服务；若在无头 CLI 中生图受限，可回退到 Codex `$imagegen` 或网页端 Gemini / AI Studio。
- **配置与权限**：CLI 配置文件位于 `~/.gemini/antigravity-cli/settings.json`。避免在无隔离环境中随意使用 `--dangerously-skip-permissions`。
- **额度与计费**：Antigravity 的 Gemini 与 Claude 额度池独立计算；订阅基础额度耗尽后可能触发额外购买的 Google AI Credits（见 `https://one.google.com/ai/credits`）。Gemini API 独立计费，不属于 Google AI Pro 订阅额度。
