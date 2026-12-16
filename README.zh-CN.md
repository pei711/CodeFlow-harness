<div align="center">

# CodeFlow-harness

### 面向多任务并发与多轮对话的 Agent Harness。

支持并发任务调度和多轮会话执行，并提供上下文治理、Checkpoint / Resume、SRT 工具沙箱与回归评测。
CLI、原生 TUI、Gateway、定时任务和消息渠道共用同一套 Runtime、会话与执行边界。

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-Apache--2.0-0B7285)
![Status](https://img.shields.io/badge/Status-Alpha-F59E0B)

[快速开始](#从安装到第一条真实回复) ·
[首次使用指南](docs/onboarding/README.zh-CN.md) ·
[SRT Shell 沙箱](docs/onboarding/srt-sandbox.zh-CN.md) ·
[飞书接入](docs/onboarding/feishu.zh-CN.md) ·
[Agent 安装契约](docs/onboarding/agent-install.md) ·
[English](README.md)

</div>

---

## 项目介绍

CodeFlow-harness 是面向多任务并发与长会话场景的开源 Agent Harness，核心目标是在大模型自身存在随机性的前提下，用确定性的外部 Runtime 工程让任务执行**可回滚、可隔离、可续跑、可回放、可评测**。全仓库共 **1,125 个 Git 追踪代码文件、266,230 行代码**，CLI、原生 TUI、后台 Gateway、定时任务和飞书通道共用同一套 Runtime 与执行边界：

- **改错回滚与失败记忆**：改写文件前自动创建 Edit Savepoint 并记录测试基线，仅回滚引入新增回归的补丁；结合前后文件哈希防外部误覆盖，并以“任务目标 + Patch Diff + 降噪报错”合成错误指纹打破重复试错（`100` 组确定性测试均准确触发回滚与重规划）。
- **多任务并发调度与安全隔离**：基于 Python `asyncio` 实现“会话内串行、跨会话并行、全局限流”，消除跨会话队头阻塞（`4,160` 次对照端到端 P95 从 `13.57s` 降至 `11.66s`）；配合 `Git Worktree` 物理隔离修改与 Anthropic `SRT` 操作系统级沙箱/BoxLite MicroVM 控权（初始化不可用时 fail-closed 拒绝执行，不会静默退回宿主机 Shell；`90` 次安全回放 `0` 越权）。
- **幂等 Checkpoint 与工作区防漂移**：除每 Turn out-of-band shadow-git 快照外，提供步骤级幂等 `IdempotentCheckpointStore` 缓存已完成工具结果，并在恢复执行前对已跟踪文件重算 SHA-256 哈希，检测到外部修改即暂停续跑并告警（`codeflow/agent/loop/checkpoint.py`）。
- **Context Engine 分层压缩与精准召回**：每次模型调用前按前缀、Memory、Skills、相关记忆和历史动态分配 Token 预算；高压时分层压缩旧工具输出、裁剪旧轮次并记录摘要边界；已实现 AST 依赖图与函数级符号指纹失效校验，结合语义向量与 BM25（RRF）召回历史摘要（未安装 `semantic-memory` 时降级为 TF-IDF + BM25）。
- **轨迹录制、离线分支回放与评测闭环**：内置 `TrajectoryRecorder`（JSONL）与 `OfflineBranchReplayer`（`codeflow/tracing/replay.py`），支持锁死前缀观察并从任意中间步切出分支定位退化；基于 SWE-bench Verified 50 题、CodeFlowBench 与 LLM Judge 迭代上下文分层压缩，任务解决率由 **32% 提至 46%（23/50）**，轨迹分提升 **0.8/5**，输入 Token 降低 **13.44%**。

![CodeFlow-harness 系统架构](docs/assets/codeflow-architecture.png)

<details>
<summary>模块数据流简图（Mermaid）</summary>

```mermaid
flowchart LR
    U["你"] --> H["CLI · TUI · Gateway · Cron · 飞书"]
    H --> S["Spine (asyncio 会话队列)"]
    S --> T["Turn Runner"]
    T --> A["Agent Loop"]
    A <--> C["Context Engine (分层压缩 · AST)"]
    A <--> M["Checkpoint & Savepoint"]
    A <--> X["Worktree · MCP · SRT Sandbox"]
    A <--> P["Providers"]
    T --> E["Session · Tracing & Branch Replay"]
```

</details>

## 代码规模概览

> 统计口径：`git ls-files` 已追踪源码与脚本（已排除 `uv.lock`、`package-lock.json` 等锁文件及构建输出目录），截至 2026-12-16。

| 维度 | 文件数 | 总行数 | 非空行数 | 说明 |
| --- | ---: | ---: | ---: | --- |
| **仓库代码总计** | **1,125** | **266,230** | **223,645** | 核心实现 `135,689` 行 · 测试 `90,229` 行 · 评测基准 `40,312` 行 |
| Python | 775 | 194,593 | 162,893 | Agent Runtime、Spine 调度、Context Engine、Checkpoint/Savepoint、Tracing & Replay、评测套件 |
| TypeScript | 321 | 62,620 | 52,551 | 原生 TUI (`ui-tui`) 与 TS 交互组件 |
| JavaScript | 16 | 5,368 | 4,976 | 扩展工具与前端桥接脚本 |
| CSS / YAML / Shell | 13 | 3,649 | 3,225 | 样式、CI/配置模板与安装脚本 |

## 测评结果概览

> 摘录项目评测结果。数据来自不同负载与基线，各项只在各自测试范围内比较，不跨项对比。

![CodeFlow 项目测评图：任务调度、调用成本、记忆与上下文、工具调用和链路追踪](docs/assets/codeflow-benchmark-results-zh.png)

## 从安装到第一条真实回复

CodeFlow 需要 Python 3.12。原生 TUI 使用 Node.js 22；系统缺少合适版本时，安装器
可以配置私有 Node Runtime。

克隆公开仓库后，在项目根目录运行安装器：

```bash
git clone https://github.com/pei711/CodeFlow-harness.git
cd CodeFlow-harness
./install.sh
```

Windows PowerShell：

```powershell
git clone https://github.com/pei711/CodeFlow-harness.git
Set-Location CodeFlow-harness
.\install.ps1
```

安装器可以从 GitHub Release 解析 CodeFlow wheel，并默认使用国内 Python 与 Node.js 镜像。
访问私有仓库或受限 Release 时设置 `CODEFLOW_GITHUB_TOKEN`；需要固定制品时，可以设置
`CODEFLOW_WHEEL_URL` 指向经过信任的 wheel。

| 安装控制项 | 用途 |
| --- | --- |
| `CODEFLOW_GITHUB_TOKEN` | 读取私有仓库或受限 Release |
| `CODEFLOW_WHEEL_URL` | 直接安装经过信任的 CodeFlow wheel |
| `CODEFLOW_PYPI_INDEX` | 覆盖 Python 包索引 |
| `CODEFLOW_NODE_MIRROR` | 覆盖 Node.js 下载镜像 |
| `CODEFLOW_NODE_CHECKSUM_BASE` | 覆盖 Node.js 校验清单来源 |
| `CODEFLOW_NPM_REGISTRY` | 覆盖 npm registry |
| `CODEFLOW_UV_INSTALL_URL` | 覆盖 uv 安装脚本地址 |

进入希望 CodeFlow 工作的仓库，再完成首次配置：

```bash
cd /path/to/your-project
codeflow onboard --skip-memory
```

向导按照第一个可验证结果组织为四步：

```text
LLM 凭证 -> 明确关闭 Memory -> 第一条真实 Turn
         -> 运行位置 -> 可选消息渠道
```

当前版本不包含外部 Memory 实现，因此 `--skip-memory` 是受支持的路径。
CodeFlow 会写入 `memory.backend = null`，不会把缺失的 Backend 伪装成健康状态。

向导完成后：

```bash
codeflow
codeflow run -m "说明这个仓库的主请求路径"
codeflow doctor --probe
```

`codeflow doctor --probe` 会发送一次真实模型请求。静态配置检查通过，或者跳过 probe，
都不能证明 Provider 已经返回回复。

Shell 命令可选用 BoxLite MicroVM 或 Anthropic SRT 操作系统沙箱；首次启用、策略范围和运行限制见
[SRT Shell 沙箱指南](docs/onboarding/srt-sandbox.zh-CN.md)。

[首次使用指南](docs/onboarding/README.zh-CN.md)包含 Private Release 鉴权、
非交互配置、精确验收命令和常见恢复路径。

## CodeFlow 负责什么

| 你需要什么 | CodeFlow 负责什么 |
| --- | --- |
| 一个 Agent 跨多个入口 | CLI、TUI、Gateway、Cron 和 Channels 提交同一个 Turn 契约 |
| Context 不变成 Prompt 堆积 | 每次模型调用前检索、预算并组装 Context |
| 有明确边界的工具 | Filesystem、Shell、Web、MCP、消息和 Subagent 共用确认与 Sandbox 控制 |
| 可以恢复的对话 | Session 独立于当前终端进程持久化 |
| 可以定位的结果 | Tracing、Provider 用量、投递状态和评测证据分别记录 |
| 人工控制的改进 | Evolver 生成候选和证据，激活与回滚由操作人员明确执行 |

## 接入飞书

CodeFlow 使用飞书 WebSocket 长连接，不需要公网 IP 或 Webhook 域名。

```bash
codeflow channels enable feishu \
  --app-id "cli_xxxxxxxxxxxxxxxx" \
  --app-secret "$FEISHU_APP_SECRET"

cd /path/to/your-project
codeflow gateway --workspace "$PWD" --verbose
```

飞书应用仍然需要机器人能力、消息权限、`im.message.receive_v1` 和已发布的应用版本。
发送入站消息前，请先完成[飞书接入指南](docs/onboarding/feishu.zh-CN.md)。配置写入
成功不能证明真实收发链路已经工作。

## 值得记住的命令

| 目标 | 命令 |
| --- | --- |
| 配置 CodeFlow 并执行第一条 Turn | `codeflow onboard --skip-memory` |
| 打开原生 TUI | `codeflow` |
| 执行一次 Turn | `codeflow run -m "..."` |
| 检查 Runtime 与 Provider | `codeflow doctor --probe` |
| 查看已安装 Plugin | `codeflow plugins` |
| 管理消息渠道 | `codeflow channels ...` |
| 服务已启用的渠道 | `codeflow gateway --workspace /path/to/project` |
| 管理定时任务 | `codeflow cron ...` |
| 查看 Session 与 Tracing | `codeflow sessions ...` / `codeflow tracing` |
| 执行人工受控的演进 | `codeflow evolve check\|run\|status\|finalize` |

## 状态与安全

| 范围 | 默认位置 |
| --- | --- |
| 全局配置与 Runtime 数据 | `~/.codeflow` |
| 前台项目 | 当前目录 |
| 前台项目状态 | `~/.codeflow/projects/<project-id>` |
| Gateway Workspace | 显式传入 `--workspace`，否则使用 `~/.codeflow/workspace` |

正常启动会把 CodeFlow 状态放在仓库之外。可执行 Plugin 只从 CodeFlow 内置目录、操作人员
管理的 `~/.codeflow/plugins/` 和已安装的 `codeflow.plugins` entry point 中发现。
仓库里的 `.codeflow/plugins/` 不会成为自动启动来源。

修改 Backend 或把安装交给其他操作人员前，请先阅读
[Memory 边界](docs/onboarding/memory.zh-CN.md)和
[故障排查](docs/onboarding/troubleshooting.md)。

## 发布仓库边界

这个仓库保留可发布源码、确定性测试、经过审核的 Benchmark 代码与 Fixture、
安装器、Onboarding 文档和法律文件。开发计划、原始运行数据、真实凭证、私有环境说明
和未发布的外部 Memory 制品不会进入发布仓库。

公开 Benchmark 结果只适用于文档中写明的冻结 Workload 与 Verifier，不能外推为
生产 SLA。评测入口见[评测索引](docs/evaluation/README.md)和
[`benchmarks/`](benchmarks/)。

## 参与贡献

第一次参与 CodeFlow，可以从带有 `good-first-issue` 标签的任务开始。每个可认领任务都会
写明目标分支、相关文件、范围和验收命令；请先在 Issue 下留言认领，再提交一个只处理
该问题的 Pull Request。

完整流程、分支说明和本地验证命令见[贡献指南](CONTRIBUTING.md)。Bug 报告请使用
GitHub Issue 模板，并在公开内容中移除 Token、私钥、内部地址和个人数据。

## 开发与验证

```bash
uv sync --frozen --extra dev --dev
npm ci
npm ci --prefix ui-tui
make check
make codeflowbench-smoke
CODEFLOW_RELEASE_OUTPUT=/absolute/empty/output make release-dist
```

CodeFlow 仍处于 pre-1.0，接口可能变化。`make check` 验证保留的发布树，不能替代真实
Provider 或消息渠道的 Smoke Test。

## 许可证

CodeFlow 使用 Apache License 2.0。第三方归属与许可证见 [LICENSE](LICENSE)、
[NOTICES.md](NOTICES.md) 和 [LICENSES/](LICENSES/)。
