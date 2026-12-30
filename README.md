<!-- mcp-name: io.github.veawho/via54sciforge -->

<!-- via54Lab-brand-header:start -->
<div align="center">
  <img src="./assets/via54-icon-128.png?v=70" alt="via54SciForge" width="64" height="64" />
  <br/>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/via54lab-mark-dark.svg?v=71" />
    <img src="./assets/via54lab-mark.svg?v=71" alt="54" height="36" />
  </picture>
  <p><strong>via54SciForge</strong></p>
</div>
<!-- via54Lab-brand-header:end -->

<!-- via54Lab-growth-cta:start -->
<p align="center">
  <a href="https://via54.net/sciforge/"><strong>🚀 Live Demo 工作台</strong></a> · 
  <a href="https://via54.net/index/blog/sciforge-vs-elicit-consensus-ai-scientist.html"><strong>📖 架构横评</strong></a> · 
  <a href="https://via54.net/mcp"><strong>🔌 MCP Index</strong></a> · 
  <a href="https://via54.net/index/services.html?utm_source=github&utm_medium=readme&utm_campaign=via54SciForge"><strong>🛠️ 私有化部署 / 定制开发评估（30秒测算）</strong></a>
</p>
<p align="center"><sub>Want this running behind your firewall in 2–4 weeks? — <a href="https://via54.net/index/services.html?utm_source=github&utm_medium=readme&utm_campaign=via54SciForge">get a 30s estimate &amp; full source code delivery on via54.net</a>.</sub></p>
<!-- via54Lab-growth-cta:end -->

<!-- via54Lab-tagline:start -->
> **丢给它一个课题，还你论文、实验和演示稿。**
>
> *Hand it a question. Get back the literature, the simulation, and the deck.*
<!-- via54Lab-tagline:end -->

# via54SciForge · 全能自主科研引擎

> **Bilingual Documentation · 中英双语文档**  
> **Unified Autonomous Scientific Research, Sandbox Experiment Simulation, MAP-Elites Algorithm Evolution, Sovereign KB Multi-Hop Linking, Academic Writing & Derivative Report/PPTX Suite.**  
> **集多源文献分析、深度研究合成、AST 沙箱科学实验模拟、多岛 MAP-Elites 算法进化、本地主权知识库多跳链接、学术论文撰写与同行评审、衍生交互报告与 12 页 PPTX 生成于一体的全新科研引擎。**

---

## 📦 安装与 MCP 客户端配置 / Install & MCP Client Setup

### 1. 安装

**首选：PyPI 安装（v1.0.0 已上线）**

```bash
pip install via54sciforge==1.0.1
```

装完即得两个入口：

| 命令 | 用途 |
| --- | --- |
| `via54-sciforge` | CLI（`doctor` / `lit` / `research` / `simulate` / `evolve` / `kb` / `write` / `deliver` / `run` / `serve` / `mcp` 子命令） |
| `via54-sciforge-mcp` | stdio MCP 服务端（13 个工具） |

需要 Python 3.11+（`requires-python = ">=3.11"`）。

**uv 方式（不装进全局环境）**

```bash
uvx --from via54sciforge via54-sciforge          # 直接跑 CLI
uvx --from via54sciforge via54-sciforge-mcp      # 直接跑 MCP 服务
```

> 国内默认 PyPI 镜像可能存在同步延迟，若提示找不到 `1.0.0` 这个版本，可加 `--index-url https://pypi.org/simple/` 改用官方源重试：
> `pip install via54sciforge==1.0.1 --index-url https://pypi.org/simple/`

**备选：源码安装**

```bash
git clone https://github.com/veawho/via54SciForge.git
cd via54SciForge
python -m venv .venv && . .venv/bin/activate    # Windows: .\.venv\Scripts\Activate.ps1
pip install .                                   # 提供 via54-sciforge 与 via54-sciforge-mcp

# 开发态（改源码即生效）
pip install -e .

# 不保留仓库目录
pip install "git+https://github.com/veawho/via54SciForge.git"
```

### 2. Claude Code

```bash
claude mcp add via54sciforge -- via54-sciforge-mcp

# 需要走真实 LLM 通路时再带凭据
claude mcp add via54sciforge -e VIA54_LLM_PROVIDER=deepseek -e VIA54_LLM_API_KEY=<YOUR_KEY> -- via54-sciforge-mcp
```

### 3. Cursor / 通用客户端（`mcpServers`）

```json
{
  "mcpServers": {
    "via54sciforge": {
      "command": "via54-sciforge-mcp",
      "args": [],
      "env": {
        "VIA54_LLM_PROVIDER": "deepseek",
        "VIA54_LLM_API_KEY": "<YOUR_KEY>"
      }
    }
  }
}
```

`env` 可整体省略：13 个工具中的文献检索、实验仿真、KB 查询都不要求 LLM 凭据，只有需要 LLM 改写或摘要时才填。

### 4. VS Code（GitHub Copilot）

写进 `~/.copilot/mcp-config.json` 或工作区根目录的 `.mcp.json`（用 `mcpServers`）：

```json
{
  "mcpServers": {
    "via54sciforge": {
      "command": "via54-sciforge-mcp",
      "args": []
    }
  }
}
```

### 5. 能力与权限

- **网络**：调用 OpenAlex / PubMed / arXiv / Semantic Scholar / EuropePMC 公开 API（`offline=true` 时全部跳过）；可选 LLM 端点（`VIA54_LLM_ENDPOINT`）。
- **文件系统**：读取调用方传入的 PDF / 手稿路径；写入 `runs/<run_id>/`（相对当前工作目录），内含论文 `.md` / `.tex` / `.docx`、图表与 12 页 PPTX。
- **本地知识库**：对 `via54_kb.db` / `gold_vault_node_z.db` 只做只读查询，不写入、不迁移。
- **凭据**：无强制凭据；LLM 能力需 `VIA54_LLM_API_KEY` 或 provider 原生 key（`OPENAI_API_KEY` / `DEEPSEEK_API_KEY` / `ZHIPUAI_API_KEY` 等），未配置时相关工具回落到确定性实现。
- **默认写入位置**：工作目录下的 `runs/`，每次调用生成一个 `run_id` 子目录。

## 1. Architecture Overview · 七柱闭环架构

### Comparison: `via54SciForge` vs Elicit, Consensus & Local Deep Research

| Capability | **via54SciForge** (Open-Source) | Elicit / Consensus | Local Deep Research | AI-Scientist-v2 |
|---|---|---|---|---|
| **Local-First & Sovereign KB** | Yes (SQLite FTS5 + HippoRAG2 PPR, air-gapped ready) | Cloud-only | Partial (Ollama + local files) | Local scripts, no persistent KB |
| **Multi-Source DOI Audit** | 5 sources (OpenAlex, PubMed, arXiv, S2, EuropePMC) + PDF Producer check | Proprietary index | Web/arXiv/PubMed | Limited literature lookup |
| **AST-Sandboxed SciPy Stats & Evolution** | Yes (AST sandbox + 3-island MAP-Elites + BH-FDR) | No | No | ML tree-search only |
| **Deliverables (Paper + 12-Slide PPTX)** | IMRaD `.md`/`.tex`/`.docx` + editable `.pptx` + HTML | Table / summary export | Markdown report | LaTeX paper |
| **MCP Server (13 Tools)** | Built-in CLI + FastAPI + MCP | Cloud web app | Basic MCP | No |

> **Full English Engineering Benchmark**: [via54SciForge vs Elicit, Consensus & AI-Scientist-v2 (EN)](https://via54.net/index/en/blog/sciforge-vs-elicit-consensus-ai-scientist.html) · [English Product Page](https://via54.net/index/en/project-via54sciforge.html)

`via54SciForge` synthesizes the proven engineering strengths of **`via54Medit` (v5.4.52)** with state-of-the-art 2025–2026 open-source scientific agents across GitHub, Reddit, and HuggingFace:

| Pillar / 能力柱 | Open-Source & `via54Medit` Lineage / 技术渊源 | Implemented Engine / 本项目实装引擎 |
|---|---|---|
| **1. Literature Analysis & Audit**<br>多源文献分析与应证核查 | `via54Medit` (`anno2ppt`, Producer Classifier, L0 Crossref, Dual-Source) + `ClinicalTrials` APIv2 | `literature/sources.py`, `pdf_audit.py`, `verifier.py`, `grader.py` — OpenAlex, PubMed, arXiv, S2, EuropePMC concurrent fusion + 32+ keyword PDF Producer audit + 5-step numerical-equivalence bbox verification |
| **2. Deep Research Synthesis**<br>深度文献研究与假设挖掘 | `PaperQA2` (RCS), `ASReview` (Active Learning), `STORM` / `OpenScholar` | `literature/researcher.py` — TF-IDF active screening, RCS quantitative passage extraction, Contradiction Matrix, Research Gaps & falsifiable Hypotheses |
| **3. Scientific Simulation**<br>科学实验模拟与统计检验 | `AI-Scientist-v2` (Experiment Manager tree branches) + SciPy/NumPy/NetworkX | `simulation/sandbox.py`, `stats_engine.py`, `templates.py`, `visualizer.py`, `runner.py` — AST safety sandbox, 4 parameterized simulation templates, Welch t / Mann-Whitney / ANOVA / Log-Rank KM / BH-FDR, 300-DPI PNG+SVG charts |
| **4. Algorithm Evolution**<br>多岛算法进化引擎 | `AlphaEvolve` / `OpenEvolve` (MAP-Elites + islands) + `ShinkaEvolve` (novelty filter + bandit) | `evolution/archive.py`, `mutators.py`, `benchmarks.py`, `engine.py` — SQLite MAP-Elites multi-island grid, UCB1 operator bandit, Jaccard novelty rejection, Pareto front, AST + LLM diff mutators |
| **5. Sovereign KB Linking**<br>本地主权知识库全能力关联 | `LightRAG` (dual-level communities) + `HippoRAG 2` (Personalized PageRank) + `via54_kb.db` | `kb_bridge/local_kb.py`, `graph_engine.py`, `sync.py` — Strictly read-only queries to `via54_kb.db` (`kb_fts`, `concepts`, `triples`, `kb_cross_references`) & `gold_vault_node_z.db`, PPR multi-hop bridges, Mermaid + `[[WikiLinks]]`, dry-run 3-way sync |
| **6. Academic Writing & Review**<br>学术论文撰写与自动审稿 | `AI-Scientist` LaTeX/Review + `via54` Stylometry De-AI | `writing/composer.py`, `stylometry.py`, `reviewer.py` — Bilingual IMRaD/Review/Monograph in `.md` + `.tex` + `.bib` + `.docx`, zero-hallucination citation grounding audit, 6-dimension automated peer review |
| **7. Derivative Reports & PPTX**<br>衍生报告与学术 PPT 引擎 | `Paper2Slides` + `PPTAgent` + `via54Medit` Dual-Source Manifest + Office COM | `deliverables/reports.py`, `pptx_builder.py`, `render_bridge.py` — Interactive HTML dashboard + MD + DOCX reports, 4-theme 12-slide bilingual `.pptx` with speaker notes & `ppt_dual_source_manifest.json`, optional PowerPoint COM visual render |

---

## 2. Quick Start · 快速上手

```powershell
# 1. Activate environment / 激活虚拟环境
cd via54SciForge
.\.venv\Scripts\Activate.ps1

# 2. Honest system diagnostics / 系统能力诚实自检
via54-sciforge doctor

# 3. Inspect live Sovereign Knowledge Base / 检查本地主权知识库
via54-sciforge kb stats

# 4. Run full 7-pillar end-to-end pipeline / 运行全七柱科研流水线
via54-sciforge run "Graph-Augmented Multi-Agent Scientific Discovery" --benchmark symbolic_discovery --generations 8 --islands 3

# 5. Start Web Workbench & FastAPI Swagger (/docs) / 启动 Web 工作台与 REST 服务
via54-sciforge serve --host 127.0.0.1 --port 8540

# 6. Start stdio MCP Server (13 tools) / 启动 MCP 服务端
via54-sciforge-mcp
```

---

## 3. CLI Reference · 命令速查

- `via54-sciforge doctor [--render-canary] [--json]`
- `via54-sciforge lit search "<query>" [--sources openalex,pubmed,arxiv,semanticscholar,europepmc] [--max 12] [--offline] [--json]`
- `via54-sciforge lit audit <pdf_path> [--doi <doi>] [--crossref] [--json]`
- `via54-sciforge lit verify <pdf_path> --claim "<text>" [--highlight out.png] [--json]`
- `via54-sciforge research "<query>" [--offline] [--json]`
- `via54-sciforge simulate --topic "<topic>" [--template auto|clinical_rct_monte_carlo|ode_dynamical_system|ml_ablation_benchmark|network_diffusion_abm] [--seed 42] [--json]`
- `via54-sciforge evolve --benchmark <symbolic_discovery|circle_packing|evidence_scoring> [--generations 10] [--islands 3] [--json]`
- `via54-sciforge kb stats [--json]`
- `via54-sciforge kb search "<query>" [--limit 10] [--json]`
- `via54-sciforge kb link "<query_or_evidence_json>" [--json]`
- `via54-sciforge kb sync <artifact.md> [--apply] [--json]` *(dry-run by default; enforces `Z:\KnowledgeBase_HotCache` <=5MB & no `.pptx`/`.pdf`/video)*
- `via54-sciforge write paper --run-dir <dir> [--style academic|ieee|nature|neurips] [--json]`
- `via54-sciforge write review <manuscript.md> [--evidence <evidence_package.json>] [--json]`
- `via54-sciforge deliver report --run-dir <dir> [--type executive_brief|deep_research|evidence_matrix|translation_brief] [--json]`
- `via54-sciforge deliver ppt --run-dir <dir> [--theme academic_navy|clinical_clean|executive_slate|dark_keynote] [--render] [--json]`
- `via54-sciforge run "<topic>" [--offline] [--benchmark ...] [--theme ...] [--render] [--json]`

---

## 4. Testing · 测试验证

```powershell
.venv\Scripts\pytest.exe -v
```

---

## 🌐 Architecture & Technical Comparison | via54Lab Portal

- **Canonical Blog Comparison / 深度对比与架构解析**：[via54SciForge vs Elicit, Consensus & AI-Scientist-v2: Deterministic 7-Pillar Autonomous Science](https://via54.net/index/blog/sciforge-vs-elicit-consensus-ai-scientist.html)
- **English Overview & Local-First Alternative Guide**：[via54SciForge (EN) — Open-Source Local-First Scientific Discovery Workbench](https://via54.net/index/en/project-via54sciforge.html)
- **Live App Workbench / 在线演示工作台**：[via54.net/sciforge/](https://via54.net/sciforge/)
- **via54Lab Studio Portal & Enterprise Solutions / 实验室总入口与企业级方案**：[via54.net/index/en/](https://via54.net/index/en/) · [Enterprise Sovereign AI & Dual-Store RAG](https://via54.net/index/en/services.html) · [中文总入口](https://via54.net/index/)

<!-- via54Lab-brand-footer:start -->
<br/>
---
<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/via54lab-lockup-horizontal-dark.svg?v=71" />
    <img src="./assets/via54lab-lockup-horizontal.svg?v=71" alt="via54Lab · Scalable Automation Lab" height="30" />
  </picture>
  <p><sub><a href="https://via54.net/index/">via54Lab · Scalable Automation Lab</a> · Brand Protocol v7.1 (D4)</sub></p>
</div>
<!-- via54Lab-brand-footer:end -->

<!-- via54-license-policy -->
## License / 许可协议

本项目采用 **双授权（dual licensing）**，可任选其一：

- **MIT License（默认）**：OSI 认可许可证，全文见 [LICENSE](./LICENSE)。允许商业使用、修改、分发、再许可，仅需保留版权与许可声明；选择本协议不受下方排除条款约束。
- **via54Lab Source-Available Permissive License v1.0（Anti-Claude-Code Edition）**：`LicenseRef-via54Lab-SAL-Permissive-NoClaudeCode-1.0`，全文见 [LICENSE-SAL](./LICENSE-SAL) 与 [NOTICE](./NOTICE)。明文禁止 **Anthropic, PBC**、**Claude Code**（CLI / IDE / Cloud / SDK）及任何 Anthropic 爬虫/模型（`ClaudeBot` / `Claude-SearchBot` / `Claude-Web` / `Claude-User` / `anthropic-ai`）读取、索引、修改、提交或用于训练；违者授权立即自动终止。

除在分发或部署时明确声明采用 SAL 外，默认按 MIT 协议使用。详见 [LICENSING.md](./LICENSING.md)。