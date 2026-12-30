"""MCP 2.x stdio server exposing 13 genuinely wired via54SciForge tools (zero placeholders)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from via54sciforge.core.config import SciForgeConfig
from via54sciforge.core.doctor import run_doctor
from via54sciforge.core.llm import LLMRouter
from via54sciforge.core.models import (
    EvidencePackage,
    EvolutionRunResult,
    ExperimentRun,
    ExperimentSpec,
    KnowledgeLinkReport,
    ManuscriptSpec,
    ResearchQuestion,
    ResearchSynthesis,
    SlideSpec,
)
from via54sciforge.core.storage import WorkspaceStore
from via54sciforge.deliverables.pptx_builder import AcademicPPTXBuilder
from via54sciforge.deliverables.reports import DerivativeReportGenerator
from via54sciforge.evolution.engine import EvolutionEngine
from via54sciforge.kb_bridge.graph_engine import HybridKnowledgeGraph
from via54sciforge.kb_bridge.local_kb import LocalKBFederation
from via54sciforge.literature.grader import compute_prisma_counts, grade_evidence_package
from via54sciforge.literature.pdf_audit import classify_pdf_producer
from via54sciforge.literature.researcher import synthesize_research
from via54sciforge.literature.sources import LiteratureRouter
from via54sciforge.literature.verifier import verify_claim_against_pdf
from via54sciforge.orchestrator.pipeline import SciForgePipeline
from via54sciforge.simulation.runner import ExperimentManager
from via54sciforge.writing.composer import ManuscriptComposer

# Ensure all logging stays on stderr so JSON-RPC stdout remains spotless.
logging.basicConfig(stream=sys.stderr, level=logging.INFO)


def create_mcp_server(config: Optional[SciForgeConfig] = None) -> MCPServer:
    cfg = config or SciForgeConfig.load()
    mcp = MCPServer(
        name="via54SciForge",
        instructions="Unified autonomous scientific research, simulation, algorithm evolution, Sovereign KB linking, academic writing, and deliverable suite.",
    )

    @mcp.tool(
        title="系统自检诊断",
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def sciforge_doctor(
        render_canary: Annotated[bool, Field(description="Set true to additionally render a canary DOCX/PPTX probe inside a temporary directory to prove the Office/render bridge works. Slower (seconds), and the temporary directory is discarded; nothing is written into the workspace. Leave false for a fast status-only check.")] = False,
    ) -> Dict[str, Any]:
        """
        Run genuine system diagnostics for this server and report what does and does not work: the Python dependency stack, Sovereign KB reachability (via54_kb.db / gold_vault_node_z.db), which LLM providers are configured, and whether Office COM is available for DOCX/PPTX rendering. Read-only; with render_canary=true it additionally renders a throwaway document inside a temporary directory (slower, nothing is kept) to prove the render bridge works end to end. Returns a JSON report with one status per check plus remediation hints. Use this first whenever any sciforge_* tool fails unexpectedly or before a long pipeline run; use sciforge_kb_stats instead when you only need knowledge-base document and node counts.

        中文：真实系统自检，逐项报告依赖栈、主权知识库可达性、已配置 LLM 提供商与 Office COM 状态；只读，render_canary=true 会额外在临时目录渲染一次丢弃式文档以验证渲染桥接。返回 JSON 报告。任意 sciforge_* 工具异常或跑长流程前先调用；只查知识库计数请改用 sciforge_kb_stats。
        """
        return run_doctor(cfg, render_canary=render_canary)

    @mcp.tool(
        title="多源文献检索",
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=True,
        ),
    )
    async def sciforge_lit_search(
        query: Annotated[str, Field(description="Free-text literature search string: a topic, a drug plus disease, or a plain-language PICO question. Sources treat it as keywords, so boolean operators and field tags are not interpreted.")],
        max_results: Annotated[int, Field(description="Per-source number of records to request (default 10). Clamped by the server's max_results_per_source setting and by each source's hard cap (OpenAlex 25, PubMed 20, arXiv/Semantic Scholar/EuropePMC 15). The merged, deduplicated package keeps at most this many papers, so larger values mostly add latency.")] = 10,
        sources: Annotated[Optional[List[str]], Field(description="Optional subset of source ids to query: openalex, pubmed, arxiv, semanticscholar, europepmc. Omit it (or pass an empty list) to query all five; narrowing the list is the fastest way to cut runtime.")] = None,
        offline: Annotated[bool, Field(description="true = make no network call at all: return the deterministic local seed corpus instead of live API results. Use it for air-gapped machines, reproducible tests and demos.")] = False,
    ) -> Dict[str, Any]:
        """
        Search five external literature sources concurrently - OpenAlex, PubMed, arXiv, Semantic Scholar and EuropePMC - for query, then attach PRISMA attrition counts and a GRADE certainty grade. Returns a JSON evidence package: run_id, question, deduplicated papers, prisma_counts, grade and sources_used. max_results is the per-source request cap (default 10); sources narrows the run to a subset; offline=true never touches the network and returns the deterministic local seed corpus instead. Read-only: no file, run directory or database row is written. Use this to gather citable external literature; use sciforge_kb_search for your own Sovereign KB, and sciforge_research_synthesize when you also want prioritisation, contradiction analysis and hypotheses on top of the same search.

        中文：并发检索 OpenAlex、PubMed、arXiv、Semantic Scholar、EuropePMC 五源，附 PRISMA 计数与 GRADE 分级，返回 JSON 证据包。max_results 为每源请求上限（默认 10，另受服务器配置与各源硬上限约束）；sources 可限定五源子集；offline=true 完全不联网，改用确定性本地种子语料。只读，不写任何文件或数据库。采集外部文献用它；查自有知识库用 sciforge_kb_search；要优先级/矛盾/假设用 sciforge_research_synthesize。
        """
        router = LiteratureRouter(cfg)
        q = ResearchQuestion(query=query, max_results=max_results, sources=sources or [])
        papers, used, raw_cnt = await router.search_async(q, offline=offline)
        grade = grade_evidence_package(papers)
        return EvidencePackage(
            run_id=WorkspaceStore.new_run_id("lit"),
            question=q,
            papers=papers,
            prisma_counts=compute_prisma_counts(raw_cnt, papers),
            grade=grade,
            sources_used=used,
        ).model_dump()

    @mcp.tool(
        title="PDF来源真实性鉴定",
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def sciforge_pdf_audit(
        pdf_path: Annotated[str, Field(description="Readable local path to the PDF to inspect (absolute, or relative to the server working directory). URLs and uploads are not supported; a missing file comes back as pdf_type=unknown with repair_strategy=file_missing instead of raising.")],
    ) -> Dict[str, Any]:
        """
        Classify how a PDF was produced and extract its identifiers, using the via54Medit L0 producer taxonomy. pdf_type is one of real_pdf (whitelisted typesetting engines such as LaTeX/InDesign/Veeva), meeting_abstract (ASCO/ESMO-style abstract builders), reportlab_wrap (text wrapped programmatically by reportlab), chrome_screenshot (headless-browser print: Chromium, Skia, WeasyPrint, wkhtmltopdf) or unknown. pdf_path must be a readable local file - no URLs, no upload. Fully local and read-only: the PDF is only read, nothing is written and no network call is made. Returns a JSON object with pdf_type, producer/creator metadata, page and character counts, extracted DOI, the NCT list, repair_strategy, l0_crossref_verified and issues. Use this to judge one suspicious file's provenance; use sciforge_claim_verify to test whether a specific numeric claim really appears in a PDF, and sciforge_doctor when the toolchain rather than a document is in doubt.

        中文：用 via54Medit L0 生产者分类法判定 PDF 生产方式（real_pdf、meeting_abstract、reportlab_wrap、chrome_screenshot、unknown），并提取 DOI、NCT 等结构信息。pdf_path 必须是本地可读路径，文件不存在时返回 unknown 与 file_missing 而非报错。纯本地只读，不写盘、不联网。判断单份文件真伪用它；校验具体数值声明用 sciforge_claim_verify；怀疑工具链本身有问题用 sciforge_doctor。
        """
        return classify_pdf_producer(Path(pdf_path)).model_dump()

    @mcp.tool(
        title="文献声明溯源校验",
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def sciforge_claim_verify(
        pdf_path: Annotated[str, Field(description="Readable local path to the PDF that should contain the claim. The file is only read, never modified.")],
        claim: Annotated[str, Field(description="One factual statement to verify, containing the numbers to match (effect size, p-value, sample size, HR/OR). Qualitative statements without numbers cannot be matched by the semantic-numerical equivalence step and come back unsupported.")],
        highlight_png: Annotated[Optional[str], Field(description="Output path for a PNG of the matching passage. When set the image is written there, overwriting any existing file at that path; when omitted nothing is written to disk at all.")] = None,
    ) -> Dict[str, Any]:
        """
        Check one quantitative claim against the text of a PDF using semantic numerical equivalence plus a five-step provenance chain. claim must be a single factual statement carrying numbers; vague qualitative statements cannot be matched and come back unsupported. pdf_path is a readable local PDF. highlight_png is an output path: when set, the matching passage is rendered to that PNG and any existing file there is overwritten; when omitted nothing is written at all. Returns a JSON verification result with the verdict, matched passage and locations, equivalence matches and the 5-step chain. This is the only pillar tool that can touch the filesystem, and only through highlight_png, so it is safe to repeat with highlight_png omitted. Use it to verify a claim you already extracted; use sciforge_pdf_audit to judge how the PDF was produced, and sciforge_lit_search when you still need to find sources.

        中文：用语义数值等价与 5 步溯源链校验单条定量声明是否真的出自该 PDF。claim 需含具体数值，纯定性表述会被判为不支持；highlight_png 为高亮图输出路径，指定时写入并覆盖同名文件，不指定则完全不写盘。返回 JSON 判定结果与溯源链。校验已提取的声明用它；判断 PDF 生产方式用 sciforge_pdf_audit；还需找文献用 sciforge_lit_search。
        """
        hp = Path(highlight_png) if highlight_png else None
        return verify_claim_against_pdf(claim, Path(pdf_path), highlight_out_path=hp).model_dump()

    @mcp.tool(
        title="文献综合与假设挖掘",
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=True,
        ),
    )
    async def sciforge_research_synthesize(
        query: Annotated[str, Field(description="Research question or topic in free text. It is passed to the literature sources as keywords, so plain wording plus the key entities works better than long prose.")],
        max_results: Annotated[int, Field(description="Per-source request cap (default 10) and also the size of the merged evidence set the synthesis runs over. Larger values give the miner more material but cost latency and API quota.")] = 10,
        offline: Annotated[bool, Field(description="true = skip every network call and synthesise over the deterministic local seed corpus. This is the only mode that works on an air-gapped machine.")] = False,
    ) -> Dict[str, Any]:
        """
        Search the literature for query and then interpret it: ASReview-style active prioritisation, PaperQA2 RCS passage scoring, contradiction detection and hypothesis mining. Returns JSON with the priority order, key passages, contradictions and candidate hypotheses. max_results is the per-source cap (default 10) and also bounds the merged evidence set the miner sees. offline=true skips every network call and works over the deterministic local corpus, which is the only air-gapped mode. Writes nothing to disk - the run id is generated in memory and no run directory is created. Use this when you need interpretation rather than a paper list; use sciforge_lit_search for the plain evidence package, and sciforge_run_full_pipeline when you want synthesis plus simulation, writing and delivery in one orchestrated call.

        中文：检索 query 后做文献综合：ASReview 式主动排序、PaperQA2 RCS 段落评分、矛盾检测与假设挖掘，返回优先序、关键段落、矛盾点与候选假设。max_results 为每源上限（默认 10），也是送入综合的证据集规模；offline=true 完全不联网，只用确定性本地语料。不写盘、不建运行目录。需要解读而非文献清单时用它；只要证据包用 sciforge_lit_search；要综合+模拟+写作+交付一次跑完用 sciforge_run_full_pipeline。
        """
        router = LiteratureRouter(cfg)
        q = ResearchQuestion(query=query, max_results=max_results)
        papers, used, raw_cnt = await router.search_async(q, offline=offline)
        pkg = EvidencePackage(
            run_id=WorkspaceStore.new_run_id("res"),
            question=q,
            papers=papers,
            prisma_counts=compute_prisma_counts(raw_cnt, papers),
            grade=grade_evidence_package(papers),
            sources_used=used,
        )
        return synthesize_research(pkg, LLMRouter(cfg.llm)).model_dump()

    @mcp.tool(
        title="沙盒实验模拟",
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=False,
        ),
    )
    def sciforge_simulate_experiment(
        topic: Annotated[str, Field(description="Hypothesis or research topic that the simulation branches are generated for. It also drives template=auto resolution through keyword matching (clinical/trial/survival/cancer, ode/kinetic/epidemic, network/graph/diffusion).")],
        template: Annotated[str, Field(description="Simulation family: auto (default), clinical_rct_monte_carlo, ode_dynamical_system, network_diffusion_abm or ml_ablation_benchmark. auto picks a family from the topic keywords (clinical/trial/survival -> RCT, ode/kinetic/epidemic -> ODE, network/graph/diffusion -> ABM) and falls back to ml_ablation_benchmark when nothing matches, so an explicit value is the only way to pin the statistics used.", json_schema_extra={"enum": ["auto", "clinical_rct_monte_carlo", "ode_dynamical_system", "network_diffusion_abm", "ml_ablation_benchmark"]})] = "auto",
        seed: Annotated[int, Field(description="RNG seed baked into every generated simulation script (default 42). The same topic + template + seed reproduces the same metrics; change it to sample a different draw, and reuse it to make a result reproducible in a report.")] = 42,
    ) -> Dict[str, Any]:
        """
        Create a fresh run directory and execute hypothesis-driven simulation branches for topic: parameterised Python templates run inside an AST-validated sandbox with a timeout, followed by SciPy statistics (Welch t-test, Mann-Whitney U, Kaplan-Meier/log-rank) and Benjamini-Hochberg FDR correction across branches. Always writes: per-branch metrics.json, the winning-branch selection, stats_report.json and PNG figures under the new run directory, and every call allocates a new run id, so this tool is not idempotent. template selects the family (auto, clinical_rct_monte_carlo, ode_dynamical_system, network_diffusion_abm, ml_ablation_benchmark) and seed makes a run reproducible. Use this for a single experiment; use sciforge_run_full_pipeline when simulation is one step of the seven-pillar flow, and sciforge_evolve_algorithm when the object being optimised is code rather than a hypothesis.

        中文：新建运行目录，按 topic 生成并执行沙盒实验分支（AST 校验 + 超时），再用 SciPy 统计与 Benjamini-Hochberg FDR 做分支间校正。必然写盘：各分支 metrics.json、获胜分支、stats_report.json 与图片都落在新运行目录；每次调用新建 run id，非幂等。template 取 auto|clinical_rct_monte_carlo|ode_dynamical_system|network_diffusion_abm|ml_ablation_benchmark，auto 按 topic 关键词选族并回退 ml_ablation_benchmark；seed 决定可复现性。单个实验用它；要整条七支柱流程用 sciforge_run_full_pipeline；要优化代码而非假设用 sciforge_evolve_algorithm。
        """
        store = WorkspaceStore(cfg.paths.runs_path, cfg.paths.state_db_path)
        rid = store.new_run_id("sim")
        rdir = store.prepare_run_dir(rid)
        return ExperimentManager(cfg.simulation.sandbox_timeout_s, cfg.simulation.dpi).run_experiment(
            rid, rdir / "simulation", ExperimentSpec(template=template, seed=seed), topic=topic
        ).model_dump()

    @mcp.tool(
        title="算法进化实验",
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=True,
        ),
    )
    def sciforge_evolve_algorithm(
        benchmark: Annotated[str, Field(description="Benchmark that scores candidate algorithms: symbolic_discovery (default), circle_packing or evidence_scoring. Any other value fails with the list of valid names.", json_schema_extra={"enum": ["symbolic_discovery", "circle_packing", "evidence_scoring"]})] = "symbolic_discovery",
        generations: Annotated[int, Field(description="Evolve iterations per island (default 8). Each generation asks the configured LLM router for candidates, so runtime and token cost grow roughly linearly; keep it at or below about 15 for interactive use.")] = 8,
        islands: Annotated[int, Field(description="Number of MAP-Elites archives searched in parallel (default 3). More islands explore wider at proportionally higher LLM cost; 1 gives a single-archive search.")] = 3,
        seed: Annotated[int, Field(description="Seed for mutation, archive sampling and candidate selection (default 42). Same benchmark + seed reproduces the same evolutionary trajectory, which is what makes a result reportable.")] = 42,
    ) -> Dict[str, Any]:
        """
        Create a new run and evolve candidate algorithms with MAP-Elites multi-island search, a UCB1 bandit for island selection and novelty rejection for duplicates. benchmark must be symbolic_discovery (default), circle_packing or evidence_scoring; anything else fails with the valid names. generations is the iterations per island (default 8) and islands the number of parallel archives (default 3) - both multiply LLM calls, so they dominate runtime. seed (default 42) makes a trajectory reproducible. Always writes a new run directory holding the archive, candidates and evolution summary, and is not idempotent. Use this for algorithm search in code space; use sciforge_simulate_experiment for statistical experiments that need no LLM in the loop, and sciforge_run_full_pipeline to include evolution in the orchestrated flow.

        中文：新建运行目录，用 MAP-Elites 多岛搜索 + UCB1 岛选择 + 新颖性拒绝做算法进化。benchmark 仅取 symbolic_discovery（默认）、circle_packing、evidence_scoring，其他值报错并列出合法名；generations（默认 8）与 islands（默认 3）都乘算 LLM 调用、决定耗时；seed（默认 42）保证轨迹可复现。必然新建运行目录并写盘，非幂等。代码空间搜索用它；不需要 LLM 的统计实验用 sciforge_simulate_experiment；要纳入整条流程用 sciforge_run_full_pipeline。
        """
        store = WorkspaceStore(cfg.paths.runs_path, cfg.paths.state_db_path)
        rid = store.new_run_id("evo")
        rdir = store.prepare_run_dir(rid)
        return EvolutionEngine(dpi=cfg.simulation.dpi).evolve(
            rid, rdir / "evolution", benchmark_name=benchmark, generations=generations, num_islands=islands, seed=seed, llm_router=LLMRouter(cfg.llm)
        ).model_dump()

    @mcp.tool(
        title="主权知识库统计",
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def sciforge_kb_stats() -> Dict[str, Any]:
        """
        Report the live size of the Sovereign Knowledge Base by opening via54_kb.db and gold_vault_node_z.db read-only: document counts, node counts and the per-database breakdown. Strictly read-only and offline - no run directory, no file write, no network. Returns a JSON statistics object. Use it to confirm the KB exists and is populated before searching or linking, and to distinguish an empty KB from a broken query; use sciforge_kb_search to read actual content, and sciforge_doctor for whole-stack diagnostics.

        中文：以只读方式打开 via54_kb.db 与 gold_vault_node_z.db，报告文档数、节点数与分库明细。严格只读且离线：不建运行目录、不写盘、不联网，返回 JSON 统计对象。检索或建图前用它确认知识库存在且有内容，也能区分"库为空"与"查询有问题"；要读内容用 sciforge_kb_search，要全栈诊断用 sciforge_doctor。
        """
        return LocalKBFederation(cfg).inspect_kb_stats()

    @mcp.tool(
        title="主权知识库检索",
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def sciforge_kb_search(
        query: Annotated[str, Field(description="Keyword phrase or short question matched with FTS5 full-text plus concept matching. Entity names and two-to-six word phrases score best; long prose dilutes matching because the query is tokenised.")],
        limit: Annotated[int, Field(description="Maximum number of hits returned (default 10). Ranking is by the FTS5/concept score, so a small limit already returns the strongest matches.")] = 10,
    ) -> Dict[str, Any]:
        """
        Search the Sovereign Knowledge Base with FTS5 full-text and concept matching and return the top hits. query is a keyword phrase or short question - FTS5 tokenises it, so entity names and short phrases score best while long prose dilutes matching. limit caps returned hits (default 10). Strictly read-only and offline: no run is created and nothing is written. Returns JSON with the query and a hits array of per-hit metadata. Use this for your own curated corpus; use sciforge_lit_search for external literature, and sciforge_kb_link_graph when you need multi-hop relations instead of a flat hit list.

        中文：以 FTS5 全文 + 概念匹配严格只读检索主权知识库，返回命中列表。query 宜用实体名或 2-6 词短语（会被分词，长段落反而稀释匹配），limit 控制返回条数（默认 10）。不建运行目录、不写盘、不联网。查自有语料用它；查外部文献用 sciforge_lit_search；要多跳关系而非扁平命中用 sciforge_kb_link_graph。
        """
        hits = LocalKBFederation(cfg).search_fts(query, limit=limit)
        return {"query": query, "hits": [h.model_dump() for h in hits]}

    @mcp.tool(
        title="知识图谱多跳链接",
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=False,
        ),
    )
    def sciforge_kb_link_graph(
        query: Annotated[str, Field(description="Short topic, entity name or research question to anchor the graph. It is used both as the FTS5 keyword query and as the root node label, and the node title keeps only the first ~50 characters, so keep it short rather than pasting a long paragraph.")],
    ) -> Dict[str, Any]:
        """
        Create a new run and build a multi-hop semantic graph that links query into the Sovereign KB, combining LightRAG entity/relation extraction with HippoRAG2 personalised PageRank over cross-references and gold edges. query is a short topic, entity name or research question: it serves both as the FTS5 keyword query and as the root node label (truncated to ~50 characters in the title), so keep it short. Always writes: the graph report and query artifacts land in the new run directory under knowledge/, and every call allocates a new run id, so it is not idempotent. Returns a JSON knowledge-link report with nodes, edges, cross-references and gold edges. Use this when you need relationships or bridges between concepts; use sciforge_kb_search for a flat keyword hit list, and sciforge_write_paper or sciforge_deliver_report_and_ppt to consume the report afterwards.

        中文：新建运行目录，用 LightRAG 实体关系抽取 + HippoRAG2 个性化 PageRank 构建多跳语义图谱，把 query 接入主权知识库。query 同时作为 FTS5 关键词与根节点标签（标题截断约 50 字符），宜短不宜长。必然写盘：图谱报告落在新运行目录 knowledge/ 下，每次调用新建 run id，非幂等。需要概念间关系用它；要扁平关键词命中用 sciforge_kb_search；后续可由 sciforge_write_paper 或 sciforge_deliver_report_and_ppt 消费该报告。
        """
        store = WorkspaceStore(cfg.paths.runs_path, cfg.paths.state_db_path)
        rid = store.new_run_id("kb")
        rdir = store.prepare_run_dir(rid)
        return HybridKnowledgeGraph(cfg).link_and_analyze(rid, query, rdir / "knowledge").model_dump()

    @mcp.tool(
        title="双语论文撰写",
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=True,
            openWorldHint=True,
        ),
    )
    def sciforge_write_paper(
        run_dir: Annotated[str, Field(description="Existing run directory to read artifacts from (absolute, or relative to the server working directory) - typically the path returned by sciforge_run_full_pipeline or left by the pillar tools. Missing pillar JSON files are skipped, so a partial run still yields a shorter manuscript instead of an error.")],
        style: Annotated[str, Field(description="LaTeX and bibliography style: ieee, nature, neurips or academic (default). It changes the TeX preamble/bibliography formatting, not the scientific content.", json_schema_extra={"enum": ["ieee", "nature", "neurips", "academic"]})] = "academic",
        paper_type: Annotated[str, Field(description="Manuscript structure: imrad (default), systematic_review or technical_monograph. Choose systematic_review when the evidence package is a screening/PRISMA result, and technical_monograph when the deliverable is a methods-heavy document rather than a study report.", json_schema_extra={"enum": ["imrad", "systematic_review", "technical_monograph"]})] = "imrad",
    ) -> Dict[str, Any]:
        """
        Compose a bilingual academic manuscript from the artifacts already present in an existing run directory: Markdown, LaTeX, BibTeX and DOCX, with citation grounding and a peer-review pass. run_dir is the run to read; missing pillar files are skipped rather than treated as errors, so a partial run still produces a shorter manuscript instead of failing. style sets the TeX/bibliography style (ieee, nature, neurips, academic) and paper_type the structure (imrad, systematic_review, technical_monograph). Writes into run_dir/manuscript and overwrites same-named md/tex/bib/docx files from an earlier composition; the run directory itself is not recreated, so the input artifacts survive. Returns a JSON composition record with output paths, word count, stylometry and citation audit. Use this for the manuscript; use sciforge_deliver_report_and_ppt for the standalone report and slide deck.

        中文：基于已存在的运行目录中的产物撰写双语论文（Markdown、TeX、BibTeX、DOCX），含引用锚定与同行评审；缺失的支柱文件会被跳过而不报错。style 取 ieee|nature|neurips|academic（默认 academic），paper_type 取 imrad|systematic_review|technical_monograph（默认 imrad）。写入 run_dir/manuscript 并覆盖同名文件，不重建运行目录，原产物保留。返回 JSON 撰写记录（路径、字数、文体计量、引用审计）。写论文用它；只要报告与幻灯片用 sciforge_deliver_report_and_ppt。
        """
        rd = Path(run_dir)
        ev_p, syn_p, exp_p, evo_p, kb_p = (
            rd / "literature" / "evidence_package.json",
            rd / "research" / "synthesis.json",
            rd / "simulation" / "experiment_run.json",
            rd / "evolution" / "evolution_summary.json",
            rd / "knowledge" / "knowledge_link_report.json",
        )
        ev = EvidencePackage.model_validate_json(ev_p.read_text(encoding="utf-8")) if ev_p.exists() else None
        syn = ResearchSynthesis.model_validate_json(syn_p.read_text(encoding="utf-8")) if syn_p.exists() else None
        exp = ExperimentRun.model_validate_json(exp_p.read_text(encoding="utf-8")) if exp_p.exists() else None
        evo = EvolutionRunResult.model_validate_json(evo_p.read_text(encoding="utf-8")) if evo_p.exists() else None
        kb = KnowledgeLinkReport.model_validate_json(kb_p.read_text(encoding="utf-8")) if kb_p.exists() else None
        return ManuscriptComposer(LLMRouter(cfg.llm)).compose(
            rd.name, rd / "manuscript", ev.question.query if ev else rd.name, ManuscriptSpec(paper_type=paper_type, latex_style=style), ev, syn, exp, evo, kb
        ).model_dump()

    @mcp.tool(
        title="报告与PPT交付",
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def sciforge_deliver_report_and_ppt(
        run_dir: Annotated[str, Field(description="Existing run directory used as the artifact source (absolute, or relative to the server working directory). The literature/research/simulation/evolution/knowledge JSON files are read from it; absent pillars degrade the report and deck instead of raising.")],
        report_type: Annotated[str, Field(description="Report variant: deep_research (default), executive_brief, evidence_matrix or translation_brief. It selects the section set and names the outputs (<report_type>.md/.html/.docx) in run_dir/deliverables.", json_schema_extra={"enum": ["deep_research", "executive_brief", "evidence_matrix", "translation_brief"]})] = "deep_research",
        theme: Annotated[str, Field(description="Deck colour theme: academic_navy (default), clinical_clean, executive_slate or dark_keynote. It only affects the 12-slide PPTX palette and typography, not the report.", json_schema_extra={"enum": ["academic_navy", "clinical_clean", "executive_slate", "dark_keynote"]})] = "academic_navy",
        render_visuals: Annotated[bool, Field(description="false (default) = PPTX only. true additionally renders slide PNGs through the Office/render bridge, which requires a healthy bridge (verify with sciforge_doctor) and makes the call markedly slower; failures are reported per slide in render_status instead of aborting.")] = False,
    ) -> Dict[str, Any]:
        """
        Generate the derivative report and the 12-slide bilingual deck from an existing run directory. run_dir is the artifact source: the literature, research, simulation, evolution and knowledge JSON files are read from it, and missing pillars degrade the output instead of failing. report_type (deep_research, executive_brief, evidence_matrix, translation_brief) selects the section set and the output filenames; theme (academic_navy, clinical_clean, executive_slate, dark_keynote) only changes the deck palette; render_visuals=true additionally renders slide PNGs through the Office/render bridge, which needs a healthy bridge and is much slower. Writes into run_dir/deliverables: report MD/HTML/DOCX, the PPTX and the dual-source manifest, overwriting same-named files from earlier deliveries. Returns a JSON object with the report and slide records. Use this for delivery artifacts; use sciforge_write_paper for the manuscript.

        中文：基于已存在的运行目录生成衍生报告与 12 页双语幻灯片。run_dir 是产物来源目录，缺失的支柱文件只会降低产出完整度而不报错；report_type（deep_research|executive_brief|evidence_matrix|translation_brief）决定章节与输出文件名；theme（academic_navy|clinical_clean|executive_slate|dark_keynote）只影响幻灯片配色；render_visuals=true 会额外渲染幻灯片 PNG，需渲染桥接正常且明显更慢。写入 run_dir/deliverables（报告 MD/HTML/DOCX、PPTX、双来源清单），覆盖同名文件。返回报告与幻灯片两份记录。交付物用它；论文用 sciforge_write_paper。
        """
        rd = Path(run_dir)
        ev_p, syn_p, exp_p, evo_p, kb_p = (
            rd / "literature" / "evidence_package.json",
            rd / "research" / "synthesis.json",
            rd / "simulation" / "experiment_run.json",
            rd / "evolution" / "evolution_summary.json",
            rd / "knowledge" / "knowledge_link_report.json",
        )
        ev = EvidencePackage.model_validate_json(ev_p.read_text(encoding="utf-8")) if ev_p.exists() else None
        syn = ResearchSynthesis.model_validate_json(syn_p.read_text(encoding="utf-8")) if syn_p.exists() else None
        exp = ExperimentRun.model_validate_json(exp_p.read_text(encoding="utf-8")) if exp_p.exists() else None
        evo = EvolutionRunResult.model_validate_json(evo_p.read_text(encoding="utf-8")) if evo_p.exists() else None
        kb = KnowledgeLinkReport.model_validate_json(kb_p.read_text(encoding="utf-8")) if kb_p.exists() else None
        topic = ev.question.query if ev else rd.name
        rep = DerivativeReportGenerator().generate(rd.name, rd / "deliverables", topic, report_type, ev, syn, exp, evo, kb)
        deck = AcademicPPTXBuilder().build(rd.name, rd / "deliverables", topic, SlideSpec(theme=theme, render_visuals=render_visuals), ev, syn, exp, evo, kb)
        return {"report": rep.model_dump(), "slides": deck.model_dump()}

    @mcp.tool(
        title="七支柱全流程",
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=True,
        ),
    )
    def sciforge_run_full_pipeline(
        topic: Annotated[str, Field(description="Research topic for the whole run. It is the search string for the literature pillars, the simulation context, the manuscript subject and the seed of the run id.")],
        offline: Annotated[bool, Field(description="true = keep every literature step on the deterministic local corpus with no network call; the rest of the pillars (simulation, evolution, writing, delivery) are unaffected.")] = False,
        benchmark: Annotated[str, Field(description="Benchmark forwarded to the evolution pillar: symbolic_discovery (default), circle_packing or evidence_scoring.", json_schema_extra={"enum": ["symbolic_discovery", "circle_packing", "evidence_scoring"]})] = "symbolic_discovery",
        generations: Annotated[int, Field(description="Evolution iterations per island (default 8). Each generation calls the LLM router, so this and islands dominate total runtime; lower it first when the run is too slow.")] = 8,
        islands: Annotated[int, Field(description="Parallel MAP-Elites archives for the evolution pillar (default 3). More islands explore wider at proportionally more LLM calls.")] = 3,
        theme: Annotated[str, Field(description="Deck theme for the final PPTX: academic_navy (default), clinical_clean, executive_slate or dark_keynote.", json_schema_extra={"enum": ["academic_navy", "clinical_clean", "executive_slate", "dark_keynote"]})] = "academic_navy",
    ) -> Dict[str, Any]:
        """
        Run all seven pillars end to end in one call for topic and return the fresh run directory holding every artifact: literature search, research synthesis, sandboxed simulation, algorithm evolution, KB graph linking, manuscript writing and report/PPTX delivery. The parameters are the union of the individual pillars - topic drives search, simulation, manuscript subject and run id; offline keeps every literature step local with no network; benchmark, generations and islands configure the evolution pillar and dominate runtime because each generation calls the LLM router; theme sets the deck palette. Long-running and expensive (expect minutes and many LLM calls) and always a new run, so it is not idempotent. Use it when you want the complete deliverable set in one shot; prefer the individual pillar tools when you need to inspect or iterate on one stage, or when a run directory already exists.

        中文：一次调用跑完七支柱并返回新建运行目录及全部产物：文献检索、研究综合、沙盒模拟、算法进化、知识库建图、论文撰写、报告/PPTX 交付。参数是各支柱参数的并集：topic 同时决定检索、模拟、论文主题与 run id；offline 只让文献环节留在本地不联网；benchmark/generations/islands 配置进化支柱并主导耗时（每代都调 LLM）；theme 决定幻灯片配色。耗时且昂贵（分钟级、多次 LLM 调用），每次新建运行目录、非幂等。要一次拿到全套交付物用它；需要逐阶段检查或已有运行目录时改用各支柱工具。
        """
        return SciForgePipeline(cfg).run(
            topic=topic, offline=offline, benchmark=benchmark, generations=generations, islands=islands, ppt_theme=theme
        ).model_dump()

    def _enforce_additional_properties_false(server: MCPServer) -> None:
        """Add "additionalProperties": false to every registered tool's inputSchema."""
        manager = getattr(server, "_tool_manager", None)
        tools = getattr(manager, "_tools", None)
        if not isinstance(tools, dict):
            return
        for tool in tools.values():
            params = getattr(tool, "parameters", None)
            if isinstance(params, dict):
                params["additionalProperties"] = False

    _enforce_additional_properties_false(mcp)

    return mcp


def main() -> None:
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
