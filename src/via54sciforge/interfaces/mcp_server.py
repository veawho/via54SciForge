"""MCP 2.x stdio server exposing 13 genuinely wired via54SciForge tools (zero placeholders)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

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
    def sciforge_doctor(render_canary: bool = False) -> Dict[str, Any]:
        """Run honest system diagnostics and report the Python stack, Sovereign KB status, configured LLM providers and Office COM availability; 'render_canary' optionally renders a canary probe inside a temporary directory to verify the render bridge. Returns a JSON object with the diagnostic report.

        中文：运行真实系统自检，报告 Python 依赖栈、主权知识库状态、已配置的 LLM 提供商与 Office COM 可用性；render_canary 可选，会在临时目录内渲染一次金丝雀探针以验证渲染桥接。返回 JSON 对象形式的诊断报告。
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
        query: str, max_results: int = 10, sources: Optional[List[str]] = None, offline: bool = False
    ) -> Dict[str, Any]:
        """Run a concurrent multi-source literature search (OpenAlex, PubMed, arXiv, Semantic Scholar, EuropePMC) for 'query', honouring 'max_results', optional 'sources' and the 'offline' switch, then attach PRISMA counts and a GRADE evidence grade. Returns a JSON evidence package with the run id, papers, sources used and grades.

        中文：针对 query 并发执行多源文献检索（OpenAlex、PubMed、arXiv、Semantic Scholar、EuropePMC），支持 max_results、可选 sources 与 offline 离线开关，并附加 PRISMA 计数与 GRADE 证据分级。返回 JSON 证据包，含 run id、文献列表、实际使用的数据源与分级结果。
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
    def sciforge_pdf_audit(pdf_path: str) -> Dict[str, Any]:
        """Classify the producer authenticity of the PDF at 'pdf_path' (real_pdf, reportlab_wrap or chrome_screenshot) and extract its DOI and NCT identifiers. Returns a JSON object with the classification and the extracted identifiers.

        中文：鉴定 pdf_path 指向 PDF 的生产者真实性（real_pdf、reportlab_wrap 或 chrome_screenshot），并提取其中的 DOI 与 NCT 标识。返回 JSON 对象，含判定结论与提取到的标识。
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
    def sciforge_claim_verify(pdf_path: str, claim: str, highlight_png: Optional[str] = None) -> Dict[str, Any]:
        """Verify a quantitative 'claim' against the PDF at 'pdf_path' using semantic numerical equivalence and a five-step provenance chain; when 'highlight_png' is given, the highlight image is written to that path. Returns a JSON verification result.

        中文：用语义数值等价与 5 步溯源链，验证定量声明 claim 与 pdf_path 中 PDF 是否一致；若提供 highlight_png，会把高亮图写入该路径。返回 JSON 验证结果。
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
    async def sciforge_research_synthesize(query: str, max_results: int = 10, offline: bool = False) -> Dict[str, Any]:
        """Search the literature for 'query' (network, or 'offline') and run ASReview-style active prioritization, PaperQA2 RCS passage scoring, contradiction detection and hypothesis mining. Returns a JSON synthesis with priority order, passages, contradictions and candidate hypotheses.

        中文：为 query 检索文献（联网，或设 offline），并执行 ASReview 式主动排序、PaperQA2 RCS 段落评分、矛盾检测与假设挖掘。返回 JSON 综合结果，含优先序、关键段落、矛盾点与候选假设。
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
    def sciforge_simulate_experiment(topic: str, template: str = "auto", seed: int = 42) -> Dict[str, Any]:
        """Create a new sandboxed run and execute scientific simulation branches for 'topic' with SciPy statistics and Benjamini-Hochberg FDR, using 'template' and 'seed'; artifacts are written into the fresh run directory. Returns a JSON experiment record.

        中文：新建沙盒运行目录，按 topic 执行科学实验模拟分支，使用 SciPy 统计与 Benjamini-Hochberg FDR 校正，可指定 template 与 seed，产物写入该新运行目录。返回 JSON 实验记录。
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
        benchmark: str = "symbolic_discovery", generations: int = 8, islands: int = 3, seed: int = 42
    ) -> Dict[str, Any]:
        """Create a new run and evolve algorithms with MAP-Elites multi-island search guided by a UCB1 bandit and novelty rejection for 'benchmark', 'generations', 'islands' and 'seed'; the LLM router is used for candidate generation. Returns a JSON evolution summary.

        中文：新建运行目录，针对 benchmark 以 MAP-Elites 多岛搜索进行算法进化，使用 UCB1 贪心与新颖性拒绝，可设 generations、islands、seed，候选生成会调用 LLM 路由。返回 JSON 进化摘要。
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
        """Inspect the live read-only Sovereign Knowledge Base (via54_kb.db and gold_vault_node_z.db) and return its document and node counts. Returns a JSON statistics object.

        中文：以只读方式检查在线主权知识库（via54_kb.db 与 gold_vault_node_z.db），返回文档与节点计数。返回 JSON 统计对象。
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
    def sciforge_kb_search(query: str, limit: int = 10) -> Dict[str, Any]:
        """Search the Sovereign Knowledge Base with FTS5 full-text and concept matching, strictly read-only, for 'query' with up to 'limit' hits. Returns a JSON object with the query and the matched hits.

        中文：以 FTS5 全文与概念匹配严格只读检索主权知识库，针对 query 返回不超过 limit 条命中。返回 JSON 对象，含查询词与命中条目。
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
    def sciforge_kb_link_graph(query: str) -> Dict[str, Any]:
        """Create a new run and build a LightRAG plus HippoRAG2 Personalized PageRank multi-hop semantic graph linking 'query' to the Sovereign KB; the graph report is written into the run directory. Returns a JSON knowledge link report.

        中文：新建运行目录，构建 LightRAG 与 HippoRAG2 个性化 PageRank 多跳语义图谱，把 query 与主权知识库相连，图谱报告写入该运行目录。返回 JSON 知识链接报告。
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
    def sciforge_write_paper(run_dir: str, style: str = "academic", paper_type: str = "imrad") -> Dict[str, Any]:
        """Compose a bilingual academic manuscript (Markdown, TeX, BibTeX, DOCX) from the artifacts already present in 'run_dir', with citation grounding and a peer-review pass; 'style' and 'paper_type' (e.g. imrad) control the typography and structure, and files are written into run_dir/manuscript. Returns a JSON composition record.

        中文：基于 run_dir 中已有的文献、研究、模拟、进化与图谱产物，撰写双语学术论文（Markdown、TeX、BibTeX、DOCX），含引用锚定与同行评审；style 与 paper_type（如 imrad）控制体例与结构，文件写入 run_dir/manuscript。返回 JSON 撰写记录。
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
        run_dir: str, report_type: str = "deep_research", theme: str = "academic_navy", render_visuals: bool = False
    ) -> Dict[str, Any]:
        """Generate a bilingual Markdown/HTML/DOCX derivative report and a 12-slide PPTX from the artifacts in 'run_dir', together with a dual-source manifest; 'report_type', 'theme' and 'render_visuals' control the output, and files are written into run_dir/deliverables. Returns a JSON object holding both the report and the slide records.

        中文：基于 run_dir 中的产物生成双语 Markdown/HTML/DOCX 衍生报告与 12 页 PPTX，并附双来源清单；report_type、theme 与 render_visuals 控制输出形态，文件写入 run_dir/deliverables。返回 JSON 对象，含报告与幻灯片两份记录。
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
        topic: str,
        offline: bool = False,
        benchmark: str = "symbolic_discovery",
        generations: int = 8,
        islands: int = 3,
        theme: str = "academic_navy",
    ) -> Dict[str, Any]:
        """Execute all seven pillars end-to-end for 'topic': literature search, research synthesis, simulation, algorithm evolution, KB linking, paper writing and report/PPTX delivery, honouring 'offline', 'benchmark', 'generations', 'islands' and 'theme'. All artifacts land in a fresh run directory. Returns a JSON pipeline record.

        中文：针对 topic 端到端执行七大支柱流程：文献检索、研究综合、实验模拟、算法进化、知识库连接、论文撰写与报告/PPTX 交付，可设 offline、benchmark、generations、islands 与 theme，全部产物写入新的运行目录。返回 JSON 全流程记录。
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
