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
        """Run real system diagnostics for this server and report what works and what does not: the Python dependency stack, Sovereign KB reachability (via54_kb.db / gold_vault_node_z.db), which LLM providers are configured, and whether the Office COM bridge is available for DOCX/PPTX rendering.

        Rules beyond the schema: the canary probe is the only part that touches disk and it writes solely inside a throwaway temporary directory, so it is safe on a read-only checkout but costs seconds per call; without it the call is a sub-second metadata read. Checks are evaluated and reported one by one, so a broken dependency lowers that check's status instead of failing the call and hiding the rest.

        Failure modes: an unreachable KB is reported as a failing check carrying a remediation hint rather than as an exception, and an unconfigured provider appears as "not configured" instead of silently defaulting to something workable.

        Usage: call it first whenever any sciforge_* tool fails unexpectedly, and before a long pipeline run. Use sciforge_kb_stats when only document and node counts matter, and sciforge_pdf_audit when the doubt is about a document rather than the toolchain.

        中文：环境自检，逐项报告可用性与修复提示。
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
        """Search five external literature sources concurrently and return one deduplicated evidence package carrying PRISMA attrition counts and a GRADE certainty grade.

        Rules beyond the schema: max_results is applied twice - once as the per-source request size and once as the cap on the merged, relevance-ranked set - so pushing it above the smallest source cap buys latency rather than papers. offline replaces the live path with a deterministic seed corpus capped at eight records, which is also the absolute ceiling of what offline mode can return. An unrecognised source id is skipped silently instead of being rejected, so confirm spelling from sources_used.

        Cost: one HTTPS request per named source, so a single-source run is roughly five times cheaper than the default full sweep, and per_source caps (OpenAlex 25, PubMed 20, arXiv/Semantic Scholar/EuropePMC 15) bound the upside of a larger max_results.

        Example: query "semaglutide obesity cardiovascular outcomes" with sources ["pubmed", "openalex"] for a fast two-source sweep.

        Failure modes: per-source exceptions are swallowed and that source simply records 0 in sources_used; when every source comes back empty a six-record offline fallback corpus is substituted and flagged as offline_fallback, so an empty paper list is not reachable. Duplicates are collapsed by paper identity and the survivors are truncated to max_results after relevance ranking.

        Usage: use it to gather citable external literature; use sciforge_kb_search for your own Sovereign KB, and sciforge_research_synthesize when interpretation matters more than a ranked list.

        中文：五源文献检索并附 PRISMA 与 GRADE。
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
        """Classify how a PDF was produced and extract its identifiers with the via54Medit L0 producer taxonomy, so a machine-wrapped or fabricated file can be filtered out before it is cited.

        Rules beyond the schema: the taxonomy is an ordered cascade - reportlab markers outrank browser-print markers, which outrank meeting-abstract builders, which outrank whitelisted typesetting engines - so one file can legitimately match several patterns and the earliest match is what gets reported. A cross-reference confirmation flag travels with the result and stays false whenever no DOI could be anchored, which is the fastest signal that the document has no citable identity.

        Failure modes: a missing or unreadable file is reported as unknown with a file_missing repair strategy instead of raising, and an unrecognised producer also lands in unknown; the two are distinguished by the repair strategy. Nothing is downloaded and no network call is made, so an air-gapped host behaves identically.

        Usage: judge one suspicious document's provenance; use sciforge_claim_verify to test whether a specific number really appears in a PDF, and sciforge_doctor when the toolchain rather than a document is in doubt.

        中文：判定 PDF 生产方式与真伪线索。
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
        """Check one quantitative claim against the text of a PDF using semantic numerical equivalence plus a five-step provenance chain.

        Rules beyond the schema: the score is matched data points over extracted data points, and it maps onto three verdict bands - full corroboration from 0.99 up, high corroboration from 0.70 up, partial/fallback below that. A claim with no numbers does not fail outright: it falls back to matching up to five alphanumeric tokens of three or more characters, which is why a qualitative claim usually scores partial instead of zero. Writing the effect size, p-value or sample size into the claim is what makes the check meaningful.

        Failure modes: a path fitz cannot open raises a tool error rather than returning a verdict, and a readable PDF with no matching passage returns the partial/fallback verdict with an empty location list - the two outcomes differ by whether a result object comes back at all. Locations are ordered by snippet and data-point priority, and the chain keeps at most the first five semantic-equivalence expansions.

        Usage: verify a claim you already extracted; use sciforge_pdf_audit to judge how the PDF was produced, and sciforge_lit_search when you still need to find sources.

        中文：校验单条定量声明是否出自该 PDF。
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
        """Search the literature and then interpret it - active prioritisation, passage scoring, contradiction detection and hypothesis mining over one evidence set.

        Rules beyond the schema: max_results is simultaneously the per-source request size and the ceiling on the evidence set the miner reads, so total cost grows with it roughly linearly (one prioritisation pass per paper plus one synthesis pass for contradictions and hypotheses). offline swaps in the deterministic seed corpus capped at eight records, which caps the material the miner can ever see.

        Example: query "does metformin reduce HCC incidence in cirrhotic patients", max_results 12 for a mid-sized synthesis that still finishes in one model session.

        Failure modes: individual source failures are swallowed and recorded as zero counts in sources_used; a sweep returning nothing falls back to a six-record offline corpus tagged offline_fallback, so an empty synthesis is unreachable. Nothing is written to disk and no run directory is created, so a re-run costs the same tokens again.

        Usage: use it when interpretation is needed on top of a search; use sciforge_lit_search for the plain evidence package, and sciforge_run_full_pipeline when synthesis is one stage of a full run.

        中文：文献综合、矛盾检测与假设挖掘。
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
        """Create a new run and execute hypothesis-driven simulation branches in an AST-validated sandbox, then compare them statistically with FDR correction across branches.

        Rules beyond the schema: only the literal "auto" is resolved - it prefers a hypothesis-recommended family, then matches topic keywords, then falls back to the ML-ablation family. Any other value is passed through unvalidated, and dispatch falls through to the ML-ablation script for names it does not recognise, so a typo silently changes which statistics are computed rather than failing. The seed is incremented per branch, so it fixes the whole branch family at once, not a single run.

        Cost: one sandboxed Python process per branch bounded by the per-branch timeout and no LLM calls, which makes it the cheapest of the compute-heavy tools; raising the branch count scales wall time linearly.

        Failure modes: a branch that times out or exits non-zero stays in the branch list with its return code; the winner is chosen among successful branches and, when none succeeded, among all of them, so a result always returns - read returncode before trusting the metrics. Metrics, the winning selection, the stats report and figures are always written into the new run directory.

        Usage: a single experiment; use sciforge_evolve_algorithm when the thing being optimised is code rather than a hypothesis, and sciforge_run_full_pipeline when simulation is one stage of the seven-pillar flow.

        中文：沙盒分支模拟实验并做统计校正。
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
        """Create a new run and evolve candidate algorithms in code space with MAP-Elites multi-island search, UCB1 island selection and novelty rejection.

        Rules beyond the schema: cost is the product of the two search dimensions - every generation asks the LLM router for candidates inside each island, so total model calls scale with generations multiplied by islands and wall time follows linearly; halving either dimension halves the bill. The benchmark picks the fitness landscape and an unknown name is rejected up front with the list of valid ones, so a typo fails fast instead of scoring against a silent default.

        Example: benchmark circle_packing with 12 generations and 2 islands for an interactive run; raise islands rather than generations when breadth matters more than depth.

        Failure modes: near-duplicates are discarded by novelty rejection and never occupy archive slots, so an archive can end up smaller than the number of candidates tried. The archive, the candidate set and the evolution summary are written into the new run directory even when every candidate is rejected, so a barren run is still inspectable.

        Usage: algorithm search where the artefact is code; use sciforge_simulate_experiment for statistical experiments that need no LLM in the loop, and sciforge_run_full_pipeline to include evolution in the orchestrated flow.

        中文：多岛进化搜索并优化候选算法。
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
        """Report the live size of the Sovereign Knowledge Base by opening both databases read-only: document counts, node counts and the per-database breakdown.

        Rules beyond the schema: the two databases are reported separately before any total, so a healthy document count with an empty concept layer is visible as such - that split is what makes the report usable for triage rather than decoration. Per-table counts are read from the files at call time, so a KB rebuilt between calls shows the new numbers immediately.

        Failure modes: a missing database is not an error - it surfaces as an existence flag set to false with that database's table counts absent, so an all-flags-false report means there is no KB at this path, not that the query broke.

        Usage: call it before searching or linking to confirm the KB is populated and to tell "empty KB" apart from "bad query"; use sciforge_kb_search to read content and sciforge_doctor for whole-stack diagnostics.

        中文：统计知识库文档与节点规模。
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
        """Search the Sovereign Knowledge Base with FTS5 full text plus concept matching and return the best-ranked hits.

        Rules beyond the schema: the query is tokenised into at most six terms that are OR-combined, so a seventh keyword changes nothing and long prose dilutes the ranking instead of improving recall. Ranking is BM25 ascending (a lower score is a better match) and only the first hit per title survives, so duplicates collapse rather than fill the list. limit truncates rather than paginates - there is no cursor, so raise it to walk further down the same ordering.

        Example: "HCC surveillance interval" outperforms "what is the recommended surveillance interval for HCC patients" because the extra words only add noise terms.

        Failure modes: an FTS5 syntax error falls back to a LIKE scan over concepts rather than failing; a missing KB file yields an empty hits array rather than an error, which looks identical to a genuine miss unless sciforge_kb_stats is checked first.

        Usage: your own curated corpus; use sciforge_lit_search for external literature, and sciforge_kb_link_graph when relations matter more than a flat hit list.

        中文：知识库全文与概念检索。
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
        """Create a new run and build a multi-hop semantic graph that anchors a topic in the Sovereign KB, combining entity/relation extraction with personalised PageRank over cross-references and gold edges.

        Rules beyond the schema: the query serves two roles at once - the FTS5 keyword that seeds retrieval and the root node label, which is truncated to roughly fifty characters - so a short topic or entity name beats a full research question, which would both dilute the seed set and get its label chopped. Graph breadth follows the KB's own cross-reference density rather than a parameter, so there is no result cap to tune.

        Failure modes: an empty or unpopulated KB produces a near-empty graph report instead of an error, so check node and edge counts before consuming it downstream. The report and its query artifacts always land in the new run directory under knowledge/.

        Usage: use it when relationships or bridges between concepts matter; use sciforge_kb_search for a flat hit list, and sciforge_write_paper or sciforge_deliver_report_and_ppt to consume the report afterwards.

        中文：构建知识图谱多跳语义关系。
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
        """Compose a bilingual academic manuscript from the pillar artifacts already present in a run directory: Markdown, LaTeX, BibTeX and DOCX, with citation grounding and a peer-review pass.

        Rules beyond the schema: the run directory is the only input, so the manuscript inherits exactly the pillars that exist and the two style dimensions are independent - the style rewrites the TeX preamble and bibliography formatting while the paper type rewrites the section skeleton, so either can change without re-running any pillar. An unrecognised style or paper type fails model validation before a single file is written.

        Failure modes: a run directory with no pillar artifacts is not an error - it yields a short manuscript with no evidence, so verify the inputs first rather than assuming the output is complete. Recomposing overwrites same-named md/tex/bib/docx files from an earlier pass while leaving the source artifacts untouched, so the manuscript is safe to regenerate but never append to.

        Usage: the manuscript; use sciforge_deliver_report_and_ppt for the standalone report and slide deck.

        中文：撰写双语学术论文与参考文献。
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
        """Generate the derivative report and the bilingual slide deck from an existing run directory.

        Rules beyond the schema: the report variant selects both the section set and the output file names, while the theme only repaints the deck and leaves the report untouched - so a theme change costs one deck build and no report regeneration. An unrecognised report variant is not rejected: it falls back to generic section titles while still using the given value in the output file names, which means a typo produces a plausible report under an unexpected name.

        Cost: rendering slide images adds one render pass per slide through the Office bridge and dominates runtime; leaving it off keeps the call to report and deck assembly only.

        Failure modes: missing pillar files degrade the report and deck rather than failing the call; per-slide render failures are collected into a render status field instead of aborting, so a partial deck is still delivered. Files from an earlier delivery with the same names are overwritten.

        Usage: delivery artifacts; use sciforge_write_paper for the manuscript.

        中文：生成衍生报告与双语幻灯片。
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
        """Run all seven pillars end to end in one call and return the new run directory holding every artifact: literature search, research synthesis, sandboxed simulation, algorithm evolution, KB graph linking, manuscript writing and report/deck delivery.

        Rules beyond the schema: the parameters are the union of the pillar parameters and each one reaches only its own pillar - offline constrains literature alone while simulation, evolution, writing and delivery still run, and the theme reaches only the deck. Cost is the sum of the pillars and is dominated by the evolution dimensions, because generations multiplied by islands is the multiplier on LLM calls; a full run is minutes, not seconds.

        Example: a first pass with generations 4 and islands 2 to validate the wiring, then the deeper default run once the artifact set looks right.

        Failure modes: pillars execute in order into one run directory, so a failure in a later pillar leaves the earlier artifacts on disk and the run id still points at a partial set worth inspecting rather than discarding. Delivery degrades when the render bridge is missing instead of failing the whole run.

        Usage: one-shot complete deliverables; prefer the individual pillar tools when a stage needs inspection or iteration, or when a run directory already exists.

        中文：一次跑完七支柱并产出全部交付物。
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
