"""FastAPI REST API & interactive bilingual Web Workbench UI for via54SciForge."""

from __future__ import annotations

import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from via54sciforge import __version__
from via54sciforge.core.config import SciForgeConfig
from via54sciforge.core.doctor import run_doctor
from via54sciforge.core.llm import LLMRouter
from via54sciforge.core.models import EvidencePackage, ExperimentSpec, ResearchQuestion
from via54sciforge.core.storage import WorkspaceStore
from via54sciforge.evolution.engine import EvolutionEngine
from via54sciforge.kb_bridge.graph_engine import HybridKnowledgeGraph
from via54sciforge.kb_bridge.local_kb import LocalKBFederation
from via54sciforge.literature.grader import compute_prisma_counts, grade_evidence_package
from via54sciforge.literature.researcher import synthesize_research
from via54sciforge.literature.sources import LiteratureRouter
from via54sciforge.orchestrator.pipeline import SciForgePipeline
from via54sciforge.simulation.runner import ExperimentManager


class LitSearchRequest(BaseModel):
    query: str
    max_results: int = 10
    sources: List[str] = []
    offline: bool = False


class SimulateRequest(BaseModel):
    topic: str
    template: str = "auto"
    seed: int = 42


class EvolveRequest(BaseModel):
    benchmark: str = "symbolic_discovery"
    generations: int = 6
    islands: int = 3
    seed: int = 42


class KBSearchRequest(BaseModel):
    query: str
    limit: int = 10


class PipelineRequest(BaseModel):
    topic: str
    offline: bool = False
    benchmark: str = "symbolic_discovery"
    generations: int = 6
    islands: int = 3
    theme: str = "academic_navy"
    report_type: str = "deep_research"


WORKBENCH_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>via54SciForge Workbench / 七柱自主科研全能工作台</title>
<link rel="icon" type="image/png" href="data:image/png;base64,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"/>
<style>
  :root { --bg: #070b14; --card: rgba(15, 23, 42, 0.88); --border: #23324d; --cyan: #00f0ff; --teal: #10b981; --text: #e2e8f0; --muted: #94a3b8; }
  * { box-sizing: border-box; }
  body { font-family: 'Microsoft YaHei', 'Segoe UI', system-ui, sans-serif; background: radial-gradient(circle at top right, #0f1f3a, var(--bg) 55%); color: var(--text); margin: 0; padding: 24px; min-height: 100vh; }
  .wrap { max-width: 1220px; margin: auto; }
  .header { background: linear-gradient(135deg, rgba(30,58,138,0.85), rgba(15,118,110,0.85)); border: 1px solid rgba(56,189,248,0.35); padding: 24px 28px; border-radius: 16px; margin-bottom: 20px; backdrop-filter: blur(12px); }
  .header h1 { margin: 0 0 6px 0; font-size: 24px; color: #fff; }
  .subtitle { color: #cbd5e1; font-size: 13.5px; line-height: 1.5; }
  .nav-links { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }
  .nav-links a { text-decoration: none; font-size: 12.5px; font-weight: 600; color: #e2e8f0; background: rgba(2,6,23,0.45); border: 1px solid rgba(148,163,184,0.35); padding: 6px 12px; border-radius: 8px; }
  .nav-links a:hover { border-color: var(--cyan); color: var(--cyan); }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; backdrop-filter: blur(10px); }
  .card h3 { margin: 0 0 6px 0; font-size: 15.5px; color: #38bdf8; }
  .card p { margin: 0 0 8px 0; font-size: 12px; color: var(--muted); }
  label { display: block; font-size: 11.5px; color: var(--muted); margin-top: 8px; }
  input, select, button { width: 100%; padding: 9px 11px; margin-top: 5px; border-radius: 8px; border: 1px solid #334155; background: #020617; color: #f8fafc; font-size: 13px; }
  button { background: linear-gradient(90deg, #0d9488, #0284c7); border: none; font-weight: 700; cursor: pointer; margin-top: 12px; }
  button.sec { background: #1e293b; border: 1px solid #475569; margin-top: 8px; }
  button:hover { opacity: 0.92; }
  .out-card { margin-top: 18px; }
  .out-hdr { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
  pre { background: #020617; border: 1px solid #334155; border-radius: 10px; padding: 14px; overflow: auto; max-height: 430px; font-size: 12.5px; color: #a7f3d0; margin: 0; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>via54SciForge · Autonomous Scientific Research Workbench / 七柱自主科研全能工作台</h1>
    <div class="subtitle">
      1. Multi-Source Literature &amp; Dual-Source Audit · 2. Active Synthesis &amp; Hypotheses · 3. AST Sandbox Simulation · 4. Multi-Island MAP-Elites Evolution · 5. Sovereign KB HippoRAG2 PPR · 6. Bilingual Paper &amp; Peer Review · 7. Interactive HTML / DOCX / 12-Slide PPTX
    </div>
    <div class="nav-links">
      <a href="docs" target="_blank">OpenAPI Swagger (/docs)</a>
      <a href="https://github.com/veawho/via54SciForge" target="_blank">GitHub: veawho/via54SciForge</a>
      <a href="https://via54.net/index/" target="_blank">via54Lab Portfolio (via54.net)</a>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h3>1. 7-Pillar Full Pipeline / 全七柱端到端流水线</h3>
      <p>Run literature → synthesis → simulation → evolution → KB linking → paper → HTML &amp; PPTX.</p>
      <label>Research Topic / 研究主题</label>
      <input id="topic" value="Graph-Augmented Multi-Agent Scientific Discovery"/>
      <label>Evolution Benchmark / 进化基准</label>
      <select id="bench">
        <option value="symbolic_discovery">symbolic_discovery</option>
        <option value="circle_packing">circle_packing</option>
        <option value="evidence_scoring">evidence_scoring</option>
      </select>
      <label>Literature Mode / 检索模式</label>
      <select id="offline">
        <option value="true">Offline Seed (Fast Demo)</option>
        <option value="false">Live Multi-Source APIs</option>
      </select>
      <button onclick="runPipeline()">Execute Full Pipeline / 启动全流程</button>
    </div>

    <div class="card">
      <h3>2. Literature Search / 多源文献检索与 GRADE</h3>
      <p>Concurrent OpenAlex, PubMed, arXiv, Semantic Scholar &amp; EuropePMC fusion.</p>
      <label>Query / 检索问题</label>
      <input id="litq" value="MAP-Elites evolutionary code discovery LLM"/>
      <label>Mode / 模式</label>
      <select id="lit_off">
        <option value="false">Live APIs (auto-fallback)</option>
        <option value="true">Offline Seed</option>
      </select>
      <button onclick="runLitSearch()">Search &amp; Grade / 文献检索评级</button>
    </div>

    <div class="card">
      <h3>3. Sandboxed Simulation / AST 沙箱科学模拟</h3>
      <p>Run controlled ablations with Welch t, Mann-Whitney, KM Log-Rank &amp; BH-FDR.</p>
      <label>Template / 仿真模板</label>
      <select id="sim_tmpl">
        <option value="clinical_rct_monte_carlo">clinical_rct_monte_carlo (RCT + KM)</option>
        <option value="ode_dynamical_system">ode_dynamical_system (SEIR ODE)</option>
        <option value="ml_ablation_benchmark">ml_ablation_benchmark (Ridge vs OLS)</option>
        <option value="network_diffusion_abm">network_diffusion_abm (Scale-Free ABM)</option>
      </select>
      <label>Seed / 随机种子</label>
      <input id="sim_seed" type="number" value="42"/>
      <button onclick="runSimulate()">Run Sandbox Simulation / 运行仿真实验</button>
    </div>

    <div class="card">
      <h3>4. Algorithm Evolution / 多岛算法进化</h3>
      <p>SQLite MAP-Elites grid + UCB1 operator bandit + Jaccard novelty filter.</p>
      <label>Benchmark / 算法基准</label>
      <select id="evo_bench">
        <option value="symbolic_discovery">symbolic_discovery</option>
        <option value="circle_packing">circle_packing</option>
        <option value="evidence_scoring">evidence_scoring</option>
      </select>
      <label>Generations / 进化代数</label>
      <input id="evo_gens" type="number" value="6" min="2" max="20"/>
      <button onclick="runEvolve()">Evolve Algorithm / 启动算法进化</button>
    </div>

    <div class="card">
      <h3>5. Doctor &amp; Sovereign KB / 诊断、主权库与历史</h3>
      <p>Inspect capability health, query Sovereign KB (if attached), or list completed runs.</p>
      <label>KB Query / 知识库检索词</label>
      <input id="kbq" value="Knowledge Graph"/>
      <button onclick="searchKB()">Search Sovereign KB / 检索主权库</button>
      <button class="sec" onclick="checkDoctor()">System Doctor / 系统能力自检</button>
      <button class="sec" onclick="listRuns()">List Recent Runs / 查看历史运行</button>
    </div>
  </div>

  <div class="card out-card">
    <div class="out-hdr">
      <h3 style="margin:0;">Live JSON Output / 实时结构化输出</h3>
      <span id="status" style="font-size:12px;color:#94a3b8;">Ready</span>
    </div>
    <pre id="out">Ready. Click any action card above or visit OpenAPI Swagger (/docs).</pre>
  </div>
</div>
<script>
async function callApi(url, method='GET', body=null) {
  const statusEl = document.getElementById('status');
  const outEl = document.getElementById('out');
  statusEl.textContent = 'Running ' + url + '...';
  outEl.textContent = 'Executing...';
  try {
    const opts = { method, headers: {'Content-Type': 'application/json'} };
    if (body) opts.body = JSON.stringify(body);
    const res = await fetch(url, opts);
    const data = await res.json();
    statusEl.textContent = 'HTTP ' + res.status;
    outEl.textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    statusEl.textContent = 'Error';
    outEl.textContent = String(err);
  }
}
function checkDoctor() { callApi('api/v1/doctor'); }
function listRuns() { callApi('api/v1/runs'); }
function searchKB() { callApi('api/v1/kb/search', 'POST', { query: document.getElementById('kbq').value, limit: 8 }); }
function runLitSearch() {
  callApi('api/v1/lit/search', 'POST', {
    query: document.getElementById('litq').value,
    max_results: 6,
    offline: document.getElementById('lit_off').value === 'true'
  });
}
function runSimulate() {
  callApi('api/v1/simulate', 'POST', {
    topic: document.getElementById('topic').value,
    template: document.getElementById('sim_tmpl').value,
    seed: parseInt(document.getElementById('sim_seed').value || '42', 10)
  });
}
function runEvolve() {
  callApi('api/v1/evolve', 'POST', {
    benchmark: document.getElementById('evo_bench').value,
    generations: parseInt(document.getElementById('evo_gens').value || '6', 10),
    islands: 3
  });
}
function runPipeline() {
  callApi('api/v1/pipeline/run', 'POST', {
    topic: document.getElementById('topic').value,
    benchmark: document.getElementById('bench').value,
    offline: document.getElementById('offline').value === 'true',
    generations: 6,
    islands: 3
  });
}
</script>
</body>
</html>"""


def create_app(config: Optional[SciForgeConfig] = None) -> FastAPI:
    cfg = config or SciForgeConfig.load()
    root_path = os.environ.get("VIA54_ROOT_PATH", "")
    app = FastAPI(title="via54SciForge API", version=__version__, root_path=root_path)

    @app.get("/", response_class=HTMLResponse)
    def workbench() -> str:
        return WORKBENCH_HTML

    @app.get("/api/v1/health")
    def health() -> dict:
        return {"status": "ok", "service": "via54SciForge", "version": __version__}

    @app.get("/api/v1/doctor")
    def doctor_endpoint() -> dict:
        return run_doctor(cfg, render_canary=False)

    @app.post("/api/v1/lit/search")
    async def api_lit_search(req: LitSearchRequest) -> dict:
        router = LiteratureRouter(cfg)
        q = ResearchQuestion(query=req.query, max_results=req.max_results, sources=req.sources)
        papers, used, raw_cnt = await router.search_async(q, offline=req.offline)
        grade = grade_evidence_package(papers)
        pkg = EvidencePackage(
            run_id=WorkspaceStore.new_run_id("lit"),
            question=q,
            papers=papers,
            prisma_counts=compute_prisma_counts(raw_cnt, papers),
            grade=grade,
            sources_used=used,
        )
        return pkg.model_dump()

    @app.post("/api/v1/research")
    async def api_research(req: LitSearchRequest) -> dict:
        router = LiteratureRouter(cfg)
        q = ResearchQuestion(query=req.query, max_results=req.max_results, sources=req.sources)
        papers, used, raw_cnt = await router.search_async(q, offline=req.offline)
        pkg = EvidencePackage(
            run_id=WorkspaceStore.new_run_id("res"),
            question=q,
            papers=papers,
            prisma_counts=compute_prisma_counts(raw_cnt, papers),
            grade=grade_evidence_package(papers),
            sources_used=used,
        )
        return synthesize_research(pkg, LLMRouter(cfg.llm)).model_dump()

    @app.post("/api/v1/simulate")
    def api_simulate(req: SimulateRequest) -> dict:
        store = WorkspaceStore(cfg.paths.runs_path, cfg.paths.state_db_path)
        rid = store.new_run_id("sim")
        rdir = store.prepare_run_dir(rid)
        mgr = ExperimentManager(timeout_s=cfg.simulation.sandbox_timeout_s, dpi=cfg.simulation.dpi)
        return mgr.run_experiment(rid, rdir / "simulation", ExperimentSpec(template=req.template, seed=req.seed), topic=req.topic).model_dump()

    @app.post("/api/v1/evolve")
    def api_evolve(req: EvolveRequest) -> dict:
        store = WorkspaceStore(cfg.paths.runs_path, cfg.paths.state_db_path)
        rid = store.new_run_id("evo")
        rdir = store.prepare_run_dir(rid)
        eng = EvolutionEngine(dpi=cfg.simulation.dpi)
        return eng.evolve(
            run_id=rid,
            evo_dir=rdir / "evolution",
            benchmark_name=req.benchmark,
            generations=req.generations,
            num_islands=req.islands,
            seed=req.seed,
            llm_router=LLMRouter(cfg.llm),
        ).model_dump()

    @app.get("/api/v1/kb/stats")
    def api_kb_stats() -> dict:
        return LocalKBFederation(cfg).inspect_kb_stats()

    @app.post("/api/v1/kb/search")
    def api_kb_search(req: KBSearchRequest) -> dict:
        hits = LocalKBFederation(cfg).search_fts(req.query, limit=req.limit)
        return {"query": req.query, "hits": [h.model_dump() for h in hits]}

    @app.post("/api/v1/kb/link")
    def api_kb_link(req: KBSearchRequest) -> dict:
        store = WorkspaceStore(cfg.paths.runs_path, cfg.paths.state_db_path)
        rid = store.new_run_id("kb")
        rdir = store.prepare_run_dir(rid)
        return HybridKnowledgeGraph(cfg).link_and_analyze(rid, req.query, rdir / "knowledge").model_dump()

    @app.post("/api/v1/pipeline/run")
    def api_pipeline_run(req: PipelineRequest) -> dict:
        pipe = SciForgePipeline(cfg)
        return pipe.run(
            topic=req.topic,
            offline=req.offline,
            benchmark=req.benchmark,
            generations=req.generations,
            islands=req.islands,
            ppt_theme=req.theme,
            report_type=req.report_type,
        ).model_dump()

    @app.get("/api/v1/runs")
    def api_list_runs() -> dict:
        store = WorkspaceStore(cfg.paths.runs_path, cfg.paths.state_db_path)
        return {"runs": store.list_runs(limit=30)}

    @app.get("/api/v1/runs/{run_id}")
    def api_get_run(run_id: str) -> dict:
        store = WorkspaceStore(cfg.paths.runs_path, cfg.paths.state_db_path)
        row = store.get_run(run_id)
        if not row:
            raise HTTPException(status_code=404, detail="Run not found")
        return row

    return app
