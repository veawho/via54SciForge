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


WORKBENCH_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<script>
(function(){
  try {
    var p = new URLSearchParams(window.location.search);
    var t = p.get('theme') || localStorage.getItem('via54_theme') || 'light';
    if (t !== 'dark' && t !== 'light') t = 'light';
    document.documentElement.setAttribute('data-theme', t);
    var l = p.get('lang') || localStorage.getItem('via54_lang') || 'zh';
    if (l !== 'en' && l !== 'zh') l = 'zh';
    document.documentElement.lang = (l === 'zh') ? 'zh-CN' : 'en';
  } catch (e) {
    document.documentElement.setAttribute('data-theme', 'light');
  }
})();
</script>
<title>via54SciForge Workbench / 七柱自主科研全能工作台</title>
<link rel="icon" type="image/png" href="data:image/png;base64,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"/>
<style>
/* ============================================================================
 * via54Lab OS v6.0 — Marvis × macOS Sequoia × iOS 18 Liquid Glass HIG
 * Theme Persistence: [data-theme="light"|"dark"] via localStorage['via54_theme']
 * ============================================================================ */
:root,
[data-theme="light"] {
  color-scheme: light;
  --v54-bg: #F5F6F8;
  --v54-card: #FFFFFF;
  --v54-card-translucent: rgba(255, 255, 255, 0.86);
  --v54-subtle: #EEF0F4;
  --v54-subtle-alpha: rgba(15, 15, 15, 0.035);
  --v54-subtle-hover: rgba(15, 15, 15, 0.06);
  --v54-glass: rgba(255, 255, 255, 0.76);
  --v54-glass-elevated: rgba(255, 255, 255, 0.84);
  --v54-glass-blur: blur(24px) saturate(180%);
  --v54-glass-border: rgba(0, 0, 0, 0.07);
  --v54-specular-top: inset 0 1px 0 rgba(255, 255, 255, 0.90);
  --v54-border: rgba(0, 0, 0, 0.07);
  --v54-border-strong: rgba(0, 0, 0, 0.12);
  --v54-text: #111318;
  --v54-text-secondary: #4B5565;
  --v54-text-muted: #7A8496;
  --v54-accent: #0866FF;
  --v54-accent-hover: #0052D9;
  --v54-accent-secondary: #0EA5E9;
  --v54-accent-soft: rgba(8, 102, 255, 0.10);
  --v54-accent-border: rgba(8, 102, 255, 0.24);
  --v54-pill-ink: #111318;
  --v54-pill-ink-hover: #262A34;
  --v54-pill-ink-text: #FFFFFF;
  --v54-green: #34C759;
  --v54-green-soft: rgba(52, 199, 89, 0.13);
  --v54-green-ink: #167934;
  --v54-amber: #FF9500;
  --v54-amber-soft: rgba(255, 149, 0, 0.14);
  --v54-amber-ink: #9A5500;
  --v54-red: #FF3B30;
  --v54-red-soft: rgba(255, 59, 48, 0.12);
  --v54-red-ink: #B42318;
  --v54-purple: #AF52DE;
  --v54-purple-soft: rgba(175, 82, 222, 0.12);
  --v54-purple-ink: #7D2BA8;
  --v54-shadow-xs: 0 1px 3px rgba(0, 0, 0, 0.03);
  --v54-shadow-sm: 0 2px 8px rgba(0, 0, 0, 0.04);
  --v54-shadow-md: 0 12px 32px rgba(0, 0, 0, 0.06);
  --v54-shadow-glass: 0 8px 28px rgba(0, 0, 0, 0.06), 0 2px 6px rgba(0, 0, 0, 0.03);
  --v54-seg-bg: rgba(15, 15, 15, 0.055);
  --v54-seg-thumb: #FFFFFF;
  --v54-seg-shadow: 0 1px 3px rgba(0, 0, 0, 0.09), 0 1px 1px rgba(0, 0, 0, 0.04);
  --v54-term-bg: #16181D;
  --v54-term-bar: #1F2229;
  --v54-term-border: rgba(255, 255, 255, 0.08);
  --v54-term-text: #EAECEF;
  --v54-term-muted: #8E97A8;
  --v54-term-accent: #6CE48A;
  --v54-input-bg: #F8F9FB;
  --v54-font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", "PingFang SC", "Hiragino Sans GB", "Segoe UI", sans-serif;
  --v54-font-mono: "SF Mono", "JetBrains Mono", "Cascadia Code", ui-monospace, monospace;
  --v54-text-xs: 0.75rem;
  --v54-text-sm: 0.8125rem;
  --v54-text-base: 0.9375rem;
  --v54-text-md: 1.0625rem;
  --v54-text-lg: 1.25rem;
  --v54-text-xl: 1.5rem;
  --v54-space-1: 4px;
  --v54-space-2: 8px;
  --v54-space-3: 12px;
  --v54-space-4: 16px;
  --v54-space-5: 20px;
  --v54-space-6: 24px;
  --v54-radius-shell: 24px;
  --v54-radius-card-lg: 20px;
  --v54-radius-card: 16px;
  --v54-radius-control: 12px;
  --v54-radius-input: 10px;
  --v54-radius-pill: 9999px;
  --v54-navbar-height: 60px;
  --v54-navbar-brand-height: 28px;
  --v54-sidebar-width: 264px;
  --v54-inspector-width: 300px;
  --v54-touch-min: 44px;
  --v54-ease-apple: cubic-bezier(0.25, 0.1, 0.25, 1);
  --v54-ease-spring: cubic-bezier(0.22, 1.18, 0.36, 1);
  --v54-dur-fast: 150ms;
  --v54-dur-std: 240ms;
  --v54-focus-ring: 0 0 0 3px rgba(8, 102, 255, 0.28);
}

[data-theme="dark"] {
  color-scheme: dark;
  --v54-bg: #111215;
  --v54-card: #1D1E22;
  --v54-card-translucent: rgba(38, 39, 44, 0.82);
  --v54-subtle: #25272D;
  --v54-subtle-alpha: rgba(255, 255, 255, 0.05);
  --v54-subtle-hover: rgba(255, 255, 255, 0.085);
  --v54-glass: rgba(28, 29, 34, 0.76);
  --v54-glass-elevated: rgba(36, 37, 43, 0.84);
  --v54-glass-border: rgba(255, 255, 255, 0.09);
  --v54-specular-top: inset 0 1px 0 rgba(255, 255, 255, 0.07);
  --v54-border: rgba(255, 255, 255, 0.08);
  --v54-border-strong: rgba(255, 255, 255, 0.14);
  --v54-text: #F5F7FA;
  --v54-text-secondary: #A8B0BE;
  --v54-text-muted: #768092;
  --v54-accent: #0A84FF;
  --v54-accent-hover: #409CFF;
  --v54-accent-secondary: #38BDF8;
  --v54-accent-soft: rgba(10, 132, 255, 0.16);
  --v54-accent-border: rgba(10, 132, 255, 0.34);
  --v54-pill-ink: #F5F7FA;
  --v54-pill-ink-hover: #FFFFFF;
  --v54-pill-ink-text: #111215;
  --v54-green: #30D158;
  --v54-green-soft: rgba(48, 209, 88, 0.16);
  --v54-green-ink: #6CE48A;
  --v54-amber: #FF9F0A;
  --v54-amber-soft: rgba(255, 159, 10, 0.17);
  --v54-amber-ink: #FFC057;
  --v54-red: #FF453A;
  --v54-red-soft: rgba(255, 69, 58, 0.16);
  --v54-red-ink: #FF827A;
  --v54-purple: #BF5AF2;
  --v54-purple-soft: rgba(191, 90, 242, 0.16);
  --v54-purple-ink: #DA98FB;
  --v54-shadow-xs: 0 1px 4px rgba(0, 0, 0, 0.24);
  --v54-shadow-sm: 0 2px 10px rgba(0, 0, 0, 0.30);
  --v54-shadow-md: 0 12px 34px rgba(0, 0, 0, 0.44);
  --v54-shadow-glass: 0 12px 36px rgba(0, 0, 0, 0.45), 0 0 0 1px rgba(255, 255, 255, 0.04);
  --v54-seg-bg: rgba(255, 255, 255, 0.07);
  --v54-seg-thumb: #2C2E35;
  --v54-seg-shadow: 0 2px 6px rgba(0, 0, 0, 0.36);
  --v54-term-bg: #15161A;
  --v54-term-bar: #1D1F25;
  --v54-term-border: rgba(255, 255, 255, 0.08);
  --v54-term-text: #F5F7FA;
  --v54-term-muted: #768092;
  --v54-term-accent: #6CE48A;
  --v54-input-bg: #141519;
  --v54-focus-ring: 0 0 0 3px rgba(10, 132, 255, 0.36);
}

*, *::before, *::after { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; text-rendering: optimizeLegibility; scroll-behavior: smooth; overflow-x: clip; max-width: 100%; }
body {
  margin: 0;
  overflow-x: clip;
  max-width: 100%;
  font-family: var(--v54-font-sans);
  font-size: var(--v54-text-base);
  line-height: 1.55;
  color: var(--v54-text);
  background-color: var(--v54-bg);
  background-image:
    radial-gradient(circle at 12% 0%, var(--v54-accent-soft) 0%, transparent 42%),
    radial-gradient(circle at 88% 8%, var(--v54-purple-soft) 0%, transparent 36%);
  background-attachment: fixed;
  min-height: 100dvh;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  transition: background-color var(--v54-dur-std) var(--v54-ease-apple), color var(--v54-dur-std) var(--v54-ease-apple);
}

code, pre, kbd, .v54-mono { font-family: var(--v54-font-mono); }
.v54-tabular { font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1; }
:where(a, button, input, select, textarea, [tabindex]):focus-visible { outline: none; box-shadow: var(--v54-focus-ring); }

/* v5.0 A1 Theme Lockup Contract */
.logo-light { display: inline-flex; align-items: center; }
.logo-dark { display: none !important; align-items: center; }
[data-theme="dark"] .logo-light { display: none !important; }
[data-theme="dark"] .logo-dark { display: inline-flex !important; }

@media (prefers-reduced-transparency: reduce) {
  :root, [data-theme="light"] {
    --v54-glass: #FFFFFF; --v54-glass-elevated: #FFFFFF; --v54-card-translucent: #FFFFFF; --v54-glass-blur: none;
  }
  [data-theme="dark"] {
    --v54-glass: #1D1E22; --v54-glass-elevated: #25272D; --v54-card-translucent: #1D1E22; --v54-glass-blur: none;
  }
  .v54-nav-inner, .v54-sidebar, .v54-mobile-nav, .v54-mobile-drawer, .v54-card-glass {
    backdrop-filter: none !important; -webkit-backdrop-filter: none !important;
  }
}

@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto !important; }
  *, *::before, *::after {
    animation-duration: 0.01ms !important; transition-duration: 0.01ms !important; scroll-behavior: auto !important;
  }
  .v54-card:hover, .v54-btn:hover { transform: none !important; }
}

/* Sticky Liquid Glass Top Navbar */
.v54-navbar {
  position: sticky; top: 0; z-index: 80;
  padding: var(--v54-space-3) clamp(12px, 2.2vw, 20px) 0;
  pointer-events: none;
}
.v54-nav-inner {
  pointer-events: auto;
  max-width: 1560px;
  min-height: var(--v54-navbar-height);
  margin-inline: auto;
  padding: var(--v54-space-2) var(--v54-space-4);
  display: flex; align-items: center; justify-content: space-between; gap: var(--v54-space-3);
  border-radius: var(--v54-radius-pill);
  background: var(--v54-glass);
  backdrop-filter: var(--v54-glass-blur); -webkit-backdrop-filter: var(--v54-glass-blur);
  border: 1px solid var(--v54-glass-border);
  box-shadow: var(--v54-shadow-glass), var(--v54-specular-top);
}
.v54-nav-brand {
  display: inline-flex; align-items: center; gap: 10px; flex-shrink: 0;
  text-decoration: none; color: var(--v54-text); white-space: nowrap;
}
.v54-nav-brand img { height: var(--v54-navbar-brand-height); width: auto; display: block; object-fit: contain; }
.v54-nav-links {
  display: flex; align-items: center; gap: var(--v54-space-1);
  overflow-x: auto; scrollbar-width: none;
}
.v54-nav-links::-webkit-scrollbar { display: none; }
.v54-nav-pill {
  display: inline-flex; align-items: center; justify-content: center; gap: 6px;
  padding: 7px 14px; border-radius: var(--v54-radius-pill);
  font-size: var(--v54-text-sm); font-weight: 500;
  color: var(--v54-text-secondary); text-decoration: none; white-space: nowrap;
  border: 1px solid transparent; background: transparent; cursor: pointer;
  transition: background-color var(--v54-dur-fast) var(--v54-ease-apple), color var(--v54-dur-fast) var(--v54-ease-apple);
}
.v54-nav-pill:hover { background: var(--v54-subtle-alpha); color: var(--v54-text); }
.v54-nav-pill.is-active { background: var(--v54-pill-ink); color: var(--v54-pill-ink-text); font-weight: 600; }
.v54-nav-actions { display: flex; align-items: center; gap: var(--v54-space-2); flex-shrink: 0; }

/* Apple Segmented Control */
.v54-seg {
  display: inline-flex; align-items: center; padding: 3px; gap: 2px;
  border-radius: var(--v54-radius-pill);
  background: var(--v54-seg-bg); border: 1px solid var(--v54-border);
}
.v54-seg-btn {
  display: inline-flex; align-items: center; justify-content: center; gap: 5px;
  min-height: 28px; padding: 4px 11px; border: 0; border-radius: var(--v54-radius-pill);
  background: transparent; color: var(--v54-text-secondary);
  font-family: inherit; font-size: var(--v54-text-xs); font-weight: 600; line-height: 1;
  cursor: pointer; white-space: nowrap;
  transition: background-color var(--v54-dur-fast) var(--v54-ease-apple), color var(--v54-dur-fast) var(--v54-ease-apple), box-shadow var(--v54-dur-fast) var(--v54-ease-apple);
}
.v54-seg-btn:hover { color: var(--v54-text); }
.v54-seg-btn.is-active, .v54-seg-btn[aria-pressed="true"] {
  background: var(--v54-seg-thumb); color: var(--v54-text); box-shadow: var(--v54-seg-shadow);
}

/* Mobile Nav Toggle, Drawer & Bottom Tab Bar */
.v54-nav-toggle {
  display: none; align-items: center; justify-content: center;
  width: var(--v54-touch-min); height: var(--v54-touch-min);
  border-radius: var(--v54-radius-pill); border: 1px solid var(--v54-border);
  background: var(--v54-subtle); color: var(--v54-text); cursor: pointer;
}
.v54-mobile-drawer {
  display: none; position: fixed;
  inset: calc(var(--v54-navbar-height) + 20px) 14px auto 14px; z-index: 85;
  padding: var(--v54-space-4); border-radius: var(--v54-radius-shell);
  background: var(--v54-glass-elevated);
  backdrop-filter: var(--v54-glass-blur); -webkit-backdrop-filter: var(--v54-glass-blur);
  border: 1px solid var(--v54-glass-border);
  box-shadow: var(--v54-shadow-md), var(--v54-specular-top);
  flex-direction: column; gap: var(--v54-space-2);
}
.v54-mobile-drawer.is-open { display: flex; }
.v54-mobile-drawer .v54-nav-pill {
  min-height: var(--v54-touch-min); justify-content: flex-start;
  padding-inline: var(--v54-space-4); border-radius: var(--v54-radius-control);
}
.v54-mobile-nav {
  display: none; position: fixed;
  inset: auto 12px calc(12px + env(safe-area-inset-bottom, 0px)) 12px; z-index: 80;
  padding: 6px; border-radius: var(--v54-radius-shell);
  background: var(--v54-glass-elevated);
  backdrop-filter: var(--v54-glass-blur); -webkit-backdrop-filter: var(--v54-glass-blur);
  border: 1px solid var(--v54-glass-border);
  box-shadow: var(--v54-shadow-md), var(--v54-specular-top);
  justify-content: space-around; align-items: center; gap: 4px;
}
.v54-mobile-nav-item {
  flex: 1 1 0; min-width: var(--v54-touch-min); min-height: var(--v54-touch-min);
  display: inline-flex; flex-direction: column; align-items: center; justify-content: center;
  gap: 2px; padding: 6px 6px; border-radius: 18px;
  font-size: 11px; font-weight: 600; color: var(--v54-text-secondary);
  text-decoration: none; border: 0; background: transparent; cursor: pointer;
}
.v54-mobile-nav-item.is-active { background: var(--v54-accent-soft); color: var(--v54-accent); }

@media (max-width: 960px) {
  .v54-nav-links { display: none; }
  .v54-nav-toggle { display: inline-flex; }
}
@media (max-width: 860px) {
  .v54-mobile-nav { display: flex; }
}
@media (max-width: 640px) {
  .v54-navbar { padding: 8px 10px 0; }
  .v54-nav-inner { padding: 6px 10px; gap: 6px; min-height: 52px; }
  .v54-nav-brand { gap: 6px; min-width: 0; }
  .v54-nav-brand img { height: 22px; }
  .v54-nav-brand .v54-pill { display: none; }
  .v54-nav-actions { gap: 5px; }
  .v54-nav-actions .v54-seg-btn { min-height: 36px; padding: 4px 8px; }
  .v54-nav-actions .v54-theme-label { display: none; }
  .v54-nav-toggle { width: 38px; height: 38px; min-height: 38px; }
  .v54-mobile-nav { inset: auto 8px calc(8px + env(safe-area-inset-bottom, 0px)) 8px; padding: 5px; gap: 2px; max-width: calc(100vw - 16px); }
  .v54-mobile-nav-item { min-width: 0; padding: 6px 2px; font-size: 10.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
}

/* Marvis 3-Column Workbench Shell */
.v54-app-shell {
  display: grid;
  grid-template-columns: var(--v54-sidebar-width) minmax(0, 1fr) var(--v54-inspector-width);
  gap: var(--v54-space-4);
  min-height: calc(100dvh - var(--v54-navbar-height) - 24px);
  padding: var(--v54-space-4) clamp(12px, 2.2vw, 20px) var(--v54-space-6);
  max-width: 1560px;
  margin-inline: auto;
}
.v54-sidebar {
  display: flex; flex-direction: column; gap: var(--v54-space-4);
  padding: var(--v54-space-4);
  border-radius: var(--v54-radius-shell);
  background: var(--v54-card-translucent);
  backdrop-filter: blur(18px) saturate(160%); -webkit-backdrop-filter: blur(18px) saturate(160%);
  border: 1px solid var(--v54-border);
  box-shadow: var(--v54-shadow-sm), var(--v54-specular-top);
  align-self: start; position: sticky;
  top: calc(var(--v54-navbar-height) + var(--v54-space-5));
  max-height: calc(100dvh - var(--v54-navbar-height) - 40px);
  overflow-y: auto;
}
.v54-sidebar-group { display: flex; flex-direction: column; gap: 4px; }
.v54-sidebar-label {
  padding: 4px 10px; font-size: 11px; font-weight: 700;
  letter-spacing: 0.06em; text-transform: uppercase; color: var(--v54-text-muted);
}
.v54-sidebar-item {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 9px 12px; border-radius: var(--v54-radius-control);
  font-size: var(--v54-text-sm); font-weight: 500;
  color: var(--v54-text-secondary); border: 1px solid transparent;
  background: transparent; cursor: pointer; text-align: left; width: 100%; font-family: inherit;
  transition: background-color var(--v54-dur-fast) var(--v54-ease-apple), color var(--v54-dur-fast) var(--v54-ease-apple), border-color var(--v54-dur-fast) var(--v54-ease-apple);
}
.v54-sidebar-item:hover { background: var(--v54-subtle-alpha); color: var(--v54-text); }
.v54-sidebar-item.is-active {
  background: var(--v54-card); color: var(--v54-text); font-weight: 600;
  border-color: var(--v54-border-strong); box-shadow: var(--v54-shadow-xs);
}
.v54-sidebar-item-left { display: inline-flex; align-items: center; gap: 9px; min-width: 0; }
.v54-sidebar-item-title { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.v54-pillar-code {
  flex-shrink: 0; font-family: var(--v54-font-mono); font-size: 10.5px; font-weight: 700;
  padding: 2px 6px; border-radius: 6px;
  background: var(--v54-subtle); color: var(--v54-text-muted); border: 1px solid var(--v54-border);
}
.v54-sidebar-item.is-active .v54-pillar-code {
  background: var(--v54-accent-soft); color: var(--v54-accent); border-color: var(--v54-accent-border);
}

.v54-workspace {
  min-width: 0; display: flex; flex-direction: column; gap: var(--v54-space-4);
  padding: var(--v54-space-5);
  border-radius: var(--v54-radius-shell);
  background: var(--v54-card); border: 1px solid var(--v54-border); box-shadow: var(--v54-shadow-sm);
}
.v54-workspace-header {
  display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap;
  gap: var(--v54-space-3); padding-bottom: var(--v54-space-4); border-bottom: 1px solid var(--v54-border);
}
.v54-hero-brand { display: flex; align-items: center; gap: 14px; min-width: 0; }
.header-icon {
  width: 52px; height: 52px; border-radius: 14px; flex-shrink: 0;
  border: 1px solid var(--v54-border); box-shadow: var(--v54-shadow-xs);
}
.v54-hero-brand h1 {
  margin: 0 0 4px 0; font-size: clamp(18px, 2vw, 22px);
  font-weight: 700; letter-spacing: -0.02em; color: var(--v54-text); line-height: 1.25;
}
.subtitle { color: var(--v54-text-secondary); font-size: var(--v54-text-xs); line-height: 1.5; }

.v54-inspector {
  display: flex; flex-direction: column; gap: var(--v54-space-4);
  padding: var(--v54-space-4); border-radius: var(--v54-radius-shell);
  background: var(--v54-subtle); border: 1px solid var(--v54-border);
  align-self: start; position: sticky;
  top: calc(var(--v54-navbar-height) + var(--v54-space-5));
}

@media (max-width: 1220px) {
  .v54-app-shell { grid-template-columns: 236px minmax(0, 1fr); }
  .v54-inspector { grid-column: 1 / -1; position: static; }
}
@media (max-width: 860px) {
  .v54-app-shell { grid-template-columns: minmax(0, 1fr); padding: var(--v54-space-3); padding-bottom: 88px; }
  .v54-sidebar { position: static; max-height: none; }
  .v54-workspace { padding: var(--v54-space-4); }
}

/* KPI Strip */
.v54-kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: var(--v54-space-3); }
.v54-kpi-cell {
  display: flex; flex-direction: column; gap: 4px;
  padding: 12px 14px; border-radius: var(--v54-radius-card);
  background: var(--v54-subtle); border: 1px solid var(--v54-border);
}
.v54-kpi-label { font-size: 11px; font-weight: 600; color: var(--v54-text-muted); text-transform: uppercase; letter-spacing: 0.04em; }
.v54-kpi-value { font-size: 1.1875rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.2; color: var(--v54-text); }
.v54-kpi-delta { font-size: 11.5px; font-weight: 600; color: var(--v54-text-secondary); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.v54-kpi-delta.is-up { color: var(--v54-green-ink); }
.v54-kpi-delta.is-down { color: var(--v54-red-ink); }

/* Cards & Form Controls */
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: var(--v54-space-4); }
.v54-card {
  position: relative; display: flex; flex-direction: column; gap: 10px;
  padding: var(--v54-space-5); border-radius: var(--v54-radius-card);
  background: var(--v54-card); border: 1px solid var(--v54-border);
  box-shadow: var(--v54-shadow-xs);
  transition: transform var(--v54-dur-std) var(--v54-ease-spring), box-shadow var(--v54-dur-std) var(--v54-ease-apple), border-color var(--v54-dur-fast) var(--v54-ease-apple);
}
.v54-card:hover { transform: translateY(-2px); box-shadow: var(--v54-shadow-md); border-color: var(--v54-border-strong); }
.v54-card.is-highlighted {
  border-color: var(--v54-accent);
  box-shadow: 0 0 0 2px var(--v54-accent-soft), var(--v54-shadow-md);
}
.v54-card.is-dimmed { opacity: 0.45; }
.v54-card.is-hidden-focus { display: none; }
.v54-card-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.v54-card h3 { margin: 0; font-size: var(--v54-text-md); font-weight: 650; letter-spacing: -0.015em; color: var(--v54-text); }
.v54-card p { margin: 0; font-size: var(--v54-text-xs); color: var(--v54-text-secondary); line-height: 1.5; }
.v54-field { display: flex; flex-direction: column; gap: 4px; }
label { display: block; font-size: 11.5px; font-weight: 600; color: var(--v54-text-secondary); }
input, select {
  width: 100%; padding: 9px 12px; border-radius: var(--v54-radius-input);
  border: 1px solid var(--v54-border-strong); background: var(--v54-input-bg);
  color: var(--v54-text); font-family: inherit; font-size: var(--v54-text-sm);
  transition: border-color var(--v54-dur-fast) var(--v54-ease-apple), background-color var(--v54-dur-fast) var(--v54-ease-apple);
}
input:hover, select:hover { border-color: var(--v54-accent-border); }
input:focus, select:focus { outline: none; border-color: var(--v54-accent); box-shadow: var(--v54-focus-ring); }

/* Apple HIG Pills & Buttons */
.v54-pill {
  display: inline-flex; align-items: center; gap: 5px; padding: 3px 10px;
  border-radius: var(--v54-radius-pill); font-size: 11.5px; font-weight: 600; line-height: 1.3; white-space: nowrap;
  background: var(--v54-subtle); color: var(--v54-text-secondary); border: 1px solid var(--v54-border);
}
.v54-pill-accent { background: var(--v54-accent-soft); color: var(--v54-accent); border-color: var(--v54-accent-border); }
.v54-pill-green { background: var(--v54-green-soft); color: var(--v54-green-ink); border-color: transparent; }
.v54-pill-amber { background: var(--v54-amber-soft); color: var(--v54-amber-ink); border-color: transparent; }
.v54-pill-red { background: var(--v54-red-soft); color: var(--v54-red-ink); border-color: transparent; }
.v54-pill-purple { background: var(--v54-purple-soft); color: var(--v54-purple-ink); border-color: transparent; }

.v54-btn {
  display: inline-flex; align-items: center; justify-content: center; gap: 7px;
  width: 100%; min-height: 38px; padding: 9px 14px;
  border-radius: var(--v54-radius-control); border: 1px solid var(--v54-border-strong);
  background: var(--v54-subtle); color: var(--v54-text);
  font-family: inherit; font-size: var(--v54-text-sm); font-weight: 600; line-height: 1.2;
  cursor: pointer; white-space: nowrap; text-decoration: none;
  transition: transform var(--v54-dur-fast) var(--v54-ease-spring), background-color var(--v54-dur-fast) var(--v54-ease-apple), border-color var(--v54-dur-fast) var(--v54-ease-apple);
}
.v54-btn:hover { background: var(--v54-subtle-hover); transform: translateY(-1px); }
.v54-btn:active { transform: scale(0.985); }
.v54-btn-primary {
  background: var(--v54-accent); border-color: transparent; color: #FFFFFF;
  box-shadow: 0 4px 12px rgba(8, 102, 255, 0.22);
}
.v54-btn-primary:hover { background: var(--v54-accent-hover); color: #FFFFFF; }
.v54-btn-ink { background: var(--v54-pill-ink); border-color: transparent; color: var(--v54-pill-ink-text); }
.v54-btn-ink:hover { background: var(--v54-pill-ink-hover); color: var(--v54-pill-ink-text); }
.v54-btn-inline { width: auto; min-height: 32px; padding: 6px 12px; font-size: 12px; border-radius: var(--v54-radius-pill); }
.v54-btn-row { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.v54-card-actions { margin-top: auto; padding-top: 6px; display: flex; flex-direction: column; gap: 8px; }

/* macOS Traffic-Light Terminal */
.v54-terminal {
  overflow: hidden; border-radius: var(--v54-radius-card);
  background: var(--v54-term-bg); border: 1px solid var(--v54-term-border);
  box-shadow: var(--v54-shadow-md); color: var(--v54-term-text);
}
.v54-terminal-bar {
  display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: var(--v54-space-3);
  padding: 10px var(--v54-space-4); background: var(--v54-term-bar); border-bottom: 1px solid var(--v54-term-border);
}
.v54-terminal-left { display: flex; align-items: center; gap: 12px; min-width: 0; }
.v54-traffic-lights { display: inline-flex; align-items: center; gap: 7px; flex-shrink: 0; }
.v54-traffic-dot { width: 12px; height: 12px; border-radius: 50%; display: inline-block; }
.v54-traffic-dot--red { background: #FF5F56; }
.v54-traffic-dot--amber { background: #FFBD2E; }
.v54-traffic-dot--green { background: #27C93F; }
.v54-terminal-title {
  font-family: var(--v54-font-mono); font-size: 12px; font-weight: 600; color: var(--v54-term-muted);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.v54-terminal-right { display: flex; align-items: center; gap: 8px; }
.v54-terminal-body {
  margin: 0; padding: var(--v54-space-4);
  font-family: var(--v54-font-mono); font-size: 12.5px; line-height: 1.6;
  overflow: auto; max-height: 440px; color: var(--v54-term-accent);
  white-space: pre-wrap; word-break: break-word;
}

/* Inspector Panels */
.v54-insp-card {
  display: flex; flex-direction: column; gap: 10px;
  padding: var(--v54-space-4); border-radius: var(--v54-radius-card);
  background: var(--v54-card); border: 1px solid var(--v54-border); box-shadow: var(--v54-shadow-xs);
}
.v54-insp-title {
  margin: 0; font-size: var(--v54-text-xs); font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.05em; color: var(--v54-text-muted);
}
.v54-ep-list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 6px; }
.v54-ep-item {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 6px 8px; border-radius: 8px; background: var(--v54-subtle);
  font-family: var(--v54-font-mono); font-size: 11px; color: var(--v54-text-secondary);
}
.v54-log-list { display: flex; flex-direction: column; gap: 6px; max-height: 220px; overflow-y: auto; }
.v54-log-row {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 6px 9px; border-radius: 8px; background: var(--v54-subtle);
  font-size: 11px; font-family: var(--v54-font-mono);
}

/* Mobile 44x44px Touch Target Enforcement */
@media (max-width: 768px), (pointer: coarse) {
  .v54-btn,
  .v54-nav-pill,
  .v54-seg-btn,
  .v54-sidebar-item,
  .v54-nav-toggle,
  .v54-mobile-nav-item,
  input,
  select,
  button {
    min-height: var(--v54-touch-min);
  }
  .v54-btn-row { grid-template-columns: minmax(0, 1fr); }
}
</style>
</head>
<body>
<header class="v54-navbar">
  <div class="v54-nav-inner">
    <a class="v54-nav-brand" href="./" aria-label="via54SciForge Workbench">
      <span class="logo-light"><img src="data:image/png;base64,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" alt="via54Lab"/></span>
      <span class="logo-dark"><img src="data:image/png;base64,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" alt="via54Lab"/></span>
      <span class="v54-pill v54-pill-accent">via54SciForge · 7 Pillars</span>
    </a>

    <nav class="v54-nav-links" aria-label="Primary Navigation">
      <a class="v54-nav-pill is-active" href="./" aria-current="page">Workbench</a>
      <a class="v54-nav-pill" href="docs" target="_blank" rel="noopener noreferrer">OpenAPI /docs</a>
      <a class="v54-nav-pill" href="https://github.com/veawho/via54SciForge" target="_blank" rel="noopener noreferrer">GitHub</a>
      <a class="v54-nav-pill" href="https://via54.net/index/" target="_blank" rel="noopener noreferrer">via54.net Portfolio</a>
    </nav>

    <div class="v54-nav-actions">
      <div class="v54-seg" role="group" aria-label="Language">
        <button type="button" id="lang-btn-zh" class="v54-seg-btn is-active" aria-pressed="true" onclick="setLang('zh')">中文</button>
        <button type="button" id="lang-btn-en" class="v54-seg-btn" aria-pressed="false" onclick="setLang('en')">EN</button>
      </div>

      <div class="v54-seg" role="group" aria-label="Theme">
        <button type="button" id="theme-btn-light" class="v54-seg-btn is-active" aria-pressed="true" aria-label="Light" onclick="setTheme('light')">☀ <span class="v54-theme-label">Light</span></button>
        <button type="button" id="theme-btn-dark" class="v54-seg-btn" aria-pressed="false" aria-label="Dark" onclick="setTheme('dark')">☾ <span class="v54-theme-label">Dark</span></button>
      </div>

      <button type="button" id="v54NavToggle" class="v54-nav-toggle" aria-expanded="false" aria-controls="v54MobileDrawer" aria-label="Menu" onclick="toggleMobileDrawer()">☰</button>
    </div>
  </div>
</header>

<div id="v54MobileDrawer" class="v54-mobile-drawer" role="dialog" aria-label="Mobile Navigation">
  <a class="v54-nav-pill is-active" href="./" onclick="toggleMobileDrawer(false)">Workbench / 工作台</a>
  <a class="v54-nav-pill" href="docs" target="_blank" rel="noopener noreferrer">OpenAPI /docs</a>
  <a class="v54-nav-pill" href="https://github.com/veawho/via54SciForge" target="_blank" rel="noopener noreferrer">GitHub Repository</a>
  <a class="v54-nav-pill" href="https://via54.net/index/" target="_blank" rel="noopener noreferrer">via54.net Portfolio</a>
</div>

<div class="v54-app-shell">
  <!-- Marvis Translucent 7-Pillar Sidebar Rail -->
  <aside class="v54-sidebar" aria-label="7-Pillar Navigation Rail">
    <div class="v54-sidebar-group">
      <div class="v54-sidebar-label" data-zh="工作台概览" data-en="Workbench">工作台概览</div>
      <button type="button" class="v54-sidebar-item is-active" data-pillar="all" onclick="selectPillar('all')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">ALL</span><span class="v54-sidebar-item-title" data-zh="全七柱工作台" data-en="All 7 Pillars">全七柱工作台</span></span>
      </button>
      <button type="button" class="v54-sidebar-item" data-pillar="pipeline" onclick="selectPillar('pipeline')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">E2E</span><span class="v54-sidebar-item-title" data-zh="端到端全流水线" data-en="Full E2E Pipeline">端到端全流水线</span></span>
      </button>
    </div>

    <div class="v54-sidebar-group">
      <div class="v54-sidebar-label" data-zh="七大自主科研支柱" data-en="7 Autonomous Pillars">七大自主科研支柱</div>
      <button type="button" class="v54-sidebar-item" data-pillar="p1" onclick="selectPillar('p1')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">P1</span><span class="v54-sidebar-item-title" data-zh="多源文献与审计" data-en="Literature & Audit">多源文献与审计</span></span>
      </button>
      <button type="button" class="v54-sidebar-item" data-pillar="p2" onclick="selectPillar('p2')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">P2</span><span class="v54-sidebar-item-title" data-zh="主动研判与假说" data-en="Active Synthesis">主动研判与假说</span></span>
      </button>
      <button type="button" class="v54-sidebar-item" data-pillar="p3" onclick="selectPillar('p3')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">P3</span><span class="v54-sidebar-item-title" data-zh="AST 沙箱模拟" data-en="AST Sandbox Sim">AST 沙箱模拟</span></span>
      </button>
      <button type="button" class="v54-sidebar-item" data-pillar="p4" onclick="selectPillar('p4')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">P4</span><span class="v54-sidebar-item-title" data-zh="MAP-Elites 进化" data-en="MAP-Elites Evolve">MAP-Elites 进化</span></span>
      </button>
      <button type="button" class="v54-sidebar-item" data-pillar="p5" onclick="selectPillar('p5')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">P5</span><span class="v54-sidebar-item-title" data-zh="主权库与 PPR 图谱" data-en="Sovereign KB & PPR">主权库与 PPR 图谱</span></span>
      </button>
      <button type="button" class="v54-sidebar-item" data-pillar="p6" onclick="selectPillar('p6')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">P6</span><span class="v54-sidebar-item-title" data-zh="双语论文与审稿" data-en="Bilingual Paper">双语论文与审稿</span></span>
      </button>
      <button type="button" class="v54-sidebar-item" data-pillar="p7" onclick="selectPillar('p7')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">P7</span><span class="v54-sidebar-item-title" data-zh="HTML / 12页 PPTX" data-en="Deliverables Studio">HTML / 12页 PPTX</span></span>
      </button>
    </div>

    <div class="v54-sidebar-group">
      <div class="v54-sidebar-label" data-zh="系统诊断与历史" data-en="Diagnostics">系统诊断与历史</div>
      <button type="button" class="v54-sidebar-item" data-pillar="sys" onclick="selectPillar('sys')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">SYS</span><span class="v54-sidebar-item-title" data-zh="自检与运行历史" data-en="Doctor & Runs">自检与运行历史</span></span>
      </button>
    </div>
  </aside>

  <!-- Central Elevated Workspace -->
  <main class="v54-workspace">
    <div class="v54-workspace-header">
      <div class="v54-hero-brand">
        <img class="header-icon" src="data:image/png;base64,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" alt="via54SciForge"/>
        <div>
          <h1>via54SciForge · Autonomous Scientific Research Workbench / 七柱自主科研全能工作台</h1>
          <div class="subtitle">
            1. Literature &amp; Dual-Source Audit · 2. Active Synthesis · 3. AST Sandbox Simulation · 4. Multi-Island MAP-Elites · 5. Sovereign KB HippoRAG2 PPR · 6. Bilingual Paper · 7. HTML / DOCX / 12-Slide PPTX
          </div>
        </div>
      </div>

      <div class="v54-seg" role="group" aria-label="Workspace View Mode">
        <button type="button" id="view-btn-all" class="v54-seg-btn is-active" aria-pressed="true" onclick="setViewMode('all')" data-zh="全部卡片" data-en="All Cards">全部卡片</button>
        <button type="button" id="view-btn-focus" class="v54-seg-btn" aria-pressed="false" onclick="setViewMode('focus')" data-zh="聚焦当前柱" data-en="Focus Pillar">聚焦当前柱</button>
      </div>
    </div>

    <!-- Tabular Telemetry Strip -->
    <section class="v54-kpi-grid" aria-label="Live Telemetry">
      <div class="v54-kpi-cell">
        <span class="v54-kpi-label" data-zh="当前支柱" data-en="Active Pillar">当前支柱</span>
        <span class="v54-kpi-value v54-tabular" id="kpi-pillar">ALL · 7</span>
        <span class="v54-kpi-delta" id="kpi-endpoint">Ready</span>
      </div>
      <div class="v54-kpi-cell">
        <span class="v54-kpi-label" data-zh="接口状态" data-en="HTTP Status">接口状态</span>
        <span class="v54-kpi-value v54-tabular" id="kpi-http">200 OK</span>
        <span class="v54-kpi-delta is-up" id="kpi-health">FastAPI + MCP Ready</span>
      </div>
      <div class="v54-kpi-cell">
        <span class="v54-kpi-label" data-zh="响应耗时" data-en="Last Latency">响应耗时</span>
        <span class="v54-kpi-value v54-tabular" id="kpi-latency">-- ms</span>
        <span class="v54-kpi-delta" id="kpi-method">GET / POST</span>
      </div>
      <div class="v54-kpi-cell">
        <span class="v54-kpi-label" data-zh="调用计数" data-en="API Calls">调用计数</span>
        <span class="v54-kpi-value v54-tabular" id="kpi-calls">0</span>
        <span class="v54-kpi-delta" id="kpi-theme-label">Theme: Light</span>
      </div>
    </section>

    <!-- Action Cards Grid -->
    <section class="grid" aria-label="Workbench Controls">
      <div class="v54-card" id="card-pipeline" data-pillars="all,pipeline,p6,p7">
        <div class="v54-card-top">
          <span class="v54-pill v54-pill-accent">P1 → P7 · E2E</span>
          <span class="v54-pill v54-pill-purple">P6 Paper · P7 PPTX</span>
        </div>
        <h3>1. 7-Pillar Full Pipeline / 全七柱端到端流水线</h3>
        <p>Run literature → synthesis → simulation → evolution → KB linking → bilingual paper → HTML, DOCX &amp; 12-slide PPTX.</p>
        <div class="v54-field">
          <label for="topic">Research Topic / 研究主题</label>
          <input id="topic" value="Graph-Augmented Multi-Agent Scientific Discovery"/>
        </div>
        <div class="v54-field">
          <label for="bench">Evolution Benchmark / 进化基准</label>
          <select id="bench">
            <option value="symbolic_discovery">symbolic_discovery</option>
            <option value="circle_packing">circle_packing</option>
            <option value="evidence_scoring">evidence_scoring</option>
          </select>
        </div>
        <div class="v54-field">
          <label for="offline">Literature Mode / 检索模式</label>
          <select id="offline">
            <option value="true">Offline Seed (Fast Demo)</option>
            <option value="false">Live Multi-Source APIs</option>
          </select>
        </div>
        <div class="v54-card-actions">
          <button type="button" class="v54-btn v54-btn-primary" onclick="runPipeline()">Execute Full Pipeline / 启动全流程</button>
        </div>
      </div>

      <div class="v54-card" id="card-lit" data-pillars="all,p1,p2">
        <div class="v54-card-top">
          <span class="v54-pill v54-pill-accent">P1 · Literature &amp; GRADE</span>
          <span class="v54-pill v54-pill-green">P2 · Synthesis</span>
        </div>
        <h3>2. Literature Search / 多源文献检索与 GRADE</h3>
        <p>Concurrent OpenAlex, PubMed, arXiv, Semantic Scholar &amp; EuropePMC fusion + active hypothesis synthesis.</p>
        <div class="v54-field">
          <label for="litq">Query / 检索问题</label>
          <input id="litq" value="MAP-Elites evolutionary code discovery LLM"/>
        </div>
        <div class="v54-field">
          <label for="lit_off">Mode / 模式</label>
          <select id="lit_off">
            <option value="false">Live APIs (auto-fallback)</option>
            <option value="true">Offline Seed</option>
          </select>
        </div>
        <div class="v54-card-actions">
          <button type="button" class="v54-btn v54-btn-primary" onclick="runLitSearch()">Search &amp; Grade / 文献检索评级</button>
          <button type="button" class="v54-btn" onclick="runSynthesis()">Active Synthesis / 主动研判合成 (P2)</button>
        </div>
      </div>

      <div class="v54-card" id="card-sim" data-pillars="all,p3">
        <div class="v54-card-top">
          <span class="v54-pill v54-pill-accent">P3 · AST Sandbox</span>
          <span class="v54-pill">SciPy Stats</span>
        </div>
        <h3>3. Sandboxed Simulation / AST 沙箱科学模拟</h3>
        <p>Run controlled ablations with Welch t, Mann-Whitney, KM Log-Rank &amp; BH-FDR inside AST-guarded sandbox.</p>
        <div class="v54-field">
          <label for="sim_tmpl">Template / 仿真模板</label>
          <select id="sim_tmpl">
            <option value="clinical_rct_monte_carlo">clinical_rct_monte_carlo (RCT + KM)</option>
            <option value="ode_dynamical_system">ode_dynamical_system (SEIR ODE)</option>
            <option value="ml_ablation_benchmark">ml_ablation_benchmark (Ridge vs OLS)</option>
            <option value="network_diffusion_abm">network_diffusion_abm (Scale-Free ABM)</option>
          </select>
        </div>
        <div class="v54-field">
          <label for="sim_seed">Seed / 随机种子</label>
          <input id="sim_seed" type="number" value="42"/>
        </div>
        <div class="v54-card-actions">
          <button type="button" class="v54-btn v54-btn-primary" onclick="runSimulate()">Run Sandbox Simulation / 运行仿真实验</button>
        </div>
      </div>

      <div class="v54-card" id="card-evo" data-pillars="all,p4">
        <div class="v54-card-top">
          <span class="v54-pill v54-pill-accent">P4 · Multi-Island MAP-Elites</span>
          <span class="v54-pill">UCB1 Bandit</span>
        </div>
        <h3>4. Algorithm Evolution / 多岛算法进化</h3>
        <p>SQLite MAP-Elites archive grid + UCB1 operator bandit + Jaccard novelty filter across 3 islands.</p>
        <div class="v54-field">
          <label for="evo_bench">Benchmark / 算法基准</label>
          <select id="evo_bench">
            <option value="symbolic_discovery">symbolic_discovery</option>
            <option value="circle_packing">circle_packing</option>
            <option value="evidence_scoring">evidence_scoring</option>
          </select>
        </div>
        <div class="v54-field">
          <label for="evo_gens">Generations / 进化代数</label>
          <input id="evo_gens" type="number" value="6" min="2" max="20"/>
        </div>
        <div class="v54-card-actions">
          <button type="button" class="v54-btn v54-btn-primary" onclick="runEvolve()">Evolve Algorithm / 启动算法进化</button>
        </div>
      </div>

      <div class="v54-card" id="card-kb" data-pillars="all,p5,sys">
        <div class="v54-card-top">
          <span class="v54-pill v54-pill-accent">P5 · Sovereign KB (RO)</span>
          <span class="v54-pill v54-pill-amber">Doctor &amp; Runs</span>
        </div>
        <h3>5. Doctor &amp; Sovereign KB / 诊断、主权库与历史</h3>
        <p>Inspect capability health, query read-only Sovereign KB (`?mode=ro`), link HippoRAG2 PPR graph, or list completed runs.</p>
        <div class="v54-field">
          <label for="kbq">KB Query / 知识库检索词</label>
          <input id="kbq" value="Knowledge Graph"/>
        </div>
        <div class="v54-card-actions">
          <button type="button" class="v54-btn v54-btn-primary" onclick="searchKB()">Search Sovereign KB / 检索主权库</button>
          <div class="v54-btn-row">
            <button type="button" class="v54-btn" onclick="checkKBStats()">KB Stats / 主权库统计</button>
            <button type="button" class="v54-btn" onclick="linkKBGraph()">KB Link PPR / 图谱桥接</button>
          </div>
          <div class="v54-btn-row">
            <button type="button" class="v54-btn" onclick="checkDoctor()">System Doctor / 系统自检</button>
            <button type="button" class="v54-btn" onclick="listRuns()">Recent Runs / 历史运行</button>
          </div>
        </div>
      </div>
    </section>

    <!-- macOS Traffic-Light Terminal Output -->
    <section class="v54-terminal" aria-label="Live JSON Output">
      <div class="v54-terminal-bar">
        <div class="v54-terminal-left">
          <span class="v54-traffic-lights" aria-hidden="true">
            <span class="v54-traffic-dot v54-traffic-dot--red"></span>
            <span class="v54-traffic-dot v54-traffic-dot--amber"></span>
            <span class="v54-traffic-dot v54-traffic-dot--green"></span>
          </span>
          <span class="v54-terminal-title">Live JSON Output / 实时结构化输出</span>
        </div>
        <div class="v54-terminal-right">
          <span id="status" class="v54-pill v54-tabular">Ready</span>
          <button type="button" class="v54-btn v54-btn-inline" onclick="copyOutput()">Copy JSON</button>
        </div>
      </div>
      <pre id="out" class="v54-terminal-body v54-tabular">Ready. Click any action card above or visit OpenAPI Swagger (/docs).</pre>
    </section>
  </main>

  <!-- Right Inspector & Telemetry Rail -->
  <aside class="v54-inspector" aria-label="Pillar Inspector and Telemetry">
    <div class="v54-insp-card">
      <div class="v54-card-top">
        <h4 class="v54-insp-title" data-zh="支柱说明" data-en="Pillar Inspector">支柱说明</h4>
        <span class="v54-pill v54-pill-accent v54-mono" id="insp-badge">ALL</span>
      </div>
      <div style="font-size:14px;font-weight:700;color:var(--v54-text);" id="insp-title">7-Pillar Autonomous Matrix</div>
      <p style="margin:0;font-size:12px;color:var(--v54-text-secondary);line-height:1.55;" id="insp-desc">
        Unified FastAPI + MCP 2.x research workbench. Select any pillar on the left rail to highlight controls and inspect API telemetry.
      </p>
      <div class="v54-ep-item" style="margin-top:4px;">
        <span>Endpoint</span>
        <span id="insp-ep">/api/v1/pipeline/run</span>
      </div>
    </div>

    <div class="v54-insp-card">
      <div class="v54-card-top">
        <h4 class="v54-insp-title" data-zh="快速健康检查" data-en="API Contract">快速健康检查</h4>
        <button type="button" class="v54-btn v54-btn-inline v54-btn-ink" onclick="callApi('api/v1/health')">Ping /health</button>
      </div>
      <ul class="v54-ep-list">
        <li class="v54-ep-item"><span>GET</span><span>/api/v1/doctor</span></li>
        <li class="v54-ep-item"><span>POST</span><span>/api/v1/lit/search</span></li>
        <li class="v54-ep-item"><span>POST</span><span>/api/v1/research</span></li>
        <li class="v54-ep-item"><span>POST</span><span>/api/v1/simulate</span></li>
        <li class="v54-ep-item"><span>POST</span><span>/api/v1/evolve</span></li>
        <li class="v54-ep-item"><span>POST</span><span>/api/v1/kb/search</span></li>
        <li class="v54-ep-item"><span>POST</span><span>/api/v1/pipeline/run</span></li>
      </ul>
    </div>

    <div class="v54-insp-card">
      <h4 class="v54-insp-title" data-zh="遥测流水" data-en="Telemetry Log">遥测流水</h4>
      <div id="telemetry-log" class="v54-log-list v54-tabular">
        <div class="v54-log-row"><span>READY</span><span style="color:var(--v54-text-muted);">-- ms</span></div>
      </div>
    </div>
  </aside>
</div>

<!-- Mobile Bottom Tab Bar -->
<nav class="v54-mobile-nav" aria-label="Mobile Pillar Bar">
  <button type="button" class="v54-mobile-nav-item is-active" data-pillar="all" onclick="selectPillar('all')"><span>ALL</span><span>Overview</span></button>
  <button type="button" class="v54-mobile-nav-item" data-pillar="pipeline" onclick="selectPillar('pipeline')"><span>E2E</span><span>Pipeline</span></button>
  <button type="button" class="v54-mobile-nav-item" data-pillar="p3" onclick="selectPillar('p3')"><span>P3</span><span>Sim</span></button>
  <button type="button" class="v54-mobile-nav-item" data-pillar="p4" onclick="selectPillar('p4')"><span>P4</span><span>Evolve</span></button>
  <button type="button" class="v54-mobile-nav-item" data-pillar="sys" onclick="selectPillar('sys')"><span>SYS</span><span>Doctor</span></button>
</nav>

<script>
var PILLAR_META = {
  all: { code: 'ALL · 7', title: '7-Pillar Autonomous Matrix / 全七柱矩阵', desc: 'Full autonomous pipeline from multi-source literature discovery and AST-sandboxed simulation to MAP-Elites evolution, Sovereign KB PPR linking, bilingual manuscript, and HTML/DOCX/PPTX.', ep: '/api/v1/pipeline/run' },
  pipeline: { code: 'E2E · 7', title: '7-Pillar Full Pipeline / 端到端全流水线', desc: 'Executes all 7 pillars sequentially with SQLite run persistence, citation audit, and bilingual deliverables.', ep: '/api/v1/pipeline/run' },
  p1: { code: 'P1 · LIT', title: 'Pillar 1: Literature & Dual-Source Audit', desc: 'Concurrent OpenAlex, PubMed, arXiv, Semantic Scholar & EuropePMC retrieval with GRADE evidence scoring and PRISMA counts.', ep: '/api/v1/lit/search' },
  p2: { code: 'P2 · SYN', title: 'Pillar 2: Active Synthesis & Hypotheses', desc: 'Synthesizes structured research hypotheses, methodology gaps, and testable experimental propositions.', ep: '/api/v1/research' },
  p3: { code: 'P3 · SIM', title: 'Pillar 3: AST Sandbox Simulation', desc: 'AST safety-checked simulation templates (RCT + KM, SEIR ODE, Ridge vs OLS, Scale-Free ABM) with Welch t, Mann-Whitney, Log-Rank & BH-FDR.', ep: '/api/v1/simulate' },
  p4: { code: 'P4 · EVO', title: 'Pillar 4: Multi-Island MAP-Elites Evolution', desc: 'Quality-diversity grid archive in SQLite paired with UCB1 operator bandit and Jaccard novelty filtering.', ep: '/api/v1/evolve' },
  p5: { code: 'P5 · KB', title: 'Pillar 5: Sovereign KB & HippoRAG2 PPR', desc: 'Strict read-only (?mode=ro) FTS5 search and Personalized PageRank graph linking across sovereign knowledge bases.', ep: '/api/v1/kb/search' },
  p6: { code: 'P6 · WRT', title: 'Pillar 6: Bilingual Paper & Peer Review', desc: 'Zero-hallucination grounded IMRaD manuscript in Chinese + English with audit_citations() verification and automated peer review.', ep: '/api/v1/pipeline/run' },
  p7: { code: 'P7 · DEL', title: 'Pillar 7: Interactive HTML / DOCX / PPTX', desc: 'Generates interactive HTML deliverable report, Word DOCX manuscript, and 12-slide presentation deck.', ep: '/api/v1/pipeline/run' },
  sys: { code: 'SYS · RO', title: 'System Doctor & Run Ledger', desc: 'Inspect environment readiness, optional dependencies, and SQLite run history ledger.', ep: '/api/v1/doctor' }
};

var activePillar = 'all';
var viewMode = 'all';
var apiCallCount = 0;

function syncThemeUi(theme) {
  var lightBtn = document.getElementById('theme-btn-light');
  var darkBtn = document.getElementById('theme-btn-dark');
  var kpiTheme = document.getElementById('kpi-theme-label');
  if (lightBtn) {
    lightBtn.classList.toggle('is-active', theme === 'light');
    lightBtn.setAttribute('aria-pressed', String(theme === 'light'));
  }
  if (darkBtn) {
    darkBtn.classList.toggle('is-active', theme === 'dark');
    darkBtn.setAttribute('aria-pressed', String(theme === 'dark'));
  }
  if (kpiTheme) {
    kpiTheme.textContent = 'Theme: ' + (theme === 'dark' ? 'Dark' : 'Light');
  }
}

function setTheme(theme) {
  var next = (theme === 'dark') ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', next);
  try { localStorage.setItem('via54_theme', next); } catch (e) {}
  syncThemeUi(next);
}

function setLang(lang) {
  var next = (lang === 'en') ? 'en' : 'zh';
  document.documentElement.lang = (next === 'zh') ? 'zh-CN' : 'en';
  try { localStorage.setItem('via54_lang', next); } catch (e) {}
  var zhBtn = document.getElementById('lang-btn-zh');
  var enBtn = document.getElementById('lang-btn-en');
  if (zhBtn) { zhBtn.classList.toggle('is-active', next === 'zh'); zhBtn.setAttribute('aria-pressed', String(next === 'zh')); }
  if (enBtn) { enBtn.classList.toggle('is-active', next === 'en'); enBtn.setAttribute('aria-pressed', String(next === 'en')); }
  document.querySelectorAll('[data-zh][data-en]').forEach(function (el) {
    el.textContent = el.getAttribute(next === 'en' ? 'data-en' : 'data-zh');
  });
}

function toggleMobileDrawer(force) {
  var drawer = document.getElementById('v54MobileDrawer');
  var btn = document.getElementById('v54NavToggle');
  if (!drawer || !btn) return;
  var open = (typeof force === 'boolean') ? force : !drawer.classList.contains('is-open');
  drawer.classList.toggle('is-open', open);
  btn.setAttribute('aria-expanded', String(open));
  btn.textContent = open ? '✕' : '☰';
}

function applyPillarState() {
  var meta = PILLAR_META[activePillar] || PILLAR_META.all;
  document.querySelectorAll('[data-pillar]').forEach(function (btn) {
    btn.classList.toggle('is-active', btn.getAttribute('data-pillar') === activePillar);
  });
  document.getElementById('kpi-pillar').textContent = meta.code;
  document.getElementById('insp-badge').textContent = meta.code;
  document.getElementById('insp-title').textContent = meta.title;
  document.getElementById('insp-desc').textContent = meta.desc;
  document.getElementById('insp-ep').textContent = meta.ep;

  var firstMatch = null;
  document.querySelectorAll('.v54-card[data-pillars]').forEach(function (card) {
    var list = (card.getAttribute('data-pillars') || '').split(',');
    var match = (activePillar === 'all') || list.indexOf(activePillar) !== -1;
    card.classList.toggle('is-highlighted', activePillar !== 'all' && match);
    card.classList.toggle('is-dimmed', activePillar !== 'all' && viewMode === 'all' && !match);
    card.classList.toggle('is-hidden-focus', activePillar !== 'all' && viewMode === 'focus' && !match);
    if (match && !firstMatch) firstMatch = card;
  });
  return firstMatch;
}

function selectPillar(pillar) {
  activePillar = PILLAR_META[pillar] ? pillar : 'all';
  var firstMatch = applyPillarState();
  if (activePillar !== 'all' && firstMatch && typeof firstMatch.scrollIntoView === 'function') {
    firstMatch.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}

function setViewMode(mode) {
  viewMode = (mode === 'focus') ? 'focus' : 'all';
  var bAll = document.getElementById('view-btn-all');
  var bFocus = document.getElementById('view-btn-focus');
  if (bAll) { bAll.classList.toggle('is-active', viewMode === 'all'); bAll.setAttribute('aria-pressed', String(viewMode === 'all')); }
  if (bFocus) { bFocus.classList.toggle('is-active', viewMode === 'focus'); bFocus.setAttribute('aria-pressed', String(viewMode === 'focus')); }
  applyPillarState();
}

function appendTelemetry(method, url, statusLabel, ms) {
  var log = document.getElementById('telemetry-log');
  if (!log) return;
  var row = document.createElement('div');
  row.className = 'v54-log-row';
  var left = document.createElement('span');
  left.textContent = method + ' ' + url.replace(/^api\/v1\//, '/');
  var right = document.createElement('span');
  right.textContent = statusLabel + ' · ' + ms + ' ms';
  row.appendChild(left);
  row.appendChild(right);
  if (log.firstChild && log.firstChild.textContent.indexOf('READY') === 0) {
    log.innerHTML = '';
  }
  log.insertBefore(row, log.firstChild);
  while (log.children.length > 8) {
    log.removeChild(log.lastChild);
  }
}

async function callApi(url, method, body) {
  if (method === undefined) method = 'GET';
  if (body === undefined) body = null;
  var statusEl = document.getElementById('status');
  var outEl = document.getElementById('out');
  var kpiEp = document.getElementById('kpi-endpoint');
  var kpiHttp = document.getElementById('kpi-http');
  var kpiHealth = document.getElementById('kpi-health');
  var kpiLat = document.getElementById('kpi-latency');
  var kpiMethod = document.getElementById('kpi-method');
  var kpiCalls = document.getElementById('kpi-calls');

  statusEl.textContent = 'Running ' + url + '...';
  statusEl.className = 'v54-pill v54-pill-amber v54-tabular';
  outEl.textContent = 'Executing ' + method + ' ' + url + ' ...';
  if (kpiEp) kpiEp.textContent = url;
  if (kpiMethod) kpiMethod.textContent = method;

  var t0 = (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
  try {
    var opts = { method: method, headers: {'Content-Type': 'application/json'} };
    if (body) opts.body = JSON.stringify(body);
    var res = await fetch(url, opts);
    var data = await res.json();
    var t1 = (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
    var elapsed = Math.max(1, Math.round(t1 - t0));

    apiCallCount += 1;
    statusEl.textContent = 'HTTP ' + res.status;
    statusEl.className = 'v54-pill v54-tabular ' + (res.ok ? 'v54-pill-green' : 'v54-pill-red');
    outEl.textContent = JSON.stringify(data, null, 2);

    if (kpiHttp) kpiHttp.textContent = 'HTTP ' + res.status;
    if (kpiHealth) {
      kpiHealth.textContent = res.ok ? 'Request Succeeded' : 'Server Returned ' + res.status;
      kpiHealth.className = 'v54-kpi-delta ' + (res.ok ? 'is-up' : 'is-down');
    }
    if (kpiLat) kpiLat.textContent = elapsed + ' ms';
    if (kpiCalls) kpiCalls.textContent = String(apiCallCount);
    appendTelemetry(method, url, String(res.status), elapsed);
  } catch (err) {
    var te = (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
    var errMs = Math.max(1, Math.round(te - t0));
    apiCallCount += 1;
    statusEl.textContent = 'Error';
    statusEl.className = 'v54-pill v54-pill-red v54-tabular';
    outEl.textContent = String(err);
    if (kpiHttp) kpiHttp.textContent = 'ERR';
    if (kpiHealth) { kpiHealth.textContent = 'Network / Parse Error'; kpiHealth.className = 'v54-kpi-delta is-down'; }
    if (kpiLat) kpiLat.textContent = errMs + ' ms';
    if (kpiCalls) kpiCalls.textContent = String(apiCallCount);
    appendTelemetry(method, url, 'ERR', errMs);
  }
}

function checkDoctor() { callApi('api/v1/doctor'); }
function listRuns() { callApi('api/v1/runs'); }
function checkKBStats() { callApi('api/v1/kb/stats'); }
function searchKB() { callApi('api/v1/kb/search', 'POST', { query: document.getElementById('kbq').value, limit: 8 }); }
function linkKBGraph() { callApi('api/v1/kb/link', 'POST', { query: document.getElementById('kbq').value, limit: 8 }); }
function runLitSearch() {
  callApi('api/v1/lit/search', 'POST', {
    query: document.getElementById('litq').value,
    max_results: 6,
    offline: document.getElementById('lit_off').value === 'true'
  });
}
function runSynthesis() {
  callApi('api/v1/research', 'POST', {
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
function copyOutput() {
  var outEl = document.getElementById('out');
  var statusEl = document.getElementById('status');
  if (!outEl) return;
  var txt = outEl.textContent || '';
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(txt).then(function () {
      if (statusEl) statusEl.textContent = 'Copied';
    }).catch(function () {});
  }
}

(function initWorkbench(){
  var currentTheme = document.documentElement.getAttribute('data-theme') || 'light';
  syncThemeUi(currentTheme);
  var currentLang = (document.documentElement.lang === 'en') ? 'en' : 'zh';
  setLang(currentLang);
  applyPillarState();
})();
</script>
</body>
</html>"""

def create_app(config: Optional[SciForgeConfig] = None) -> FastAPI:
    cfg = config or SciForgeConfig.load()
    root_path = os.environ.get("VIA54_ROOT_PATH", "")
    app = FastAPI(title="via54SciForge API", version=__version__, root_path=root_path)

    @app.get("/", response_class=HTMLResponse)
    @app.head("/", include_in_schema=False, response_class=HTMLResponse)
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
