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
 * via54Lab v8.2 — Marvis × macOS Sequoia × iOS 18 Liquid Glass HIG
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
      <span class="logo-light"><img src="data:image/png;base64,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" alt="via54Lab" style="height:34px;width:auto;display:block;"/></span>
      <span class="logo-dark"><img src="data:image/png;base64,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" alt="via54Lab" style="height:34px;width:auto;display:block;"/></span>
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
