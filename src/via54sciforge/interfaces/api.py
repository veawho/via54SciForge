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
<html lang="zh-CN" data-theme="light" data-v54lang="zh">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"/>
<script>
(function(){
  try {
    var p = new URLSearchParams(window.location.search);
    var t = p.get('theme') || localStorage.getItem('via54_theme') || 'light';
    if (t !== 'dark' && t !== 'light') t = 'light';
    document.documentElement.setAttribute('data-theme', t);
    document.documentElement.style.colorScheme = t;
    var l = p.get('lang') || localStorage.getItem('via54_lang') || 'zh';
    if (l !== 'en' && l !== 'zh') l = 'zh';
    document.documentElement.lang = (l === 'zh') ? 'zh-CN' : 'en';
    document.documentElement.setAttribute('data-v54lang', l);
  } catch (e) {
    document.documentElement.setAttribute('data-theme', 'light');
    document.documentElement.style.colorScheme = 'light';
    document.documentElement.setAttribute('data-v54lang', 'zh');
  }
})();
</script>
<title>via54SciForge · 自主科研工作台</title>
<meta name="description" content="丢给它一个课题，还你论文、实验和演示稿。本地优先、可审计的七柱自主科研工作台。"/>
<link rel="icon" type="image/png" href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAJe0lEQVR4nH2XC4xcVRnHf+feO3PnvbvTdtlu2e27uwh9EB4Fgili6QNMReo2ghGC0aigJEpQQQVUID5CCBiCEJCnCm2AULFaaBBBBSpCW1v63K7t0nZh2XZnd2Zn5j7OMefceSwEneTmnDnnfOf7f+/vCPSvr89mw4Zw3qrbp1XLwbVhUF2rAn8eKFcpKVASJUPMqMLaPDCj+cxaAI158yxKKiVVVVjigO24T7vZ9nuHtj08DH02bAhFnfmsC3600vfVfUrK2TL0G5dEF+lRX66BRIwjZnreBPJRUE1aiQKEEFi2PeDE09840f/HzRqE0AroXnbL8tAPXgjDQCCDELD0eaXJ6pdMlk4zrUkdMQz+DwB93tyhUKFUYNt2TMXT6RXH92/eInov/dWUsaEjO6RSnYa5ELYxi9LsIwB1EzQBfFT6aD4ZZARAzydr0XyhQtm2Ez+amzFnkTU+8t51SlidSL/BXFhGAVpn0Vf/1edmqK9r5U6eKYRVozN610syIo2WbA1ChkFn6f13r3OU768zoGq3a8RepYLjOEgjhb5FayJEhkFNqkhqS9SZTx4FYblo7hGOZWicZJJKcQzbEpFwSgglAxX41XWOUuEcJUMhhCU0ke04rFi3ls6ZXViWY1TnVavm+rgbJwgCVBjixCw2PnQ/g/v3EIvrcwohLIJykdbF59Gxug8RS+IkXI795Tmc/u2MDL1LuVjAEpYVOXQ4x0KpeF1FlfIEnzhjCeevOo+Ori4G+w8wOjJCtVxCypCD7+xkxz/+xvRZszl53mwsS5Nru0YKDCslMrMWcMr1d5BfdCbtS07Fr1Y5OZzgh48+xqovXYM3UTJ0mkag4hESfQmRo2VbWkwMKAtCKemcOZNMSyupTIbR4Q/oPf0MMi2aMXie1oyq0WsnD5i59su4CRsxUSac8Dix6TEu+cJV6Hib2t5uTKDQ5yNHd5peHgHQjAZ3HeTgrv2kshkO7NppVK4ZdHR3M/rB+7y68QhhGFAqnMDW0ggIimPkF59Nx1lLCUpV0lOS9G96nnNO7aWrp5uwouNah6/m1/Qbpx42GpPrxji4czuD3gStc9o5dOh9djz+hPHqRhiG9fALiLtutBeGCNti7mVXEbMFImYhS1WOPf84V9x8G/iKREzgRJqvOXXk3E4Up1pCgaqWGcnn6bx0FQUtVfJdCAMkViPBWEKQSKcRQhF4FUPnjReY8cnldCw+jepYhVRbgn0bnmT0wC6ceIyYJYjZ1KKm+WnHdephhZEkwJ3fg1+WVEsh06fmOf1bX6NYruhtyqVxBg/0s/ftt6mUxkmkkoRBFSeVoqfvSiwpcRMO3vAo/c8+ip1MEbMUcRsDwDE5QUvfDFynkbV0zQkDqoOHsM4/E2vcZ9xNcNaqT+FaECiDUWdVjgwc4pkHHmTn1tewAo+etV+kfcFMyscrpPIJ3vrtExSHBknkWnGEMswNAJ3fGnklGq1G6gx9hBvjxEubKQ8MkZjqUrQtXh4DvwqhpzUgKY15JjK+eftPOOfTy4m3tbHw85ejygHJbJzxgUEObFpPLJUxSUgzjlsYLdgawCQT1KKgXlwEWBZ+4QSHfn4r0y5dS3L2PLZjMebAaTFF+5Q8rdNyFEcrtLYn6Fm0CL97Li0dOUojFdx0gtefepBKYRQ3k0VXVadm/6YGNN+mDZxGJdP6DUKsmENwYpgjv74by3XNoX4l2aIkqUSci/rWseLyPoYGhtn65laWfudGgnGfdNZlpH+AgZc3E0+nG4VKSA1CoouMq9VQzwE1LTjGBDUf0L/A86L9uE6Quj5BrJZoysVxfnfXnSxcdAo73tjKjE+tIpN1mRit4CZj7H76caRXIZHNGek1WcJ1yLdZJJPwn/17QYdsHYAyYViLAlOLFNl0opEqq55Hteo1yrJjWyRzWZ78xU/pWLaShcvOwStUyOUTHHz1Nbb9/hFwE1Qn3osY+B5D+3cyLV7i72/spH/fbhK5nEliUbkH0bbgMiV9z6TIStVj/aO3cdaS+SZknnzuFa67/pe05bP4no+wQJ91sjmufOgxkhntaDqD+jx/6010z+6iuyWBXU/NWu0xh9Dz6D29l3Q2z1c+dwWJZIIwDLFj8aYGtNDViQlKpTId+RzaEJesPI9bbsswXhgjnUnh+z6l48fp+/4PmNLRQnGkTO6kJC/d/Rt6zr+Qb393DV0Sai2N+dX6ETIO/PmFf0YNyiQTWA0fqLVPf9j0V7M9WvTonp7nvru+R1trhrHRArb0uOr6a1i4cjnemEe2NcGx7fsYPXaEtVevoW0MJiagOA7FMSiNQ7UM5YmoLzk8cMiYJWpWojAQLXMuNibQiyY8pGTLnx5g6cK5fFDyaUvHODQ0yr539jHj5Olsy3axd9gnhiLZGuepG27k7Is/w5oLekl6EilEo1eSUlEpl7Fsye5/7+b2G25mvFDAcnQNjEwgcrNXRQB0J2pZlCcm6Omdy3PP3MucaVmKZZ9kImaCZOMxeGuoQksmQbIVXnnkWTbe8WNapk4h9Ko1ZzV13jQuuZYMq1dcwGihQGdHO57ncf99jxBLuBEAJ94sx/qnHSOZSrBr5x5WfPYabvrZTSxeegrFEuwZhTEJndMTDB9+j013Psxr65/CcmwKIyOGuWZcV632Fzfu0Ns7FzceZ0HPXHbt2ousNT9G26ABKE8pGa87Tej7ZDMpDu/Zw9fXfZVFFy5j/rnnkp+ap1ocZ/+b/2LHiy8yeuwoyVwuciTHQkzK8XoWwzYSSykZHh4hl8ty7OhQ1EXp5jw67YncrIt2h161B3Tfbnohgy46GFIpjpvLhWM3+kE3lTJlVur/kwpLs5Wvl1tJLOZQqVSJxxwjeeD52iM1M+HEk3sd246vl8K/WYZBXTeG2HTAAiOlBqQvi9Sk90LCwK8xbYbUh8AYk+i2zTNdkwZv/MO05lIJ4ViWHV9vJfP5e4QtjmL6dd17TZJASsNIg9FbejRS1xJNdE5+LPP6WhQTEeNa4x+isC3bOdrS1nWPWcrPX7PcK4+9IP1K1HsJnR9qz4iPk3KSs/1v5pNqf7MESqX0q8hVbja3onD49S2WfiAe379xS8xNr7ZjiQHt1lEk6fdg9EU9gzQe3FivPdcaa5P2Jj3Dmue1QYV+kSUH4umW1Zp543Fafyp3LLl6Wrlw9FoZlNeqIIie5yidoT6siZqjRu+gjzrhh5vO2uEqtnXAchJPZ0+ade/Qtg2N5/l/AdnHTz0A1/mSAAAAAElFTkSuQmCC"/>
<style>
:root,
[data-theme="light"] {
  color-scheme: light;
  --v54-bg: #F5F6F8;
  --v54-card: #FFFFFF;
  --v54-card-elevated: #FFFFFF;
  --v54-card-translucent: rgba(255, 255, 255, 0.84);
  --v54-subtle: #EEF0F4;
  --v54-subtle-strong: #E4E7EE;
  --v54-subtle-alpha: rgba(17, 19, 24, 0.04);
  --v54-subtle-hover: rgba(17, 19, 24, 0.075);
  --v54-glass: rgba(255, 255, 255, 0.82);
  --v54-glass-elevated: rgba(255, 255, 255, 0.92);
  --v54-glass-blur: blur(24px) saturate(180%);
  --v54-glass-border: rgba(17, 19, 24, 0.08);
  --v54-specular-top: inset 0 1px 0 rgba(255, 255, 255, 0.92);
  --v54-border: rgba(17, 19, 24, 0.08);
  --v54-border-strong: rgba(17, 19, 24, 0.14);
  --v54-text: #111318;
  --v54-text-secondary: #4B5565;
  --v54-text-muted: #727D90;
  --v54-accent: #0866FF;
  --v54-accent-hover: #0052D9;
  --v54-accent-soft: rgba(8, 102, 255, 0.09);
  --v54-accent-border: rgba(8, 102, 255, 0.24);
  --v54-pill-ink: #111318;
  --v54-pill-ink-hover: #252933;
  --v54-pill-ink-text: #FFFFFF;
  --v54-green: #24A148;
  --v54-green-soft: rgba(36, 161, 72, 0.12);
  --v54-green-ink: #136B2D;
  --v54-amber: #E58500;
  --v54-amber-soft: rgba(229, 133, 0, 0.12);
  --v54-amber-ink: #8A4F00;
  --v54-red: #D93025;
  --v54-red-soft: rgba(217, 48, 37, 0.11);
  --v54-red-ink: #A51E15;
  --v54-purple: #8B46C6;
  --v54-purple-soft: rgba(139, 70, 198, 0.11);
  --v54-purple-ink: #642B96;
  --v54-shadow-xs: 0 1px 2px rgba(17, 19, 24, 0.04);
  --v54-shadow-sm: 0 4px 14px rgba(17, 19, 24, 0.05);
  --v54-shadow-md: 0 12px 30px rgba(17, 19, 24, 0.08);
  --v54-shadow-glass: 0 8px 26px rgba(17, 19, 24, 0.06), 0 1px 3px rgba(17, 19, 24, 0.04);
  --v54-seg-bg: rgba(17, 19, 24, 0.055);
  --v54-seg-thumb: #FFFFFF;
  --v54-seg-shadow: 0 1px 3px rgba(17, 19, 24, 0.10), 0 1px 1px rgba(17, 19, 24, 0.04);
  --v54-term-bg: #F8FAFC;
  --v54-term-bar: #EEF2F6;
  --v54-term-border: rgba(17, 19, 24, 0.10);
  --v54-term-text: #111827;
  --v54-term-muted: #526071;
  --v54-term-accent: #0F5132;
  --v54-input-bg: #F7F8FA;
  --v54-bg-glow-a: rgba(8, 102, 255, 0.06);
  --v54-bg-glow-b: rgba(139, 70, 198, 0.04);
  --v54-font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei UI", "Segoe UI", sans-serif;
  --v54-font-mono: "SF Mono", "JetBrains Mono", "Cascadia Code", ui-monospace, Menlo, monospace;
  --v54-text-xs: 0.75rem;
  --v54-text-sm: 0.8125rem;
  --v54-text-base: 0.9375rem;
  --v54-text-md: 1.03125rem;
  --v54-text-lg: 1.25rem;
  --v54-space-1: 4px;
  --v54-space-2: 8px;
  --v54-space-3: 12px;
  --v54-space-4: 16px;
  --v54-space-5: 20px;
  --v54-space-6: 24px;
  --v54-radius-shell: 22px;
  --v54-radius-card: 16px;
  --v54-radius-control: 11px;
  --v54-radius-input: 10px;
  --v54-radius-pill: 9999px;
  --v54-navbar-height: 58px;
  --v54-sidebar-width: 248px;
  --v54-inspector-width: 288px;
  --v54-touch-min: 44px;
  --v54-ease-apple: cubic-bezier(0.25, 0.1, 0.25, 1);
  --v54-ease-spring: cubic-bezier(0.22, 1.12, 0.36, 1);
  --v54-dur-fast: 150ms;
  --v54-dur-std: 220ms;
  --v54-focus-ring: 0 0 0 3px rgba(8, 102, 255, 0.24);
}

[data-theme="dark"] {
  color-scheme: dark;
  --v54-bg: #111215;
  --v54-card: #1D1E22;
  --v54-card-elevated: #23252B;
  --v54-card-translucent: rgba(29, 30, 34, 0.86);
  --v54-subtle: #25272D;
  --v54-subtle-strong: #2E3139;
  --v54-subtle-alpha: rgba(255, 255, 255, 0.055);
  --v54-subtle-hover: rgba(255, 255, 255, 0.09);
  --v54-glass: rgba(22, 23, 28, 0.84);
  --v54-glass-elevated: rgba(30, 32, 38, 0.92);
  --v54-glass-border: rgba(255, 255, 255, 0.09);
  --v54-specular-top: inset 0 1px 0 rgba(255, 255, 255, 0.06);
  --v54-border: rgba(255, 255, 255, 0.09);
  --v54-border-strong: rgba(255, 255, 255, 0.15);
  --v54-text: #F5F7FA;
  --v54-text-secondary: #A8B0BE;
  --v54-text-muted: #7E889B;
  --v54-accent: #0A84FF;
  --v54-accent-hover: #409CFF;
  --v54-accent-soft: rgba(10, 132, 255, 0.16);
  --v54-accent-border: rgba(10, 132, 255, 0.34);
  --v54-pill-ink: #F5F7FA;
  --v54-pill-ink-hover: #FFFFFF;
  --v54-pill-ink-text: #111215;
  --v54-green: #30D158;
  --v54-green-soft: rgba(48, 209, 88, 0.16);
  --v54-green-ink: #6CE48A;
  --v54-amber: #FF9F0A;
  --v54-amber-soft: rgba(255, 159, 10, 0.16);
  --v54-amber-ink: #FFC46B;
  --v54-red: #FF453A;
  --v54-red-soft: rgba(255, 69, 58, 0.16);
  --v54-red-ink: #FF8C85;
  --v54-purple: #BF5AF2;
  --v54-purple-soft: rgba(191, 90, 242, 0.16);
  --v54-purple-ink: #DCA2FA;
  --v54-shadow-xs: 0 1px 3px rgba(0, 0, 0, 0.28);
  --v54-shadow-sm: 0 4px 16px rgba(0, 0, 0, 0.34);
  --v54-shadow-md: 0 14px 36px rgba(0, 0, 0, 0.46);
  --v54-shadow-glass: 0 10px 30px rgba(0, 0, 0, 0.45), 0 0 0 1px rgba(255, 255, 255, 0.04);
  --v54-seg-bg: rgba(255, 255, 255, 0.075);
  --v54-seg-thumb: #30333B;
  --v54-seg-shadow: 0 2px 6px rgba(0, 0, 0, 0.36);
  --v54-term-bg: #14161A;
  --v54-term-bar: #1C1F26;
  --v54-term-border: rgba(255, 255, 255, 0.09);
  --v54-term-text: #F1F5F9;
  --v54-term-muted: #8B95A7;
  --v54-term-accent: #6CE48A;
  --v54-input-bg: #14161B;
  --v54-bg-glow-a: rgba(10, 132, 255, 0.10);
  --v54-bg-glow-b: rgba(191, 90, 242, 0.07);
  --v54-focus-ring: 0 0 0 3px rgba(10, 132, 255, 0.34);
}

*, *::before, *::after { box-sizing: border-box; }
html {
  -webkit-text-size-adjust: 100%;
  text-rendering: optimizeLegibility;
  scroll-behavior: smooth;
  overflow-x: clip;
  max-width: 100%;
}
body {
  margin: 0;
  overflow-x: clip;
  max-width: 100%;
  min-height: 100dvh;
  font-family: var(--v54-font-sans);
  font-size: var(--v54-text-base);
  line-height: 1.55;
  color: var(--v54-text);
  background-color: var(--v54-bg);
  background-image:
    radial-gradient(ellipse 60% 42% at 14% -6%, var(--v54-bg-glow-a) 0%, transparent 72%),
    radial-gradient(ellipse 50% 36% at 88% 0%, var(--v54-bg-glow-b) 0%, transparent 72%);
  background-attachment: fixed;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  transition: background-color var(--v54-dur-std) var(--v54-ease-apple), color var(--v54-dur-std) var(--v54-ease-apple);
}
code, pre, kbd, .v54-mono { font-family: var(--v54-font-mono); }
.v54-tabular { font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1; }
:where(a, button, input, select, [tabindex]):focus-visible { outline: none; box-shadow: var(--v54-focus-ring); }
.is-hidden { display: none !important; }

/* Theme-switched VIS v7.0 Mark */
.logo-light { display: inline-flex; align-items: center; }
.logo-dark { display: none !important; align-items: center; }
[data-theme="dark"] .logo-light { display: none !important; }
[data-theme="dark"] .logo-dark { display: inline-flex !important; }

@media (prefers-reduced-transparency: reduce) {
  :root, [data-theme="light"] {
    --v54-glass: #FFFFFF; --v54-glass-elevated: #FFFFFF; --v54-card-translucent: #FFFFFF; --v54-glass-blur: none;
  }
  [data-theme="dark"] {
    --v54-glass: #1D1E22; --v54-glass-elevated: #23252B; --v54-card-translucent: #1D1E22; --v54-glass-blur: none;
  }
  .v54-nav-inner, .v54-sidebar, .v54-mobile-nav, .v54-mobile-drawer {
    backdrop-filter: none !important; -webkit-backdrop-filter: none !important;
  }
}

@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto !important; }
  *, *::before, *::after {
    animation-duration: 0.01ms !important; transition-duration: 0.01ms !important; scroll-behavior: auto !important;
  }
}

/* Sticky Liquid Glass Top Navbar */
.v54-navbar {
  position: sticky;
  top: 0;
  z-index: 80;
  padding: 12px clamp(12px, 2vw, 22px) 0;
  pointer-events: none;
}
.v54-nav-inner {
  pointer-events: auto;
  max-width: 1520px;
  min-height: var(--v54-navbar-height);
  margin-inline: auto;
  padding: 7px 14px 7px 16px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  border-radius: var(--v54-radius-pill);
  background: var(--v54-glass);
  backdrop-filter: var(--v54-glass-blur);
  -webkit-backdrop-filter: var(--v54-glass-blur);
  border: 1px solid var(--v54-glass-border);
  box-shadow: var(--v54-shadow-glass), var(--v54-specular-top);
}
.v54-nav-brand {
  display: inline-flex;
  align-items: center;
  gap: 9px;
  flex-shrink: 0;
  text-decoration: none;
  color: var(--v54-text);
  white-space: nowrap;
}
.v54-nav-brand img {
  width: 30px;
  height: 30px;
  display: block;
  object-fit: contain;
  border-radius: 8px;
}
.v54-brand-word {
  font-size: 15px;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: var(--v54-text);
}
.v54-brand-sep {
  width: 1px;
  height: 16px;
  background: var(--v54-border-strong);
  display: inline-block;
}
.v54-nav-links {
  display: flex;
  align-items: center;
  gap: 2px;
  overflow-x: auto;
  scrollbar-width: none;
}
.v54-nav-links::-webkit-scrollbar { display: none; }
.v54-nav-pill {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  padding: 7px 13px;
  border-radius: var(--v54-radius-pill);
  font-family: inherit;
  font-size: var(--v54-text-sm);
  font-weight: 500;
  color: var(--v54-text-secondary);
  text-decoration: none;
  white-space: nowrap;
  border: 1px solid transparent;
  background: transparent;
  cursor: pointer;
  transition: background-color var(--v54-dur-fast) var(--v54-ease-apple), color var(--v54-dur-fast) var(--v54-ease-apple);
}
.v54-nav-pill:hover { background: var(--v54-subtle-alpha); color: var(--v54-text); }
.v54-nav-pill.is-active { background: var(--v54-pill-ink); color: var(--v54-pill-ink-text); font-weight: 600; }
.v54-nav-actions { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }

/* Apple Segmented Control */
.v54-seg {
  display: inline-flex;
  align-items: center;
  padding: 3px;
  gap: 2px;
  border-radius: var(--v54-radius-pill);
  background: var(--v54-seg-bg);
  border: 1px solid var(--v54-border);
}
.v54-seg-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 4px;
  min-height: 28px;
  padding: 4px 10px;
  border: 0;
  border-radius: var(--v54-radius-pill);
  background: transparent;
  color: var(--v54-text-secondary);
  font-family: inherit;
  font-size: 12px;
  font-weight: 600;
  line-height: 1;
  cursor: pointer;
  white-space: nowrap;
  transition: background-color var(--v54-dur-fast) var(--v54-ease-apple), color var(--v54-dur-fast) var(--v54-ease-apple), box-shadow var(--v54-dur-fast) var(--v54-ease-apple);
}
.v54-seg-btn:hover { color: var(--v54-text); }
.v54-seg-btn.is-active,
.v54-seg-btn[aria-pressed="true"] {
  background: var(--v54-seg-thumb);
  color: var(--v54-text);
  box-shadow: var(--v54-seg-shadow);
}
.v54-seg-icon { font-size: 12px; line-height: 1; }

/* Mobile Nav Toggle, Drawer & Bottom Tab Bar */
.v54-nav-toggle {
  display: none;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  border-radius: var(--v54-radius-pill);
  border: 1px solid var(--v54-border);
  background: var(--v54-subtle);
  color: var(--v54-text);
  font-size: 16px;
  cursor: pointer;
}
.v54-mobile-drawer {
  display: none;
  position: fixed;
  inset: calc(var(--v54-navbar-height) + 18px) 12px auto 12px;
  z-index: 85;
  padding: 14px;
  border-radius: var(--v54-radius-shell);
  background: var(--v54-glass-elevated);
  backdrop-filter: var(--v54-glass-blur);
  -webkit-backdrop-filter: var(--v54-glass-blur);
  border: 1px solid var(--v54-glass-border);
  box-shadow: var(--v54-shadow-md), var(--v54-specular-top);
  flex-direction: column;
  gap: 6px;
}
.v54-mobile-drawer.is-open { display: flex; }
.v54-mobile-drawer .v54-nav-pill {
  min-height: var(--v54-touch-min);
  justify-content: flex-start;
  padding-inline: 16px;
  border-radius: var(--v54-radius-control);
}
.v54-mobile-nav {
  display: none;
  position: fixed;
  inset: auto 10px calc(10px + env(safe-area-inset-bottom, 0px)) 10px;
  z-index: 80;
  padding: 5px;
  border-radius: var(--v54-radius-shell);
  background: var(--v54-glass-elevated);
  backdrop-filter: var(--v54-glass-blur);
  -webkit-backdrop-filter: var(--v54-glass-blur);
  border: 1px solid var(--v54-glass-border);
  box-shadow: var(--v54-shadow-md), var(--v54-specular-top);
  justify-content: space-around;
  align-items: center;
  gap: 2px;
}
.v54-mobile-nav-item {
  flex: 1 1 0;
  min-width: 0;
  min-height: var(--v54-touch-min);
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 2px;
  padding: 6px 4px;
  border-radius: 17px;
  font-family: inherit;
  font-size: 11px;
  font-weight: 600;
  color: var(--v54-text-secondary);
  border: 0;
  background: transparent;
  cursor: pointer;
  white-space: nowrap;
}
.v54-mobile-nav-item.is-active {
  background: var(--v54-accent-soft);
  color: var(--v54-accent);
}
.v54-mobile-code { font-family: var(--v54-font-mono); font-size: 10px; opacity: 0.8; }

/* Marvis 3-Column Workbench Shell */
.v54-app-shell {
  display: grid;
  grid-template-columns: var(--v54-sidebar-width) minmax(0, 1fr) var(--v54-inspector-width);
  gap: 16px;
  max-width: 1520px;
  margin-inline: auto;
  padding: 16px clamp(12px, 2vw, 22px) 28px;
  align-items: start;
}

/* Left Sidebar */
.v54-sidebar {
  display: flex;
  flex-direction: column;
  gap: 16px;
  padding: 14px;
  border-radius: var(--v54-radius-shell);
  background: var(--v54-card-translucent);
  backdrop-filter: blur(18px) saturate(160%);
  -webkit-backdrop-filter: blur(18px) saturate(160%);
  border: 1px solid var(--v54-border);
  box-shadow: var(--v54-shadow-sm), var(--v54-specular-top);
  position: sticky;
  top: calc(var(--v54-navbar-height) + 22px);
  max-height: calc(100dvh - var(--v54-navbar-height) - 38px);
  overflow-y: auto;
}
.v54-sidebar-group { display: flex; flex-direction: column; gap: 3px; }
.v54-sidebar-label {
  padding: 4px 10px 3px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--v54-text-muted);
}
.v54-sidebar-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  width: 100%;
  padding: 8px 10px;
  border-radius: var(--v54-radius-control);
  border: 1px solid transparent;
  background: transparent;
  color: var(--v54-text-secondary);
  font-family: inherit;
  font-size: var(--v54-text-sm);
  font-weight: 500;
  text-align: left;
  cursor: pointer;
  transition: background-color var(--v54-dur-fast) var(--v54-ease-apple), color var(--v54-dur-fast) var(--v54-ease-apple), border-color var(--v54-dur-fast) var(--v54-ease-apple);
}
.v54-sidebar-item:hover { background: var(--v54-subtle-alpha); color: var(--v54-text); }
.v54-sidebar-item.is-active {
  background: var(--v54-card-elevated);
  color: var(--v54-text);
  font-weight: 600;
  border-color: var(--v54-border-strong);
  box-shadow: var(--v54-shadow-xs);
}
.v54-sidebar-item-left { display: inline-flex; align-items: center; gap: 9px; min-width: 0; }
.v54-sidebar-item-title { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.v54-pillar-code {
  flex-shrink: 0;
  min-width: 30px;
  text-align: center;
  font-family: var(--v54-font-mono);
  font-size: 10px;
  font-weight: 700;
  padding: 2px 5px;
  border-radius: 6px;
  background: var(--v54-subtle);
  color: var(--v54-text-muted);
  border: 1px solid var(--v54-border);
}
.v54-sidebar-item.is-active .v54-pillar-code {
  background: var(--v54-accent-soft);
  color: var(--v54-accent);
  border-color: var(--v54-accent-border);
}

/* Central Elevated Workspace */
.v54-workspace {
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 16px;
  padding: 22px;
  border-radius: var(--v54-radius-shell);
  background: var(--v54-card);
  border: 1px solid var(--v54-border);
  box-shadow: var(--v54-shadow-sm);
}
.v54-workspace-header {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 14px;
  padding-bottom: 18px;
  border-bottom: 1px solid var(--v54-border);
}
.v54-hero-brand { display: flex; align-items: center; gap: 14px; min-width: 0; flex: 1 1 280px; max-width: 100%; }
.v54-hero-brand > div { min-width: 0; flex: 1 1 auto; }
.header-icon {
  width: 52px;
  height: 52px;
  border-radius: 14px;
  flex-shrink: 0;
  object-fit: cover;
  border: 1px solid var(--v54-border);
  box-shadow: var(--v54-shadow-xs);
  background: var(--v54-subtle);
}
.v54-hero-kicker {
  display: inline-block;
  margin-bottom: 4px;
  font-size: 11.5px;
  font-weight: 600;
  letter-spacing: 0.02em;
  color: var(--v54-accent);
}
.v54-hero-brand h1 {
  margin: 0 0 4px;
  font-size: clamp(19px, 1.8vw, 24px);
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.24;
  color: var(--v54-text);
}
.subtitle {
  margin: 0;
  color: var(--v54-text-secondary);
  font-size: 13px;
  line-height: 1.5;
}

/* KPI Strip */
.v54-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
}
.v54-kpi-cell {
  display: flex;
  flex-direction: column;
  gap: 3px;
  padding: 12px 14px;
  border-radius: 14px;
  background: var(--v54-subtle);
  border: 1px solid var(--v54-border);
  min-width: 0;
}
.v54-kpi-label {
  font-size: 11px;
  font-weight: 600;
  color: var(--v54-text-muted);
  letter-spacing: 0.02em;
}
.v54-kpi-value {
  font-size: 1.125rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.25;
  color: var(--v54-text);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.v54-kpi-delta {
  font-size: 11.5px;
  font-weight: 500;
  color: var(--v54-text-secondary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.v54-kpi-delta.is-up { color: var(--v54-green-ink); }
.v54-kpi-delta.is-down { color: var(--v54-red-ink); }
.v54-kpi-delta.is-warn { color: var(--v54-amber-ink); }

/* Balanced Zero-Orphan Cards Grid */
.grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}
.v54-card {
  position: relative;
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding: 18px;
  border-radius: var(--v54-radius-card);
  background: var(--v54-card);
  border: 1px solid var(--v54-border);
  box-shadow: var(--v54-shadow-xs);
  min-width: 0;
  transition: transform var(--v54-dur-std) var(--v54-ease-spring), box-shadow var(--v54-dur-std) var(--v54-ease-apple), border-color var(--v54-dur-fast) var(--v54-ease-apple), opacity var(--v54-dur-fast) var(--v54-ease-apple);
}
.v54-card:hover {
  transform: translateY(-1px);
  box-shadow: var(--v54-shadow-sm);
  border-color: var(--v54-border-strong);
}
.v54-card--featured {
  grid-column: 1 / -1;
  background: linear-gradient(135deg, var(--v54-accent-soft) 0%, transparent 48%), var(--v54-card);
  border-color: var(--v54-accent-border);
}
.v54-card.is-highlighted {
  border-color: var(--v54-accent);
  box-shadow: 0 0 0 2px var(--v54-accent-soft), var(--v54-shadow-md);
}
.v54-card.is-dimmed { opacity: 0.42; }
.v54-card.is-hidden-focus { display: none; }
.v54-card-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}
.v54-card h3 {
  margin: 0;
  font-size: var(--v54-text-md);
  font-weight: 700;
  letter-spacing: -0.015em;
  color: var(--v54-text);
  line-height: 1.3;
}
.v54-card p {
  margin: 0;
  font-size: 12.5px;
  color: var(--v54-text-secondary);
  line-height: 1.55;
}
.v54-pipeline-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.75fr) minmax(0, 1fr) minmax(0, 1.25fr);
  gap: 10px;
  margin-top: 2px;
}
.v54-preset-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}
.v54-preset-label {
  font-size: 11.5px;
  font-weight: 600;
  color: var(--v54-text-muted);
  margin-right: 2px;
}
.v54-chip {
  display: inline-flex;
  align-items: center;
  padding: 4px 10px;
  border-radius: var(--v54-radius-pill);
  border: 1px solid var(--v54-border-strong);
  background: var(--v54-card);
  color: var(--v54-text-secondary);
  font-family: inherit;
  font-size: 11.5px;
  font-weight: 500;
  cursor: pointer;
  transition: background-color var(--v54-dur-fast) var(--v54-ease-apple), color var(--v54-dur-fast) var(--v54-ease-apple), border-color var(--v54-dur-fast) var(--v54-ease-apple);
}
.v54-chip:hover {
  background: var(--v54-accent-soft);
  color: var(--v54-accent);
  border-color: var(--v54-accent-border);
}
.v54-pipeline-footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  margin-top: 2px;
}
.v54-pipeline-note {
  font-size: 12px;
  color: var(--v54-text-muted);
}

/* Form Controls */
.v54-field { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
label {
  display: block;
  font-size: 11.5px;
  font-weight: 600;
  color: var(--v54-text-secondary);
}
input, select {
  width: 100%;
  height: 38px;
  padding: 0 11px;
  border-radius: var(--v54-radius-input);
  border: 1px solid var(--v54-border-strong);
  background: var(--v54-input-bg);
  color: var(--v54-text);
  font-family: inherit;
  font-size: var(--v54-text-sm);
  transition: border-color var(--v54-dur-fast) var(--v54-ease-apple), background-color var(--v54-dur-fast) var(--v54-ease-apple);
}
input:hover, select:hover { border-color: var(--v54-accent-border); }
input:focus, select:focus { outline: none; border-color: var(--v54-accent); box-shadow: var(--v54-focus-ring); }

/* Pills & Buttons */
.v54-pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2.5px 9px;
  border-radius: var(--v54-radius-pill);
  font-size: 11px;
  font-weight: 600;
  line-height: 1.35;
  white-space: nowrap;
  background: var(--v54-subtle);
  color: var(--v54-text-secondary);
  border: 1px solid var(--v54-border);
}
.v54-pill-accent { background: var(--v54-accent-soft); color: var(--v54-accent); border-color: var(--v54-accent-border); }
.v54-pill-green { background: var(--v54-green-soft); color: var(--v54-green-ink); border-color: transparent; }
.v54-pill-amber { background: var(--v54-amber-soft); color: var(--v54-amber-ink); border-color: transparent; }
.v54-pill-red { background: var(--v54-red-soft); color: var(--v54-red-ink); border-color: transparent; }
.v54-pill-purple { background: var(--v54-purple-soft); color: var(--v54-purple-ink); border-color: transparent; }

.v54-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  width: 100%;
  min-height: 38px;
  padding: 8px 14px;
  border-radius: var(--v54-radius-control);
  border: 1px solid var(--v54-border-strong);
  background: var(--v54-subtle);
  color: var(--v54-text);
  font-family: inherit;
  font-size: var(--v54-text-sm);
  font-weight: 600;
  line-height: 1.2;
  cursor: pointer;
  white-space: nowrap;
  text-decoration: none;
  transition: transform var(--v54-dur-fast) var(--v54-ease-spring), background-color var(--v54-dur-fast) var(--v54-ease-apple), border-color var(--v54-dur-fast) var(--v54-ease-apple);
}
.v54-btn:hover { background: var(--v54-subtle-hover); }
.v54-btn:active { transform: scale(0.985); }
.v54-btn-primary {
  background: var(--v54-accent);
  border-color: transparent;
  color: #FFFFFF;
  box-shadow: 0 3px 10px rgba(8, 102, 255, 0.22);
}
.v54-btn-primary:hover { background: var(--v54-accent-hover); color: #FFFFFF; }
.v54-btn-ink { background: var(--v54-pill-ink); border-color: transparent; color: var(--v54-pill-ink-text); }
.v54-btn-ink:hover { background: var(--v54-pill-ink-hover); color: var(--v54-pill-ink-text); }
.v54-btn-inline { width: auto; min-height: 30px; padding: 5px 12px; font-size: 12px; border-radius: var(--v54-radius-pill); }
.v54-btn-cta-lg { width: auto; min-width: 196px; min-height: 40px; padding: 9px 20px; }
.v54-btn-row { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.v54-btn-lock { font-size: 10.5px; opacity: 0.72; margin-left: 2px; }
.v54-card-actions { margin-top: auto; padding-top: 4px; display: flex; flex-direction: column; gap: 8px; }

/* Theme-Adapted Console with Summary Strip */
.v54-terminal {
  overflow: hidden;
  border-radius: var(--v54-radius-card);
  background: var(--v54-term-bg);
  border: 1px solid var(--v54-term-border);
  box-shadow: var(--v54-shadow-xs);
  color: var(--v54-term-text);
}
.v54-terminal-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  padding: 10px 14px;
  background: var(--v54-term-bar);
  border-bottom: 1px solid var(--v54-term-border);
}
.v54-terminal-left { display: flex; align-items: center; gap: 10px; min-width: 0; }
.v54-traffic-lights { display: inline-flex; align-items: center; gap: 6px; flex-shrink: 0; }
.v54-traffic-dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }
.v54-traffic-dot--red { background: #FF5F56; }
.v54-traffic-dot--amber { background: #FFBD2E; }
.v54-traffic-dot--green { background: #27C93F; }
.v54-terminal-title {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--v54-term-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.v54-terminal-right { display: flex; align-items: center; gap: 8px; }
.v54-out-summary {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  padding: 12px 14px;
  border-bottom: 1px solid var(--v54-term-border);
  background: var(--v54-card);
}
.v54-sum-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 10px;
  border-radius: 9px;
  background: var(--v54-subtle);
  border: 1px solid var(--v54-border);
  font-size: 12px;
}
.v54-sum-key { color: var(--v54-text-muted); font-weight: 600; }
.v54-sum-val { color: var(--v54-text); font-weight: 700; }
.v54-sum-notice {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  padding: 8px 12px;
  border-radius: 10px;
  background: var(--v54-amber-soft);
  color: var(--v54-amber-ink);
  font-size: 12.5px;
  font-weight: 500;
}
.v54-sum-notice a {
  color: var(--v54-accent);
  font-weight: 600;
  text-decoration: none;
}
.v54-sum-notice a:hover { text-decoration: underline; }
.v54-terminal-body {
  margin: 0;
  padding: 14px 16px;
  font-family: var(--v54-font-mono);
  font-size: 12.5px;
  line-height: 1.6;
  overflow: auto;
  max-height: 400px;
  color: var(--v54-term-accent);
  white-space: pre-wrap;
  word-break: break-word;
}

/* Workspace Footer */
.v54-ws-footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  padding-top: 12px;
  border-top: 1px solid var(--v54-border);
  font-size: 12px;
  color: var(--v54-text-muted);
}
.v54-ws-footer a {
  color: var(--v54-text-secondary);
  text-decoration: none;
  font-weight: 500;
}
.v54-ws-footer a:hover { color: var(--v54-accent); }

/* Right Inspector Rail */
.v54-inspector {
  display: flex;
  flex-direction: column;
  gap: 14px;
  padding: 14px;
  border-radius: var(--v54-radius-shell);
  background: var(--v54-subtle);
  border: 1px solid var(--v54-border);
  position: sticky;
  top: calc(var(--v54-navbar-height) + 22px);
}
.v54-insp-card {
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding: 14px;
  border-radius: var(--v54-radius-card);
  background: var(--v54-card);
  border: 1px solid var(--v54-border);
  box-shadow: var(--v54-shadow-xs);
}
.v54-insp-title {
  margin: 0;
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--v54-text-muted);
}
.v54-insp-heading {
  font-size: 14px;
  font-weight: 700;
  color: var(--v54-text);
  line-height: 1.35;
}
.v54-insp-desc {
  margin: 0;
  font-size: 12.5px;
  color: var(--v54-text-secondary);
  line-height: 1.55;
}
.v54-ep-list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 5px; }
.v54-ep-btn {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  width: 100%;
  padding: 6px 8px;
  border-radius: 8px;
  border: 1px solid transparent;
  background: var(--v54-subtle);
  color: var(--v54-text-secondary);
  font-family: var(--v54-font-mono);
  font-size: 10.5px;
  cursor: pointer;
  text-align: left;
  transition: background-color var(--v54-dur-fast) var(--v54-ease-apple), border-color var(--v54-dur-fast) var(--v54-ease-apple);
}
.v54-ep-btn:hover { background: var(--v54-subtle-strong); border-color: var(--v54-border-strong); color: var(--v54-text); }
.v54-ep-path { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.v54-ep-tag {
  flex-shrink: 0;
  padding: 1px 6px;
  border-radius: var(--v54-radius-pill);
  font-family: var(--v54-font-sans);
  font-size: 10px;
  font-weight: 600;
}
.v54-ep-tag--live { background: var(--v54-green-soft); color: var(--v54-green-ink); }
.v54-ep-tag--local { background: var(--v54-amber-soft); color: var(--v54-amber-ink); }
.v54-ep-static {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 7px 9px;
  border-radius: 8px;
  background: var(--v54-subtle);
  font-family: var(--v54-font-mono);
  font-size: 11px;
  color: var(--v54-text-secondary);
}
.v54-log-list { display: flex; flex-direction: column; gap: 5px; max-height: 200px; overflow-y: auto; }
.v54-log-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 8px;
  border-radius: 8px;
  background: var(--v54-subtle);
  font-size: 11px;
  font-family: var(--v54-font-mono);
  color: var(--v54-text-secondary);
}
.v54-log-row--ok { color: var(--v54-green-ink); }
.v54-log-row--warn { color: var(--v54-amber-ink); }
.v54-log-row--err { color: var(--v54-red-ink); }

/* Responsive Breakpoints */
@media (max-width: 1240px) {
  .v54-app-shell { grid-template-columns: 224px minmax(0, 1fr); }
  .v54-inspector { grid-column: 1 / -1; position: static; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (max-width: 1024px) {
  .v54-nav-links { display: none; }
  .v54-nav-toggle { display: inline-flex; }
  .v54-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .v54-pipeline-grid { grid-template-columns: minmax(0, 1fr); }
}
@media (max-width: 860px) {
  .v54-app-shell { grid-template-columns: minmax(0, 1fr); padding: 12px 12px 86px; width: 100%; max-width: 100%; }
  .v54-workspace { order: -1; padding: 16px; width: 100%; max-width: 100%; }
  .v54-sidebar { position: static; max-height: none; width: 100%; max-width: 100%; }
  .grid { grid-template-columns: minmax(0, 1fr); }
  .v54-inspector { grid-template-columns: minmax(0, 1fr); width: 100%; max-width: 100%; }
  .v54-mobile-nav { display: flex; max-width: calc(100vw - 20px); }
}
@media (max-width: 640px) {
  .v54-navbar { padding: 8px 8px 0; max-width: 100vw; }
  .v54-nav-inner { padding: 5px 8px 5px 10px; gap: 6px; min-height: 48px; max-width: 100%; }
  .v54-nav-brand { gap: 6px; min-width: 0; }
  .v54-nav-brand img { width: 24px; height: 24px; }
  .v54-brand-word { font-size: 13px; }
  .v54-brand-sep, .v54-brand-product { display: none; }
  .v54-nav-actions { gap: 4px; }
  .v54-nav-actions .v54-seg { padding: 2px; gap: 1px; }
  .v54-nav-actions .v54-seg-btn { padding: 0 7px; font-size: 11px; min-height: 32px; }
  .v54-nav-toggle { width: 34px; height: 34px; min-height: 34px; font-size: 14px; }
  .v54-theme-label { display: none; }
  .v54-hero-brand { align-items: flex-start; gap: 10px; flex: 1 1 100%; }
  .v54-hero-brand h1 { font-size: 20px; word-break: break-word; }
  .header-icon { width: 42px; height: 42px; border-radius: 11px; }
  .v54-btn-cta-lg { width: 100%; }
  .v54-btn-row { grid-template-columns: minmax(0, 1fr); }
  .v54-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .v54-mobile-nav-item { font-size: 10.5px; padding: 5px 2px; }
}
@media (max-width: 400px) {
  .v54-brand-word { font-size: 12.5px; }
  .v54-nav-actions .v54-seg-btn { padding: 0 6px; }
}

/* Mobile 44x44px Touch Target Enforcement */
@media (max-width: 768px), (pointer: coarse) {
  .v54-btn,
  .v54-nav-pill,
  .v54-sidebar-item,
  .v54-mobile-nav-item,
  input,
  select {
    min-height: var(--v54-touch-min);
  }
}
</style>
</head>
<body>
<header class="v54-navbar">
  <div class="v54-nav-inner">
    <a class="v54-nav-brand" href="./" aria-label="via54Lab via54SciForge">
      <span class="logo-light"><img src="data:image/webp;base64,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" alt="via54Lab"/></span>
      <span class="logo-dark"><img src="data:image/webp;base64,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" alt="via54Lab"/></span>
      <span class="v54-brand-word">via54Lab</span>
      <span class="v54-brand-sep" aria-hidden="true"></span>
      <span class="v54-pill v54-pill-accent v54-brand-product">via54SciForge</span>
    </a>

    <nav class="v54-nav-links" aria-label="Primary Navigation">
      <a class="v54-nav-pill is-active" href="#top" data-zh="工作台" data-en="Workbench">工作台</a>
      <button type="button" class="v54-nav-pill" onclick="openRunsView()" data-zh="运行记录" data-en="Runs">运行记录</button>
      <a id="nav-docs-link" class="v54-nav-pill is-hidden" href="docs" target="_blank" rel="noopener">OpenAPI</a>
      <a class="v54-nav-pill" href="https://github.com/veawho/via54SciForge" target="_blank" rel="noopener">GitHub</a>
      <a id="nav-home-link" class="v54-nav-pill" href="/index/?theme=light" data-zh="via54Lab 官网" data-en="via54Lab">via54Lab 官网</a>
    </nav>

    <div class="v54-nav-actions">
      <div class="v54-seg" role="group" aria-label="Language">
        <button type="button" id="lang-btn-zh" class="v54-seg-btn is-active" aria-pressed="true" onclick="setLang('zh')">中文</button>
        <button type="button" id="lang-btn-en" class="v54-seg-btn" aria-pressed="false" onclick="setLang('en')">EN</button>
      </div>
      <div class="v54-seg" role="group" aria-label="Theme">
        <button type="button" id="theme-btn-light" class="v54-seg-btn is-active" aria-pressed="true" onclick="setTheme('light')">
          <span class="v54-seg-icon" aria-hidden="true">&#9728;</span><span class="v54-theme-label" data-zh="浅色" data-en="Light">浅色</span>
        </button>
        <button type="button" id="theme-btn-dark" class="v54-seg-btn" aria-pressed="false" onclick="setTheme('dark')">
          <span class="v54-seg-icon" aria-hidden="true">&#9790;</span><span class="v54-theme-label" data-zh="深色" data-en="Dark">深色</span>
        </button>
      </div>
      <button type="button" id="v54NavToggle" class="v54-nav-toggle" aria-expanded="false" aria-controls="v54MobileDrawer" aria-label="Toggle Menu" onclick="toggleMobileDrawer()">&#9776;</button>
    </div>
  </div>
</header>

<nav id="v54MobileDrawer" class="v54-mobile-drawer" aria-label="Mobile Navigation">
  <a class="v54-nav-pill is-active" href="#top" onclick="toggleMobileDrawer(false)" data-zh="工作台" data-en="Workbench">工作台</a>
  <button type="button" class="v54-nav-pill" onclick="toggleMobileDrawer(false); openRunsView();" data-zh="运行记录" data-en="Runs">运行记录</button>
  <a id="drawer-docs-link" class="v54-nav-pill is-hidden" href="docs" target="_blank" rel="noopener" onclick="toggleMobileDrawer(false)">OpenAPI</a>
  <a class="v54-nav-pill" href="https://github.com/veawho/via54SciForge" target="_blank" rel="noopener" onclick="toggleMobileDrawer(false)">GitHub</a>
  <a id="drawer-home-link" class="v54-nav-pill" href="/index/?theme=light" onclick="toggleMobileDrawer(false)" data-zh="via54Lab 官网" data-en="via54Lab">via54Lab 官网</a>
</nav>

<div id="top" class="v54-app-shell">
  <!-- Left Pillar Sidebar -->
  <aside class="v54-sidebar" aria-label="Research Pillars">
    <div class="v54-sidebar-group">
      <div class="v54-sidebar-label" data-zh="工作台总览" data-en="Overview">工作台总览</div>
      <button type="button" class="v54-sidebar-item is-active" data-pillar="all" onclick="selectPillar('all')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">ALL</span><span class="v54-sidebar-item-title" data-zh="全部七柱" data-en="All 7 Pillars">全部七柱</span></span>
      </button>
      <button type="button" class="v54-sidebar-item" data-pillar="pipeline" onclick="selectPillar('pipeline')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">E2E</span><span class="v54-sidebar-item-title" data-zh="端到端流水线" data-en="Full Pipeline">端到端流水线</span></span>
      </button>
    </div>

    <div class="v54-sidebar-group">
      <div class="v54-sidebar-label" data-zh="七大科研支柱" data-en="Seven Pillars">七大科研支柱</div>
      <button type="button" class="v54-sidebar-item" data-pillar="p1" onclick="selectPillar('p1')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">P1</span><span class="v54-sidebar-item-title" data-zh="文献检索与核验" data-en="Literature Audit">文献检索与核验</span></span>
      </button>
      <button type="button" class="v54-sidebar-item" data-pillar="p2" onclick="selectPillar('p2')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">P2</span><span class="v54-sidebar-item-title" data-zh="假设提炼与综合" data-en="Hypothesis Synthesis">假设提炼与综合</span></span>
      </button>
      <button type="button" class="v54-sidebar-item" data-pillar="p3" onclick="selectPillar('p3')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">P3</span><span class="v54-sidebar-item-title" data-zh="沙箱对照仿真" data-en="Sandbox Simulation">沙箱对照仿真</span></span>
      </button>
      <button type="button" class="v54-sidebar-item" data-pillar="p4" onclick="selectPillar('p4')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">P4</span><span class="v54-sidebar-item-title" data-zh="多岛算法进化" data-en="Algorithm Evolution">多岛算法进化</span></span>
      </button>
      <button type="button" class="v54-sidebar-item" data-pillar="p5" onclick="selectPillar('p5')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">P5</span><span class="v54-sidebar-item-title" data-zh="私有知识库图谱" data-en="KB &amp; Graph Link">私有知识库图谱</span></span>
      </button>
      <button type="button" class="v54-sidebar-item" data-pillar="p6" onclick="selectPillar('p6')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">P6</span><span class="v54-sidebar-item-title" data-zh="双语论文与审稿" data-en="Bilingual Paper">双语论文与审稿</span></span>
      </button>
      <button type="button" class="v54-sidebar-item" data-pillar="p7" onclick="selectPillar('p7')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">P7</span><span class="v54-sidebar-item-title" data-zh="报告与演示文稿" data-en="Reports &amp; Deck">报告与演示文稿</span></span>
      </button>
    </div>

    <div class="v54-sidebar-group">
      <div class="v54-sidebar-label" data-zh="运行与诊断" data-en="Operations">运行与诊断</div>
      <button type="button" class="v54-sidebar-item" data-pillar="sys" onclick="selectPillar('sys')">
        <span class="v54-sidebar-item-left"><span class="v54-pillar-code">SYS</span><span class="v54-sidebar-item-title" data-zh="运行记录与自检" data-en="Runs &amp; Diagnostics">运行记录与自检</span></span>
      </button>
    </div>
  </aside>

  <!-- Central Workspace -->
  <main class="v54-workspace">
    <div class="v54-workspace-header">
      <div class="v54-hero-brand">
        <img class="header-icon" src="data:image/webp;base64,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" alt="via54SciForge"/>
        <div>
          <span class="v54-hero-kicker" data-zh="七柱自主科研工作台" data-en="7-Pillar Autonomous Research Workbench">七柱自主科研工作台</span>
          <h1 data-zh="丢给它一个课题，还你论文、实验和演示稿。" data-en="Hand it a question. Get back the papers, simulation, and deck.">丢给它一个课题，还你论文、实验和演示稿。</h1>
          <p class="subtitle" data-zh="从多源文献查重、对照仿真、多岛进化到双语成稿与 12 页 PPTX，全程可核验、可本地运行。" data-en="From multi-source literature review, sandboxed simulation, and multi-island evolution to bilingual papers and a 12-slide deck — verified end to end.">从多源文献查重、对照仿真、多岛进化到双语成稿与 12 页 PPTX，全程可核验、可本地运行。</p>
        </div>
      </div>

      <div class="v54-seg" role="group" aria-label="View Mode">
        <button type="button" id="view-btn-all" class="v54-seg-btn is-active" aria-pressed="true" onclick="setViewMode('all')" data-zh="全部模块" data-en="All Modules">全部模块</button>
        <button type="button" id="view-btn-focus" class="v54-seg-btn" aria-pressed="false" onclick="setViewMode('focus')" data-zh="聚焦当前柱" data-en="Focus Pillar">聚焦当前柱</button>
      </div>
    </div>

    <!-- Tabular Telemetry Strip -->
    <section class="v54-kpi-grid" aria-label="Live Telemetry">
      <div class="v54-kpi-cell">
        <span class="v54-kpi-label" data-zh="当前模块" data-en="Active Module">当前模块</span>
        <span class="v54-kpi-value v54-tabular" id="kpi-pillar">ALL · 7</span>
        <span class="v54-kpi-delta" id="kpi-endpoint">已就绪</span>
      </div>
      <div class="v54-kpi-cell">
        <span class="v54-kpi-label" data-zh="服务状态" data-en="Service Status">服务状态</span>
        <span class="v54-kpi-value v54-tabular" id="kpi-http">200 OK</span>
        <span class="v54-kpi-delta is-up" id="kpi-health">在线服务就绪</span>
      </div>
      <div class="v54-kpi-cell">
        <span class="v54-kpi-label" data-zh="上次耗时" data-en="Last Latency">上次耗时</span>
        <span class="v54-kpi-value v54-tabular" id="kpi-latency">-- ms</span>
        <span class="v54-kpi-delta" id="kpi-method">GET / POST</span>
      </div>
      <div class="v54-kpi-cell">
        <span class="v54-kpi-label" data-zh="本次调用" data-en="Session Calls">本次调用</span>
        <span class="v54-kpi-value v54-tabular" id="kpi-calls">0</span>
        <span class="v54-kpi-delta" id="kpi-theme-label">浅色外观</span>
      </div>
    </section>

    <!-- Action Cards Grid: 1 Full-Width Featured Pipeline + Balanced 2x2 Grid -->
    <section class="grid" aria-label="Workbench Controls">
      <!-- Card 1: Full-Width Featured Pipeline -->
      <div class="v54-card v54-card--featured" id="card-pipeline" data-pillars="all,pipeline,p6,p7">
        <div class="v54-card-top">
          <span class="v54-pill v54-pill-accent" data-zh="P1 至 P7 · 端到端" data-en="P1–P7 · End-to-End">P1 至 P7 · 端到端</span>
          <span class="v54-pill v54-pill-purple" data-zh="自动输出论文与演示稿" data-en="Paper + 12-Slide Deck">自动输出论文与演示稿</span>
        </div>
        <h3 data-zh="一键跑通七柱科研全流程" data-en="Run the Full 7-Pillar Research Pipeline">一键跑通七柱科研全流程</h3>
        <p data-zh="输入一个研究题目，自动串联文献检索评级、研究假设、对照仿真、多岛进化、知识图谱、双语论文以及 HTML、Word 和 12 页 PPTX 成果包。" data-en="Enter a research question to chain literature review, hypotheses, controlled simulation, evolution, graph linking, a bilingual manuscript, and HTML, DOCX, and 12-slide PPTX deliverables.">输入一个研究题目，自动串联文献检索评级、研究假设、对照仿真、多岛进化、知识图谱、双语论文以及 HTML、Word 和 12 页 PPTX 成果包。</p>

        <div class="v54-pipeline-grid">
          <div class="v54-field">
            <label for="topic" data-zh="研究课题" data-en="Research Question">研究课题</label>
            <input id="topic" value="图增强多智能体科学发现"/>
          </div>
          <div class="v54-field">
            <label for="bench" data-zh="算法进化基准" data-en="Evolution Benchmark">算法进化基准</label>
            <select id="bench">
              <option value="symbolic_discovery" data-zh="符号规律发现" data-en="Symbolic Discovery">符号规律发现</option>
              <option value="circle_packing" data-zh="圆堆积几何优化" data-en="Circle Packing">圆堆积几何优化</option>
              <option value="evidence_scoring" data-zh="证据评分校准" data-en="Evidence Scoring">证据评分校准</option>
            </select>
          </div>
          <div class="v54-field">
            <label for="offline" data-zh="文献检索模式" data-en="Literature Mode">文献检索模式</label>
            <select id="offline">
              <option value="true" data-zh="离线种子（秒级）" data-en="Offline Seed (Fast)">离线种子（秒级）</option>
              <option value="false" data-zh="实时联网多源检索" data-en="Live Multi-Source APIs">实时联网多源检索</option>
            </select>
          </div>
        </div>

        <div class="v54-preset-row">
          <span class="v54-preset-label" data-zh="试试示例：" data-en="Try a topic:">试试示例：</span>
          <button type="button" class="v54-chip" data-topic-zh="图增强多智能体科学发现" data-topic-en="Graph-Augmented Multi-Agent Scientific Discovery" onclick="fillTopic(this)" data-zh="图增强多智能体" data-en="Multi-Agent Discovery">图增强多智能体</button>
          <button type="button" class="v54-chip" data-topic-zh="临床随机对照试验中的生存分析稳健性" data-topic-en="Robust Survival Analysis in Clinical RCTs" onclick="fillTopic(this)" data-zh="临床生存分析" data-en="Clinical RCT Survival">临床生存分析</button>
          <button type="button" class="v54-chip" data-topic-zh="基于进化搜索的轻量推理算法优化" data-topic-en="Evolutionary Search for Lightweight Reasoning Algorithms" onclick="fillTopic(this)" data-zh="进化推理优化" data-en="Evolutionary Reasoning">进化推理优化</button>
        </div>

        <div class="v54-pipeline-footer">
          <span class="v54-pipeline-note" data-zh="默认以离线种子运行，稳定快速且不消耗外部额度。" data-en="Defaults to offline seed data for fast, repeatable runs with zero external API cost.">默认以离线种子运行，稳定快速且不消耗外部额度。</span>
          <button type="button" class="v54-btn v54-btn-primary v54-btn-cta-lg" onclick="runPipeline()" data-zh="启动七柱全流程" data-en="Run Full Pipeline">启动七柱全流程</button>
        </div>
      </div>

      <!-- Card 2: Literature & Synthesis -->
      <div class="v54-card" id="card-lit" data-pillars="all,p1,p2">
        <div class="v54-card-top">
          <span class="v54-pill v54-pill-accent" data-zh="P1 · 文献分级" data-en="P1 · Literature Audit">P1 · 文献分级</span>
          <span class="v54-pill v54-pill-green" data-zh="P2 · 假设综合" data-en="P2 · Synthesis">P2 · 假设综合</span>
        </div>
        <h3 data-zh="多源文献查重与证据分级" data-en="Multi-Source Search &amp; GRADE Review">多源文献查重与证据分级</h3>
        <p data-zh="同时查询 OpenAlex、PubMed、arXiv、Semantic Scholar 与 EuropePMC，自动去重、按 GRADE 分级，并提炼可验证的研究假设。" data-en="Queries OpenAlex, PubMed, arXiv, Semantic Scholar, and EuropePMC concurrently, deduplicates results, applies GRADE scoring, and drafts testable hypotheses.">同时查询 OpenAlex、PubMed、arXiv、Semantic Scholar 与 EuropePMC，自动去重、按 GRADE 分级，并提炼可验证的研究假设。</p>
        <div class="v54-field">
          <label for="litq" data-zh="检索关键词" data-en="Search Query">检索关键词</label>
          <input id="litq" value="MAP-Elites evolutionary code discovery LLM"/>
        </div>
        <div class="v54-field">
          <label for="lit_off" data-zh="检索方式" data-en="Source Mode">检索方式</label>
          <select id="lit_off">
            <option value="false" data-zh="实时检索（失败自动回退）" data-en="Live APIs (Auto-Fallback)">实时检索（失败自动回退）</option>
            <option value="true" data-zh="仅使用离线种子" data-en="Offline Seed Only">仅使用离线种子</option>
          </select>
        </div>
        <div class="v54-card-actions">
          <button type="button" class="v54-btn v54-btn-primary" onclick="runLitSearch()" data-zh="检索并分级" data-en="Search &amp; Grade">检索并分级</button>
          <button type="button" class="v54-btn" onclick="runSynthesis()" data-zh="提炼研究假设" data-en="Synthesize Hypotheses">提炼研究假设</button>
        </div>
      </div>

      <!-- Card 3: Sandboxed Simulation -->
      <div class="v54-card" id="card-sim" data-pillars="all,p3">
        <div class="v54-card-top">
          <span class="v54-pill v54-pill-accent" data-zh="P3 · 安全沙箱" data-en="P3 · AST Sandbox">P3 · 安全沙箱</span>
          <span class="v54-pill" data-zh="统计检验" data-en="SciPy Stats">统计检验</span>
        </div>
        <h3 data-zh="沙箱对照仿真与统计检验" data-en="Sandboxed Simulation &amp; Stats">沙箱对照仿真与统计检验</h3>
        <p data-zh="在 AST 安全约束内运行受控实验，自动给出 Welch t、Mann-Whitney、对数秩检验与多重校正结果。" data-en="Runs controlled ablations inside an AST-guarded sandbox and reports Welch t, Mann-Whitney, KM Log-Rank, and BH-FDR statistics.">在 AST 安全约束内运行受控实验，自动给出 Welch t、Mann-Whitney、对数秩检验与多重校正结果。</p>
        <div class="v54-field">
          <label for="sim_tmpl" data-zh="仿真模板" data-en="Simulation Template">仿真模板</label>
          <select id="sim_tmpl">
            <option value="clinical_rct_monte_carlo" data-zh="临床随机对照试验（含生存曲线）" data-en="Clinical RCT Monte Carlo (KM)">临床随机对照试验（含生存曲线）</option>
            <option value="ode_dynamical_system" data-zh="SEIR 动力学微分方程" data-en="SEIR Dynamical System (ODE)">SEIR 动力学微分方程</option>
            <option value="ml_ablation_benchmark" data-zh="机器学习消融对比（Ridge 对 OLS）" data-en="ML Ablation (Ridge vs OLS)">机器学习消融对比（Ridge 对 OLS）</option>
            <option value="network_diffusion_abm" data-zh="无标度网络传播仿真" data-en="Scale-Free Network Diffusion (ABM)">无标度网络传播仿真</option>
          </select>
        </div>
        <div class="v54-field">
          <label for="sim_seed" data-zh="随机种子" data-en="Random Seed">随机种子</label>
          <input id="sim_seed" type="number" value="42"/>
        </div>
        <div class="v54-card-actions">
          <button type="button" class="v54-btn v54-btn-primary" onclick="runSimulate()" data-zh="运行对照仿真" data-en="Run Simulation">运行对照仿真</button>
        </div>
      </div>

      <!-- Card 4: Algorithm Evolution -->
      <div class="v54-card" id="card-evo" data-pillars="all,p4">
        <div class="v54-card-top">
          <span class="v54-pill v54-pill-accent" data-zh="P4 · 多岛进化" data-en="P4 · MAP-Elites">P4 · 多岛进化</span>
          <span class="v54-pill" data-zh="自适应选算子" data-en="UCB1 Bandit">自适应选算子</span>
        </div>
        <h3 data-zh="多岛 MAP-Elites 算法进化" data-en="Multi-Island Algorithm Evolution">多岛 MAP-Elites 算法进化</h3>
        <p data-zh="三座进化岛并行探索，配合质量多样性档案库、UCB1 算子选择与新颖度过滤，持续推高基准得分。" data-en="Three parallel islands combine a quality-diversity SQLite archive, a UCB1 operator bandit, and Jaccard novelty filtering to lift benchmark scores.">三座进化岛并行探索，配合质量多样性档案库、UCB1 算子选择与新颖度过滤，持续推高基准得分。</p>
        <div class="v54-field">
          <label for="evo_bench" data-zh="基准任务" data-en="Benchmark Task">基准任务</label>
          <select id="evo_bench">
            <option value="symbolic_discovery" data-zh="符号规律发现" data-en="Symbolic Discovery">符号规律发现</option>
            <option value="circle_packing" data-zh="圆堆积几何优化" data-en="Circle Packing">圆堆积几何优化</option>
            <option value="evidence_scoring" data-zh="证据评分校准" data-en="Evidence Scoring">证据评分校准</option>
          </select>
        </div>
        <div class="v54-field">
          <label for="evo_gens" data-zh="进化代数（2 至 20）" data-en="Generations (2–20)">进化代数（2 至 20）</label>
          <input id="evo_gens" type="number" value="6" min="2" max="20"/>
        </div>
        <div class="v54-card-actions">
          <button type="button" class="v54-btn v54-btn-primary" onclick="runEvolve()" data-zh="启动多岛进化" data-en="Start Evolution">启动多岛进化</button>
        </div>
      </div>

      <!-- Card 5: Sovereign KB & Run Ledger -->
      <div class="v54-card" id="card-kb" data-pillars="all,p5,sys">
        <div class="v54-card-top">
          <span class="v54-pill v54-pill-accent" data-zh="P5 · 私有知识库" data-en="P5 · Sovereign KB">P5 · 私有知识库</span>
          <span class="v54-pill v54-pill-amber" id="kb-scope-pill" data-zh="运行账本" data-en="Run Ledger">运行账本</span>
        </div>
        <h3 data-zh="运行记录、知识库与环境自检" data-en="Run Ledger, Knowledge Base &amp; Checks">运行记录、知识库与环境自检</h3>
        <p id="kb-card-desc" data-zh="可随时查看历史运行账本。为保护宿主隐私，私有知识库与环境自检仅在本地自部署实例开放。" data-en="Browse saved pipeline runs anytime. For host privacy, private knowledge base search and environment checks are enabled on self-hosted instances only.">可随时查看历史运行账本。为保护宿主隐私，私有知识库与环境自检仅在本地自部署实例开放。</p>
        <div class="v54-field">
          <label for="kbq" data-zh="知识库检索词" data-en="KB Search Term">知识库检索词</label>
          <input id="kbq" value="Knowledge Graph"/>
        </div>
        <div class="v54-card-actions">
          <button type="button" class="v54-btn v54-btn-primary" onclick="listRuns()" data-zh="查看最近运行" data-en="View Recent Runs">查看最近运行</button>
          <div class="v54-btn-row">
            <button type="button" class="v54-btn" data-local-btn="1" onclick="searchKB()"><span data-zh="检索主权库" data-en="Search KB">检索主权库</span><span class="v54-btn-lock" data-lock-badge aria-hidden="true">&#128274;</span></button>
            <button type="button" class="v54-btn" data-local-btn="1" onclick="checkKBStats()"><span data-zh="主权库统计" data-en="KB Stats">主权库统计</span><span class="v54-btn-lock" data-lock-badge aria-hidden="true">&#128274;</span></button>
          </div>
          <div class="v54-btn-row">
            <button type="button" class="v54-btn" data-local-btn="1" onclick="linkKBGraph()"><span data-zh="图谱桥接" data-en="Link Graph">图谱桥接</span><span class="v54-btn-lock" data-lock-badge aria-hidden="true">&#128274;</span></button>
            <button type="button" class="v54-btn" data-local-btn="1" onclick="checkDoctor()"><span data-zh="环境自检" data-en="System Check">环境自检</span><span class="v54-btn-lock" data-lock-badge aria-hidden="true">&#128274;</span></button>
          </div>
        </div>
      </div>
    </section>

    <!-- Theme-Adapted Console Output -->
    <section class="v54-terminal" aria-label="Live Run Output">
      <div class="v54-terminal-bar">
        <div class="v54-terminal-left">
          <span class="v54-traffic-lights" aria-hidden="true">
            <span class="v54-traffic-dot v54-traffic-dot--red"></span>
            <span class="v54-traffic-dot v54-traffic-dot--amber"></span>
            <span class="v54-traffic-dot v54-traffic-dot--green"></span>
          </span>
          <span class="v54-terminal-title" data-zh="实时运行结果" data-en="Live Run Output">实时运行结果</span>
        </div>
        <div class="v54-terminal-right">
          <span id="status" class="v54-pill v54-tabular">就绪</span>
          <button type="button" id="copy-btn" class="v54-btn v54-btn-inline" onclick="copyOutput()" data-zh="复制 JSON" data-en="Copy JSON">复制 JSON</button>
        </div>
      </div>
      <div id="out-summary" class="v54-out-summary is-hidden" aria-live="polite"></div>
      <pre id="out" class="v54-terminal-body v54-tabular">就绪。点击上方任意模块即可运行并查看结果。</pre>
    </section>

    <footer class="v54-ws-footer">
      <span data-zh="via54Lab · 本地优先的主权科研工作台 · 开源免费自部署" data-en="via54Lab · Local-first autonomous research workbench · Open-source &amp; self-hostable">via54Lab · 本地优先的主权科研工作台 · 开源免费自部署</span>
      <span style="display:inline-flex;gap:14px;">
        <a href="https://github.com/veawho/via54SciForge" target="_blank" rel="noopener" data-zh="GitHub 仓库" data-en="GitHub Repo">GitHub 仓库</a>
        <a id="footer-home-link" href="/index/?theme=light" data-zh="返回 via54Lab 官网" data-en="Back to via54Lab">返回 via54Lab 官网</a>
      </span>
    </footer>
  </main>

  <!-- Right Inspector & Telemetry Rail -->
  <aside class="v54-inspector" aria-label="Pillar Inspector and Telemetry">
    <div class="v54-insp-card">
      <div class="v54-card-top">
        <h4 class="v54-insp-title" data-zh="支柱说明" data-en="Pillar Inspector">支柱说明</h4>
        <span class="v54-pill v54-pill-accent v54-mono" id="insp-badge">ALL · 7</span>
      </div>
      <div class="v54-insp-heading" id="insp-title">全部七柱自主科研矩阵</div>
      <p class="v54-insp-desc" id="insp-desc">点选左侧任意支柱即可高亮对应操作并查看接口详情。</p>
      <div class="v54-ep-static">
        <span data-zh="对应接口" data-en="Endpoint">对应接口</span>
        <span id="insp-ep">/api/v1/pipeline/run</span>
      </div>
    </div>

    <div class="v54-insp-card">
      <div class="v54-card-top">
        <h4 class="v54-insp-title" data-zh="在线接口" data-en="Live Endpoints">在线接口</h4>
        <button type="button" class="v54-btn v54-btn-inline v54-btn-ink" onclick="callApi('api/v1/health')" data-zh="检测连通性" data-en="Ping Health">检测连通性</button>
      </div>
      <ul class="v54-ep-list">
        <li><button type="button" class="v54-ep-btn" onclick="callApi('api/v1/health')"><span class="v54-ep-path">GET /api/v1/health</span><span class="v54-ep-tag v54-ep-tag--live" data-tag="live" data-zh="在线" data-en="Live">在线</span></button></li>
        <li><button type="button" class="v54-ep-btn" onclick="listRuns()"><span class="v54-ep-path">GET /api/v1/runs</span><span class="v54-ep-tag v54-ep-tag--live" data-tag="live" data-zh="在线" data-en="Live">在线</span></button></li>
        <li><button type="button" class="v54-ep-btn" onclick="selectPillar('p1')"><span class="v54-ep-path">POST /api/v1/lit/search</span><span class="v54-ep-tag v54-ep-tag--live" data-tag="live" data-zh="在线" data-en="Live">在线</span></button></li>
        <li><button type="button" class="v54-ep-btn" onclick="selectPillar('p3')"><span class="v54-ep-path">POST /api/v1/simulate</span><span class="v54-ep-tag v54-ep-tag--live" data-tag="live" data-zh="在线" data-en="Live">在线</span></button></li>
        <li><button type="button" class="v54-ep-btn" onclick="selectPillar('p4')"><span class="v54-ep-path">POST /api/v1/evolve</span><span class="v54-ep-tag v54-ep-tag--live" data-tag="live" data-zh="在线" data-en="Live">在线</span></button></li>
        <li><button type="button" class="v54-ep-btn" onclick="selectPillar('pipeline')"><span class="v54-ep-path">POST /api/v1/pipeline/run</span><span class="v54-ep-tag v54-ep-tag--live" data-tag="live" data-zh="在线" data-en="Live">在线</span></button></li>
        <li><button type="button" class="v54-ep-btn" onclick="checkDoctor()"><span class="v54-ep-path">GET /api/v1/doctor</span><span class="v54-ep-tag v54-ep-tag--local" data-tag="local" data-zh="本地" data-en="Local">本地</span></button></li>
        <li><button type="button" class="v54-ep-btn" onclick="searchKB()"><span class="v54-ep-path">POST /api/v1/kb/search</span><span class="v54-ep-tag v54-ep-tag--local" data-tag="local" data-zh="本地" data-en="Local">本地</span></button></li>
      </ul>
    </div>

    <div class="v54-insp-card">
      <h4 class="v54-insp-title" data-zh="调用记录" data-en="Telemetry Log">调用记录</h4>
      <div id="telemetry-log" class="v54-log-list v54-tabular">
        <div class="v54-log-row" data-empty-log="1"><span data-zh="等待操作" data-en="Waiting">等待操作</span><span>-- ms</span></div>
      </div>
    </div>
  </aside>
</div>

<!-- Mobile Bottom Tab Bar -->
<nav class="v54-mobile-nav" aria-label="Mobile Navigation Bar">
  <button type="button" class="v54-mobile-nav-item is-active" data-pillar="all" onclick="selectPillar('all')"><span class="v54-mobile-code">ALL</span><span data-zh="总览" data-en="All">总览</span></button>
  <button type="button" class="v54-mobile-nav-item" data-pillar="pipeline" onclick="selectPillar('pipeline')"><span class="v54-mobile-code">E2E</span><span data-zh="全流程" data-en="Run">全流程</span></button>
  <button type="button" class="v54-mobile-nav-item" data-pillar="p3" onclick="selectPillar('p3')"><span class="v54-mobile-code">P3</span><span data-zh="仿真" data-en="Sim">仿真</span></button>
  <button type="button" class="v54-mobile-nav-item" data-pillar="p4" onclick="selectPillar('p4')"><span class="v54-mobile-code">P4</span><span data-zh="进化" data-en="Evolve">进化</span></button>
  <button type="button" class="v54-mobile-nav-item" data-pillar="sys" onclick="selectPillar('sys')"><span class="v54-mobile-code">SYS</span><span data-zh="记录" data-en="Runs">记录</span></button>
</nav>

<script>
var IS_LOCAL_HOST = /^(localhost|127\.0\.0\.1|0\.0\.0\.0|\d+\.\d+\.\d+\.\d+|.*\.ts\.net)$/i.test(window.location.hostname || '');

var PILLAR_META = {
  all: {
    code: 'ALL · 7',
    zh: { title: '全部七柱自主科研矩阵', desc: '从多源文献查重、假设提炼、沙箱对照仿真、多岛进化、私有知识库图谱，到双语论文与 12 页演示稿，一处操作即可串联全流程。' },
    en: { title: 'All 7 Autonomous Research Pillars', desc: 'One clean workspace connecting literature audits, hypothesis synthesis, sandboxed simulations, multi-island evolution, graph linking, bilingual papers, and 12-slide decks.' },
    ep: '/api/v1/pipeline/run'
  },
  pipeline: {
    code: 'E2E · 7',
    zh: { title: '端到端七柱全流程', desc: '按顺序执行七个阶段，自动记录 SQLite 运行账本，核验全部引证来源，并导出 HTML、DOCX 与 12 页 PPTX。' },
    en: { title: 'End-to-End 7-Pillar Pipeline', desc: 'Runs all seven stages in sequence with persistent run history, citation grounding checks, and HTML, DOCX, and 12-slide PPTX outputs.' },
    ep: '/api/v1/pipeline/run'
  },
  p1: {
    code: 'P1 · LIT',
    zh: { title: '第一柱：多源文献检索与核验', desc: '并发检索 OpenAlex、PubMed、arXiv、Semantic Scholar 与 EuropePMC，完成去重、PRISMA 计数和 GRADE 证据评级。' },
    en: { title: 'Pillar 1: Literature & Evidence Audit', desc: 'Searches OpenAlex, PubMed, arXiv, Semantic Scholar, and EuropePMC concurrently with deduplication, PRISMA counts, and GRADE scoring.' },
    ep: '/api/v1/lit/search'
  },
  p2: {
    code: 'P2 · SYN',
    zh: { title: '第二柱：研究假设与方法综合', desc: '基于核验后的文献集合，提炼研究缺口、核心矛盾与可检验的实验假设。' },
    en: { title: 'Pillar 2: Active Hypothesis Synthesis', desc: 'Synthesizes research gaps, conflicting evidence, and testable experimental propositions from verified papers.' },
    ep: '/api/v1/research'
  },
  p3: {
    code: 'P3 · SIM',
    zh: { title: '第三柱：沙箱对照仿真', desc: '内置临床 RCT 生存分析、SEIR 微分方程、Ridge 消融和无标度网络传播模板，自动完成统计检验与多重校正。' },
    en: { title: 'Pillar 3: Sandboxed Simulation', desc: 'Runs AST-guarded templates (RCT + KM, SEIR ODE, Ridge vs OLS, Scale-Free ABM) with Welch t, Mann-Whitney, Log-Rank, and BH-FDR tests.' },
    ep: '/api/v1/simulate'
  },
  p4: {
    code: 'P4 · EVO',
    zh: { title: '第四柱：多岛算法进化', desc: '三岛并行的 MAP-Elites 质量多样性档案库，结合 UCB1 算子选择与 Jaccard 新颖度过滤持续优化目标分数。' },
    en: { title: 'Pillar 4: Multi-Island Evolution', desc: 'Three-island MAP-Elites archive in SQLite paired with a UCB1 operator bandit and Jaccard novelty filter.' },
    ep: '/api/v1/evolve'
  },
  p5: {
    code: 'P5 · KB',
    zh: { title: '第五柱：私有知识库与图谱桥接', desc: '以只读模式（?mode=ro）检索私有知识库并执行 HippoRAG2 个性化 PageRank 图谱关联。公网演示默认屏蔽宿主路径。' },
    en: { title: 'Pillar 5: Sovereign KB & Graph Link', desc: 'Read-only (?mode=ro) FTS5 search and Personalized PageRank graph linking across private knowledge bases. Shielded on public demo hosts.' },
    ep: '/api/v1/kb/search'
  },
  p6: {
    code: 'P6 · WRT',
    zh: { title: '第六柱：双语论文与自动审稿', desc: '基于可核验引证生成中英文 IMRaD 论文草稿，并自动执行引证一致性检查与审稿意见生成。' },
    en: { title: 'Pillar 6: Bilingual Paper & Review', desc: 'Produces grounded Chinese and English IMRaD drafts with automated citation audit checks and peer-review feedback.' },
    ep: '/api/v1/pipeline/run'
  },
  p7: {
    code: 'P7 · DEL',
    zh: { title: '第七柱：交互报告与演示文稿', desc: '同步导出交互式 HTML 报告、Word DOCX 论文稿以及 12 页排版完整的 PPTX 汇报稿。' },
    en: { title: 'Pillar 7: HTML, DOCX & 12-Slide Deck', desc: 'Exports an interactive HTML report, a Word DOCX manuscript, and a formatted 12-slide PowerPoint presentation.' },
    ep: '/api/v1/pipeline/run'
  },
  sys: {
    code: 'SYS · RUN',
    zh: { title: '运行记录与环境自检', desc: '查看已保存的历史任务账本；本地自部署实例还可运行完整环境自检。' },
    en: { title: 'Runs & Environment Diagnostics', desc: 'Browse persisted pipeline runs; self-hosted instances also unlock full local environment diagnostics.' },
    ep: '/api/v1/runs'
  }
};

var I18N = {
  zh: {
    pageTitle: 'via54SciForge · 自主科研工作台',
    readyStatus: '就绪',
    readyBody: '就绪。点击上方任意模块即可运行并查看结果。',
    kpiReadyEp: '已就绪',
    kpiReadyHealth: '在线服务就绪',
    kpiThemeLight: '浅色外观',
    kpiThemeDark: '深色外观',
    runningPrefix: '正在运行 ',
    executingPrefix: '正在请求 ',
    succeeded: '请求成功',
    copied: '已复制',
    localShielded: '仅本地开放 · 403',
    localShieldedShort: '受保护端点',
    localShieldedNotice: '公网演示已为安全屏蔽宿主自检与私有知识库。如需完整功能，请拉取开源仓库在本地运行。',
    localShieldedLink: '前往 GitHub 部署完整版 →',
    serverErr: '服务返回 ',
    netErr: '网络或解析异常',
    errorPill: '请求失败',
    sumStatus: '状态',
    sumPapers: '文献数',
    sumGrade: '证据等级',
    sumImprove: '性能提升',
    sumRuns: '记录数',
    sumTemplate: '仿真模板',
    sumStages: '完成阶段',
    sumSlides: '幻灯片页数',
    sumTopic: '主题',
    sumService: '服务',
    sumVersion: '版本',
    sumTime: '耗时',
    sumEndpoint: '接口'
  },
  en: {
    pageTitle: 'via54SciForge · Autonomous Research Workbench',
    readyStatus: 'Ready',
    readyBody: 'Ready. Pick any module above to run a request and inspect the output.',
    kpiReadyEp: 'Idle',
    kpiReadyHealth: 'Service Online',
    kpiThemeLight: 'Light Mode',
    kpiThemeDark: 'Dark Mode',
    runningPrefix: 'Running ',
    executingPrefix: 'Calling ',
    succeeded: 'Request Succeeded',
    copied: 'Copied',
    localShielded: 'Local Only · 403',
    localShieldedShort: 'Protected Endpoint',
    localShieldedNotice: 'For security, host diagnostics and private knowledge base endpoints are disabled on this public demo. Run the open-source repo locally for full access.',
    localShieldedLink: 'Self-host from GitHub →',
    serverErr: 'Server returned ',
    netErr: 'Network or parse error',
    errorPill: 'Error',
    sumStatus: 'Status',
    sumPapers: 'Papers',
    sumGrade: 'GRADE',
    sumImprove: 'Improvement',
    sumRuns: 'Runs',
    sumTemplate: 'Template',
    sumStages: 'Stages',
    sumSlides: 'Slides',
    sumTopic: 'Topic',
    sumService: 'Service',
    sumVersion: 'Version',
    sumTime: 'Latency',
    sumEndpoint: 'Endpoint'
  }
};

var activePillar = 'all';
var viewMode = 'all';
var apiCallCount = 0;
var hasUserOutput = false;
var topicTouched = false;
var DEFAULT_TOPICS = {
  zh: '图增强多智能体科学发现',
  en: 'Graph-Augmented Multi-Agent Scientific Discovery'
};

function currentLang() {
  return (document.documentElement.getAttribute('data-v54lang') === 'en') ? 'en' : 'zh';
}

function currentTheme() {
  return (document.documentElement.getAttribute('data-theme') === 'dark') ? 'dark' : 'light';
}

function tr(key) {
  var dict = I18N[currentLang()] || I18N.zh;
  return dict[key] || key;
}

function syncPortalLinks() {
  var lang = currentLang();
  var theme = currentTheme();
  var href = (lang === 'en' ? '/index/en/' : '/index/') + '?theme=' + encodeURIComponent(theme);
  ['nav-home-link', 'drawer-home-link', 'footer-home-link'].forEach(function (id) {
    var el = document.getElementById(id);
    if (el) el.setAttribute('href', href);
  });
}

function syncLocalOnlyControls() {
  var docsNav = document.getElementById('nav-docs-link');
  var docsDrawer = document.getElementById('drawer-docs-link');
  if (docsNav) docsNav.classList.toggle('is-hidden', !IS_LOCAL_HOST);
  if (docsDrawer) docsDrawer.classList.toggle('is-hidden', !IS_LOCAL_HOST);
  document.querySelectorAll('[data-lock-badge]').forEach(function (el) {
    el.classList.toggle('is-hidden', IS_LOCAL_HOST);
  });
  document.querySelectorAll('[data-tag="local"]').forEach(function (el) {
    if (IS_LOCAL_HOST) {
      el.className = 'v54-ep-tag v54-ep-tag--live';
      el.setAttribute('data-zh', '在线');
      el.setAttribute('data-en', 'Live');
      el.textContent = currentLang() === 'en' ? 'Live' : '在线';
    }
  });
}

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
    kpiTheme.textContent = (theme === 'dark') ? tr('kpiThemeDark') : tr('kpiThemeLight');
  }
  syncPortalLinks();
}

function setTheme(theme) {
  var next = (theme === 'dark') ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', next);
  document.documentElement.style.colorScheme = next;
  try { localStorage.setItem('via54_theme', next); } catch (e) {}
  syncThemeUi(next);
}

function setLang(lang) {
  var next = (lang === 'en') ? 'en' : 'zh';
  document.documentElement.lang = (next === 'zh') ? 'zh-CN' : 'en';
  document.documentElement.setAttribute('data-v54lang', next);
  try { localStorage.setItem('via54_lang', next); } catch (e) {}
  document.title = I18N[next].pageTitle;

  var zhBtn = document.getElementById('lang-btn-zh');
  var enBtn = document.getElementById('lang-btn-en');
  if (zhBtn) { zhBtn.classList.toggle('is-active', next === 'zh'); zhBtn.setAttribute('aria-pressed', String(next === 'zh')); }
  if (enBtn) { enBtn.classList.toggle('is-active', next === 'en'); enBtn.setAttribute('aria-pressed', String(next === 'en')); }

  document.querySelectorAll('[data-zh][data-en]').forEach(function (el) {
    el.textContent = el.getAttribute(next === 'en' ? 'data-en' : 'data-zh');
  });

  if (!hasUserOutput) {
    var statusEl = document.getElementById('status');
    var outEl = document.getElementById('out');
    var kpiEp = document.getElementById('kpi-endpoint');
    var kpiHealth = document.getElementById('kpi-health');
    if (statusEl) statusEl.textContent = tr('readyStatus');
    if (outEl) outEl.textContent = tr('readyBody');
    if (kpiEp) kpiEp.textContent = tr('kpiReadyEp');
    if (kpiHealth) kpiHealth.textContent = tr('kpiReadyHealth');
  }
  if (!topicTouched) {
    var topicEl = document.getElementById('topic');
    if (topicEl) topicEl.value = DEFAULT_TOPICS[next];
  }

  syncThemeUi(currentTheme());
  applyPillarState();
}

function fillTopic(btn) {
  var topicInput = document.getElementById('topic');
  if (!topicInput || !btn) return;
  var val = btn.getAttribute(currentLang() === 'en' ? 'data-topic-en' : 'data-topic-zh');
  if (val) {
    topicInput.value = val;
    topicInput.focus();
  }
}

function openRunsView() {
  selectPillar('sys');
  listRuns();
}

function toggleMobileDrawer(force) {
  var drawer = document.getElementById('v54MobileDrawer');
  var btn = document.getElementById('v54NavToggle');
  if (!drawer || !btn) return;
  var open = (typeof force === 'boolean') ? force : !drawer.classList.contains('is-open');
  drawer.classList.toggle('is-open', open);
  btn.setAttribute('aria-expanded', String(open));
  btn.innerHTML = open ? '&#10005;' : '&#9776;';
}

function applyPillarState() {
  var meta = PILLAR_META[activePillar] || PILLAR_META.all;
  var localized = meta[currentLang()] || meta.zh;
  document.querySelectorAll('[data-pillar]').forEach(function (btn) {
    btn.classList.toggle('is-active', btn.getAttribute('data-pillar') === activePillar);
  });
  var kpiPillar = document.getElementById('kpi-pillar');
  var inspBadge = document.getElementById('insp-badge');
  var inspTitle = document.getElementById('insp-title');
  var inspDesc = document.getElementById('insp-desc');
  var inspEp = document.getElementById('insp-ep');
  if (kpiPillar) kpiPillar.textContent = meta.code;
  if (inspBadge) inspBadge.textContent = meta.code;
  if (inspTitle) inspTitle.textContent = localized.title;
  if (inspDesc) inspDesc.textContent = localized.desc;
  if (inspEp) inspEp.textContent = meta.ep;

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

function renderSummary(items, noticeText) {
  var box = document.getElementById('out-summary');
  if (!box) return;
  box.innerHTML = '';
  if (noticeText) {
    var notice = document.createElement('div');
    notice.className = 'v54-sum-notice';
    var msg = document.createElement('span');
    msg.textContent = noticeText;
    var link = document.createElement('a');
    link.href = 'https://github.com/veawho/via54SciForge';
    link.target = '_blank';
    link.rel = 'noopener';
    link.textContent = tr('localShieldedLink');
    notice.appendChild(msg);
    notice.appendChild(link);
    box.appendChild(notice);
  }
  (items || []).forEach(function (pair) {
    if (pair[1] === undefined || pair[1] === null || pair[1] === '') return;
    var chip = document.createElement('div');
    chip.className = 'v54-sum-item v54-tabular';
    var k = document.createElement('span');
    k.className = 'v54-sum-key';
    k.textContent = pair[0];
    var v = document.createElement('span');
    v.className = 'v54-sum-val';
    v.textContent = String(pair[1]);
    chip.appendChild(k);
    chip.appendChild(v);
    box.appendChild(chip);
  });
  box.classList.toggle('is-hidden', box.children.length === 0);
}

function extractSummary(url, data, elapsed) {
  var items = [[tr('sumEndpoint'), '/' + url], [tr('sumTime'), elapsed + ' ms']];
  if (!data || typeof data !== 'object') return items;
  if (data.status) items.push([tr('sumStatus'), data.status]);
  if (data.service) items.push([tr('sumService'), data.service]);
  if (data.version) items.push([tr('sumVersion'), data.version]);
  if (Array.isArray(data.papers)) items.push([tr('sumPapers'), data.papers.length]);
  if (data.grade && data.grade.overall_rating) items.push([tr('sumGrade'), data.grade.overall_rating]);
  if (data.resolved_template) items.push([tr('sumTemplate'), data.resolved_template]);
  if (typeof data.improvement_pct === 'number') items.push([tr('sumImprove'), '+' + data.improvement_pct.toFixed(1) + '%']);
  if (data.evolution && typeof data.evolution.improvement_pct === 'number') items.push([tr('sumImprove'), '+' + data.evolution.improvement_pct.toFixed(1) + '%']);
  if (data.stage_statuses && typeof data.stage_statuses === 'object') {
    var vals = Object.keys(data.stage_statuses).map(function (k) { return data.stage_statuses[k]; });
    var done = vals.filter(function (v) { return v === 'completed'; }).length;
    items.push([tr('sumStages'), done + ' / ' + vals.length]);
  }
  if (data.slides && typeof data.slides.slide_count === 'number') items.push([tr('sumSlides'), data.slides.slide_count]);
  if (Array.isArray(data.runs)) items.push([tr('sumRuns'), data.runs.length]);
  return items;
}

function appendTelemetry(method, url, statusLabel, ms, kind) {
  var log = document.getElementById('telemetry-log');
  if (!log) return;
  if (log.firstChild && log.firstChild.getAttribute && log.firstChild.getAttribute('data-empty-log') === '1') {
    log.innerHTML = '';
  }
  var row = document.createElement('div');
  row.className = 'v54-log-row' + (kind ? ' v54-log-row--' + kind : '');
  var left = document.createElement('span');
  left.textContent = method + ' /' + url.replace(/^api\/v1\//, '');
  var right = document.createElement('span');
  right.textContent = statusLabel + ' · ' + ms + ' ms';
  row.appendChild(left);
  row.appendChild(right);
  log.insertBefore(row, log.firstChild);
  while (log.children.length > 8) {
    log.removeChild(log.lastChild);
  }
}

async function callApi(url, method, body) {
  if (method === undefined) method = 'GET';
  if (body === undefined) body = null;
  hasUserOutput = true;

  var statusEl = document.getElementById('status');
  var outEl = document.getElementById('out');
  var kpiEp = document.getElementById('kpi-endpoint');
  var kpiHttp = document.getElementById('kpi-http');
  var kpiHealth = document.getElementById('kpi-health');
  var kpiLat = document.getElementById('kpi-latency');
  var kpiMethod = document.getElementById('kpi-method');
  var kpiCalls = document.getElementById('kpi-calls');

  if (statusEl) {
    statusEl.textContent = tr('runningPrefix') + '/' + url.replace(/^api\/v1\//, '') + '...';
    statusEl.className = 'v54-pill v54-pill-amber v54-tabular';
  }
  if (outEl) outEl.textContent = tr('executingPrefix') + method + ' /' + url + ' ...';
  if (kpiEp) kpiEp.textContent = '/' + url;
  if (kpiMethod) kpiMethod.textContent = method;

  var t0 = (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
  try {
    var opts = { method: method, headers: { 'Content-Type': 'application/json' } };
    if (body) opts.body = JSON.stringify(body);
    var res = await fetch(url, opts);
    var rawText = await res.text();
    var t1 = (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
    var elapsed = Math.max(1, Math.round(t1 - t0));
    apiCallCount += 1;

    if (res.status === 403) {
      var shieldedPayload = {
        status: 403,
        endpoint: '/' + url,
        scope: 'self-hosted-only',
        message: tr('localShieldedNotice'),
        repo: 'https://github.com/veawho/via54SciForge'
      };
      if (statusEl) {
        statusEl.textContent = tr('localShielded');
        statusEl.className = 'v54-pill v54-pill-amber v54-tabular';
      }
      if (outEl) outEl.textContent = JSON.stringify(shieldedPayload, null, 2);
      renderSummary([[tr('sumEndpoint'), '/' + url], [tr('sumTime'), elapsed + ' ms']], tr('localShieldedNotice'));
      if (kpiHttp) kpiHttp.textContent = '403';
      if (kpiHealth) { kpiHealth.textContent = tr('localShieldedShort'); kpiHealth.className = 'v54-kpi-delta is-warn'; }
      if (kpiLat) kpiLat.textContent = elapsed + ' ms';
      if (kpiCalls) kpiCalls.textContent = String(apiCallCount);
      appendTelemetry(method, url, '403', elapsed, 'warn');
      return;
    }

    var parsed = null;
    try { parsed = JSON.parse(rawText); } catch (jsonErr) { parsed = null; }

    if (statusEl) {
      statusEl.textContent = 'HTTP ' + res.status;
      statusEl.className = 'v54-pill v54-tabular ' + (res.ok ? 'v54-pill-green' : 'v54-pill-red');
    }
    if (outEl) outEl.textContent = parsed ? JSON.stringify(parsed, null, 2) : rawText;
    renderSummary(extractSummary(url, parsed, elapsed), null);

    if (kpiHttp) kpiHttp.textContent = 'HTTP ' + res.status;
    if (kpiHealth) {
      kpiHealth.textContent = res.ok ? tr('succeeded') : (tr('serverErr') + res.status);
      kpiHealth.className = 'v54-kpi-delta ' + (res.ok ? 'is-up' : 'is-down');
    }
    if (kpiLat) kpiLat.textContent = elapsed + ' ms';
    if (kpiCalls) kpiCalls.textContent = String(apiCallCount);
    appendTelemetry(method, url, String(res.status), elapsed, res.ok ? 'ok' : 'err');
  } catch (err) {
    var te = (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
    var errMs = Math.max(1, Math.round(te - t0));
    apiCallCount += 1;
    if (statusEl) {
      statusEl.textContent = tr('errorPill');
      statusEl.className = 'v54-pill v54-pill-red v54-tabular';
    }
    if (outEl) outEl.textContent = String(err);
    renderSummary([[tr('sumEndpoint'), '/' + url], [tr('sumTime'), errMs + ' ms']], null);
    if (kpiHttp) kpiHttp.textContent = 'ERR';
    if (kpiHealth) { kpiHealth.textContent = tr('netErr'); kpiHealth.className = 'v54-kpi-delta is-down'; }
    if (kpiLat) kpiLat.textContent = errMs + ' ms';
    if (kpiCalls) kpiCalls.textContent = String(apiCallCount);
    appendTelemetry(method, url, 'ERR', errMs, 'err');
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
      if (statusEl) {
        statusEl.textContent = tr('copied');
        statusEl.className = 'v54-pill v54-pill-green v54-tabular';
      }
    }).catch(function () {});
  }
}

(function initWorkbench(){
  var topicEl = document.getElementById('topic');
  if (topicEl) {
    topicEl.addEventListener('input', function () { topicTouched = true; });
  }
  syncLocalOnlyControls();
  syncThemeUi(currentTheme());
  setLang(currentLang());
})();
</script>
</body>
</html>"""

def create_app(config: Optional[SciForgeConfig] = None) -> FastAPI:
    cfg = config or SciForgeConfig.load()
    root_path = os.environ.get("VIA54_ROOT_PATH", "")
    app = FastAPI(title="via54SciForge API", version=__version__, root_path=root_path)

    from via54sciforge.interfaces.routers import create_system_router

    app.include_router(create_system_router())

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
