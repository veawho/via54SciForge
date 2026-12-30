"""System capabilities & health APIRouter for via54SciForge."""

from __future__ import annotations

import importlib.util
from fastapi import APIRouter

from via54sciforge import __version__


def _has_pkg(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def create_system_router() -> APIRouter:
    router = APIRouter(prefix="/api/v1/system", tags=["system"])

    @router.get("/capabilities")
    def system_capabilities():
        return {
            "service": "via54sciforge",
            "version": __version__,
            "modular_routers": ["system"],
            "optional_backends": {
                "docling": _has_pkg("docling"),
                "mineru": _has_pkg("mineru") or _has_pkg("magic_pdf"),
                "fastmcp": _has_pkg("mcp"),
            },
        }

    return router
