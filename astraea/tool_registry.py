"""
================================================================================
 🌐 Astraea-RAG | tool_registry.py — Pluggable Tool Registry
================================================================================
 Author : Lorenz Pulgar  |  github.com/Lorenzpulgar
 License: MIT

 Add any LangChain-compatible tool here and it will automatically be available
 to the 'search_worker' node in the agent graph.
================================================================================
"""

from __future__ import annotations
from typing import List
from langchain_core.tools import BaseTool


def get_registered_tools() -> List[BaseTool]:
    """
    Returns the list of tools available to the Search Worker.

    Add or remove tools here — the agent graph picks them up automatically.
    No graph rewiring needed.
    """
    tools: List[BaseTool] = []

    # ── DuckDuckGo Web Search ────────────────────────────────────────────────
    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        tools.append(DuckDuckGoSearchRun())
        print("[ToolRegistry] ✅ DuckDuckGoSearchRun registered")
    except (ImportError, Exception) as e:
        # Standard error messaging for better debugging in the console
        print(f"[ToolRegistry] ⚠️  DuckDuckGo check failed: {e}")

    # ── Wikipedia ────────────────────────────────────────────────────────────
    try:
        from langchain_community.tools import WikipediaQueryRun
        from langchain_community.utilities import WikipediaAPIWrapper
        tools.append(WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=2)))
        print("[ToolRegistry] ✅ WikipediaQueryRun registered")
    except ImportError:
        print("[ToolRegistry] ⚠️  wikipedia not installed — skipping Wikipedia tool")

    # ─────────────────────────────────────────────────────────────────────────
    # ADD YOUR OWN TOOLS HERE — any LangChain BaseTool subclass works:
    #
    # from my_tools import MyCustomTool
    # tools.append(MyCustomTool())
    # ─────────────────────────────────────────────────────────────────────────

    if not tools:
        print("[ToolRegistry] ⚠️  No tools registered. Search worker will use fallback reasoning.")

    return tools
