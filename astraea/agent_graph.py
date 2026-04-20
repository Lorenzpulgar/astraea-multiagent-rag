"""
================================================================================
 🌐 Astraea-RAG | agent_graph.py — Generic LangGraph Multi-Agent Orchestrator
================================================================================
 Author : Lorenz Pulgar  |  github.com/Lorenzpulgar
 License: MIT

 Architecture — Supervisor / Worker pattern:
   ┌──────────────────────────────────────────────────┐
   │                  SUPERVISOR NODE                  │
   │  Routes the query to the best specialised Worker  │
   └──────────┬──────────────┬──────────────┬─────────┘
              │              │              │
        ┌─────▼────┐  ┌──────▼────┐  ┌────▼──────┐
        │  WORKER  │  │  WORKER   │  │  WORKER   │
        │  (RAG)   │  │ (Search)  │  │ (Reason)  │
        └─────┬────┘  └──────┬────┘  └────┬──────┘
              └──────────────┴─────────────┘
                             │
                       ┌─────▼──────┐
                       │  RESPONSE  │
                       │  Composer  │
                       └────────────┘

 Design Decisions:
   ‣ TypedDict state  — single source of truth flowing through all nodes
   ‣ Conditional edges — let the Supervisor choose worker dynamically
   ‣ No hardcoded tools — register tools externally via tool_registry.py
   ‣ Groq (llama-3.1) for speed; swap model_name for any LangChain LLM
================================================================================
"""

from __future__ import annotations
import os
from typing import TypedDict, Annotated, List, Literal

from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq
from langchain_core.language_models.fake import FakeListLLM
from langgraph.graph import StateGraph, START, END

from .tool_registry import get_registered_tools
from .rag_pipeline import retrieve_context


# ────────────────────────────────────────────────────────────────────────────
# 1. SHARED STATE SCHEMA
# ────────────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    """Single state object flowing through the entire graph."""
    messages:      List[BaseMessage]   # Full conversation history
    query:         str                 # Raw user query
    worker_route:  str                 # Which worker the supervisor chose
    rag_context:   str                 # Retrieved document chunks
    final_answer:  str                 # Composed answer


# ────────────────────────────────────────────────────────────────────────────
# 2. LLM FACTORY  (swap here for any provider)
# ────────────────────────────────────────────────────────────────────────────

def _build_llm():
    api_key = os.getenv("GROQ_API_KEY", "")
    if api_key.startswith("gsk_"):
        print("[Astraea] 🚀 Connected to Groq (llama-3.1-8b-instant)")
        return ChatGroq(
            api_key=api_key,
            model_name="llama-3.1-8b-instant",
            temperature=0.1,
            max_tokens=512,
        )
    print("[Astraea] ⚠️  No GROQ_API_KEY found — using FakeLLM for offline testing.")
    return FakeListLLM(responses=[
        "Based on the retrieved context, the answer is clearly documented in the knowledge base.",
        "The query requires external search. Here is a synthesised answer from available sources.",
        "After reasoning step-by-step, the conclusion is that the system is operating normally.",
    ])

llm = _build_llm()


# ────────────────────────────────────────────────────────────────────────────
# 3. SUPERVISOR NODE — classifies and routes the query
# ────────────────────────────────────────────────────────────────────────────

SUPERVISOR_PROMPT = """You are an expert query router for a multi-agent system.
System Capability: Multilingual (supports English and Spanish).

Decision Logic:
1. "rag"    -> If the question is specifically about Generative AI tools, definitions, or use cases COVERED IN OUR KNOWLEDGE BASE (e.g., ChatGPT, Midjourney, GenAI definitions, productivity tools mentioned).
2. "search" -> If the question is about GENERAL WORLD KNOWLEDGE, current events, or technical topics NOT in our specific GenAI docs (e.g., "how do web pages work", "who is the president", "latest news").
3. "reason" -> If the question requires MATH, LOGIC, or complex step-by-step reasoning.

Examples:
Query: "¿Qué es la IA generativa?" -> rag
Query: "¿Qué son las páginas web?" -> search (General tech knowledge, not specific to our GenAI docs)
Query: "Who won the Oscar for best movie in 2024?" -> search (Real-time/External)
Query: "If I have 5 text-to-video tools and I buy 2 more, how many?" -> reason (Math)
Query: "Tell me about Luma Dream Machine" -> rag (Specifically in our docs)

Respond with ONLY the route name (one word, lowercase)."""


def node_supervisor(state: AgentState) -> AgentState:
    """Classifies the query and writes the chosen route to state."""
    response = llm.invoke([
        SystemMessage(content=SUPERVISOR_PROMPT),
        HumanMessage(content=state["query"]),
    ])
    # Clean output: lower, strip, and remove any trailing punctuation
    route = response.content.strip().lower().replace(".", "").replace("!", "")
    
    # Ensure it is a valid route
    valid_routes = {"rag", "search", "reason"}
    if route not in valid_routes:
        # Check if the valid route is contained in the response (fallback for chatty LLMs)
        for r in valid_routes:
            if r in route:
                route = r
                break
        else:
            route = "rag"   # safe default
            
    print(f"[Supervisor] → routed to: {route}")
    return {"worker_route": route}


def supervisor_router(state: AgentState) -> Literal["rag_worker", "search_worker", "reason_worker"]:
    """Conditional edge function — maps route string to node name."""
    return f"{state['worker_route']}_worker"


# ────────────────────────────────────────────────────────────────────────────
# 4. WORKER NODES
# ────────────────────────────────────────────────────────────────────────────

RAG_PROMPT = """You are a precise knowledge-base assistant.
Answer the user ONLY from the context provided below.
Respond in the SAME LANGUAGE as the user's query (e.g., if they ask in Spanish, answer in Spanish).
If the answer is not in the context, say "Not found in knowledge base."

CONTEXT:
{context}"""

SEARCH_PROMPT = """You are a web-research assistant. Synthesise a clear, factual answer.
Cite your reasoning. If uncertain, say so explicitly."""

REASON_PROMPT = """You are a chain-of-thought reasoning engine.
Think step by step before giving your final answer.
Show your reasoning clearly, then conclude with: FINAL ANSWER: <answer>"""


def node_rag_worker(state: AgentState) -> AgentState:
    """Retrieves relevant document chunks and generates a grounded answer."""
    context = retrieve_context(state["query"])
    prompt  = RAG_PROMPT.format(context=context)
    response = llm.invoke([
        SystemMessage(content=prompt),
        HumanMessage(content=state["query"]),
    ])
    return {
        "rag_context":  context,
        "final_answer": response.content,
        "messages":     state["messages"] + [AIMessage(content=response.content)],
    }


def node_search_worker(state: AgentState) -> AgentState:
    """Uses registered tools (e.g. DuckDuckGo) to fetch external information."""
    tools = get_registered_tools()
    tool_results = ""
    for tool in tools:
        try:
            result = tool.run(state["query"])
            tool_results += f"\n[{tool.name}]: {result}\n"
        except Exception as e:
            tool_results += f"\n[{tool.name}]: Error — {e}\n"

    response = llm.invoke([
        SystemMessage(content=SEARCH_PROMPT),
        HumanMessage(content=f"Query: {state['query']}\n\nTool Results:{tool_results}"),
    ])
    return {
        "final_answer": response.content,
        "messages":     state["messages"] + [AIMessage(content=response.content)],
    }


def node_reason_worker(state: AgentState) -> AgentState:
    """Applies chain-of-thought reasoning for complex multi-step questions."""
    response = llm.invoke([
        SystemMessage(content=REASON_PROMPT),
        HumanMessage(content=state["query"]),
    ])
    return {
        "final_answer": response.content,
        "messages":     state["messages"] + [AIMessage(content=response.content)],
    }


# ────────────────────────────────────────────────────────────────────────────
# 5. GRAPH ASSEMBLY
# ────────────────────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("supervisor",    node_supervisor)
    graph.add_node("rag_worker",    node_rag_worker)
    graph.add_node("search_worker", node_search_worker)
    graph.add_node("reason_worker", node_reason_worker)

    # Entry → Supervisor
    graph.add_edge(START, "supervisor")

    # Supervisor → conditional worker routing
    graph.add_conditional_edges(
        "supervisor",
        supervisor_router,
        {
            "rag_worker":    "rag_worker",
            "search_worker": "search_worker",
            "reason_worker": "reason_worker",
        },
    )

    # All workers → END
    graph.add_edge("rag_worker",    END)
    graph.add_edge("search_worker", END)
    graph.add_edge("reason_worker", END)

    return graph.compile()


# Compiled application — import this in your API/CLI
astraea_app = build_graph()


# ────────────────────────────────────────────────────────────────────────────
# CONVENIENCE WRAPPER
# ────────────────────────────────────────────────────────────────────────────

class AstraeaAgent:
    """Simple interface for running queries through the multi-agent graph."""

    def __init__(self):
        self.graph = astraea_app

    def run(self, query: str) -> dict:
        initial_state: AgentState = {
            "messages":     [HumanMessage(content=query)],
            "query":        query,
            "worker_route": "",
            "rag_context":  "",
            "final_answer": "",
        }
        result = self.graph.invoke(initial_state)
        return {
            "answer":       result["final_answer"],
            "route_used":   result["worker_route"],
            "rag_context":  result.get("rag_context", ""),
        }

    async def arun(self, query: str) -> dict:
        initial_state: AgentState = {
            "messages":     [HumanMessage(content=query)],
            "query":        query,
            "worker_route": "",
            "rag_context":  "",
            "final_answer": "",
        }
        result = await self.graph.ainvoke(initial_state)
        return {
            "answer":       result["final_answer"],
            "route_used":   result["worker_route"],
            "rag_context":  result.get("rag_context", ""),
        }
