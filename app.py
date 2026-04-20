"""
================================================================================
 🌐 Astraea-RAG | app.py — CLI & Streamlit Entry Point
================================================================================
 Author : Lorenz Pulgar  |  github.com/Lorenzpulgar
 License: MIT

 Usage:
   # Interactive CLI
   python app.py

   # Streamlit Web UI
   streamlit run app.py
================================================================================
"""

import sys
import os
import logging
import warnings

# Suppress terminal accessing logs and FutureWarnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")
# Detect if running under Streamlit
_IS_STREAMLIT = "streamlit" in sys.modules or os.getenv("STREAMLIT_RUNTIME") == "1"

# ────────────────────────────────────────────────────────────────────────────
# COMMON SETUP
# ────────────────────────────────────────────────────────────────────────────
from dotenv import load_dotenv
load_dotenv()

from astraea import AstraeaAgent

if _IS_STREAMLIT:
    import streamlit as st
    @st.cache_resource(show_spinner=False)
    def get_agent():
        # Clean terminal output from underlying libraries
        logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
        logging.getLogger("duckduckgo_search").setLevel(logging.ERROR)
        return AstraeaAgent()
    agent = get_agent()
else:
    agent = AstraeaAgent()


# ────────────────────────────────────────────────────────────────────────────
# STREAMLIT UI
# ────────────────────────────────────────────────────────────────────────────
def run_streamlit():
    import streamlit as st

    st.set_page_config(
        page_title="Astraea-RAG",
        page_icon="🌐",
        layout="wide",
    )

    # ── Custom CSS ────────────────────────────────────────────────────────
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }

    .hero {
        text-align: center;
        padding: 2rem 0 1rem;
    }
    .hero h1 {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero p { color: #94a3b8; font-size: 1.1rem; }

    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 2px;
    }
    .badge-rag    { background: #4f46e5; color: #e0e7ff; }
    .badge-search { background: #0891b2; color: #e0f7fa; }
    .badge-reason { background: #059669; color: #d1fae5; }

    .answer-box {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 1.5rem;
        margin-top: 1rem;
        color: #e2e8f0;
        line-height: 1.7;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="hero">
        <h1>🌐 Astraea-RAG</h1>
        <p>Modular Multi-Agent RAG System · Supervisor → Worker · LangGraph + FAISS</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    col1, col2 = st.columns([3, 1])

    with col1:
        query = st.text_area(
            "Ask anything from your knowledge base:",
            placeholder="e.g. What is FlashAttention-2 and why does it matter for edge devices?",
            height=120,
            key="query_input",
        )

    with col2:
        st.markdown("**Agent Workers**")
        st.markdown('<span class="badge badge-rag">📚 RAG</span> '
                    '<span class="badge badge-search">🔍 Search</span> '
                    '<span class="badge badge-reason">🧠 Reason</span>',
                    unsafe_allow_html=True)
        st.caption("The Supervisor automatically routes your query to the best worker.")

    if st.button("⚡ Run Agent", type="primary", use_container_width=True):
        if not query.strip():
            st.warning("Please enter a query.")
        else:
            with st.spinner("Routing query through agent graph…"):
                result = agent.run(query)

            route = result.get("route_used", "unknown")
            badge_cls = {"rag": "badge-rag", "search": "badge-search", "reason": "badge-reason"}.get(route, "badge-rag")

            st.markdown(
                f'**Routed to:** <span class="badge {badge_cls}">{route.upper()} worker</span>',
                unsafe_allow_html=True,
            )

            st.markdown(
                f'<div class="answer-box">{result["answer"]}</div>',
                unsafe_allow_html=True,
            )

            if result.get("rag_context"):
                with st.expander("📄 Retrieved context chunks"):
                    st.text(result["rag_context"])

    # ── Example queries ───────────────────────────────────────────────────
    st.markdown("---")
    st.caption("**Example queries:**")
    examples = [
        "¿Qué es el entrenamiento por RLHF y por qué es importante?",
        "How to use AI to summarize a long email thread into action items?",
        "¿Cuáles son las mejores herramientas de IA para editar video?",
        "Draft a prompt for a Senior Data Analyst using the R-C-T-F structure.",
    ]

    def set_query(q):
        st.session_state["query_input"] = q

    for ex in examples:
        st.button(ex, key=f"btn_{ex}", on_click=set_query, args=(ex,))


# ────────────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────────────
def run_cli():
    print("=" * 60)
    print("  🌐 Astraea-RAG — Interactive CLI")
    print("  Type 'quit' or Ctrl+C to exit.")
    print("=" * 60 + "\n")

    while True:
        try:
            query = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Goodbye!")
            break

        if query.lower() in {"quit", "exit", "q"}:
            print("👋 Goodbye!")
            break
        if not query:
            continue

        print("⏳ Thinking…")
        result = agent.run(query)
        print(f"\n[{result['route_used'].upper()} worker]\n{result['answer']}\n")


# ────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ────────────────────────────────────────────────────────────────────────────
try:
    import streamlit as st
    run_streamlit()
except ModuleNotFoundError:
    run_cli()
