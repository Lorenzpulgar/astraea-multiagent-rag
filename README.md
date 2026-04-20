# 🌐 Astraea-MultiAgent-RAG: Modular Blueprint for Autonomous Workflows

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Stateful_Agents-orange?style=for-the-badge)](https://github.com/langchain-ai/langgraph)
[![Groq](https://img.shields.io/badge/Powered_by-Groq-green?style=for-the-badge)](https://groq.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
![License](https://img.shields.io/badge/License-AGPLv3-22C55E?style=for-the-badge)

**Scalable, multi-agent RAG framework orchestrating autonomous LLM workflows via LangGraph. Features dynamic tool routing, asynchronous execution, and persistent memory for complex cognitive tasks.**

</div>


---

## 🚀 Key Features

- **Multilingual Support**: Fully operational in both **English and Spanish**.
- **Supervisor/Worker Architecture**: A centralized Supervisor node classifies intent and delegates to the best specialized worker.
- **Applied AI Knowledge Base**: Focused on practical workflows for productivity, email management, and content creation.
- **Hybrid Search**: Combines internal documentation (FAISS + Sentence-Transformers) with real-time web results (DuckDuckGo).
- **Offline-First Vector Store**: Uses FAISS for in-process similarity search — no external database server required.

---

## 🧠 System Architecture

```mermaid
graph TD
    User([User Query]) --> Supervisor{Supervisor Node}
    Supervisor -- Technical/Applied AI --> RAG[RAG Worker]
    Supervisor -- Real-time / General --> Search[Search Worker]
    Supervisor -- Logic / Math --> Reason[Reason Worker]
    RAG --> Answer([Final Answer])
    Search --> Answer
    Reason --> Answer
```

---

## 🛠️ Technology Stack

- **Orchestration**: [LangGraph](https://github.com/langchain-ai/langgraph) (Stateful Multi-Agent Workflows).
- **LLM**: [ChatGroq](https://python.langchain.com/docs/integrations/chat/groq/) (Llama-3.1-8b-instant for ultra-low latency).
- **Embeddings**: [Sentence-Transformers](https://sbert.net/) (`all-MiniLM-L6-v2`).
- **Vector DB**: [FAISS](https://github.com/facebookresearch/faiss) (Facebook AI Similarity Search).
- **UI**: [Streamlit](https://streamlit.io/) with custom Glassmorphism CSS.

---

## ⚙️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Lorenzpulgar/astraea-multiagent-rag.git
   cd astraea-multiagent-rag
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables**:
   Create a `.env` file in the root directory:
   ```env
   GROQ_API_KEY=your_gsk_key_here
   ```

4. **Run the Application**:
   - **Streamlit Web UI**:
     ```bash
     streamlit run app.py
     ```
   - **Interactive CLI**:
     ```bash
     python app.py
     ```

---

## 📄 Knowledge Base

Add your own `.txt` or `.md` files to the `knowledge/` directory. The system will automatically chunk, embed, and index them upon the first query.

Current focus:
- **Applied AI Foundations**: Professional workflows for email and documents.
- **Tools Guide**: ChatGPT, Claude, Midjourney, Luma, etc.
- **Automation**: Zapier and browser-based AI workflows.

---

## 👨‍💻 Author

**Lorenz Pulgar**
- Portfolio: [lorenzpulgar.com](https://lorenzpulgar.com)
- GitHub: [@Lorenzpulgar](https://github.com/Lorenzpulgar)
- LinkedIn: [in/lorenzpulgar](https://linkedin.com/in/lorenzpulgar)

---

## 📜 License

This project is licensed under the **GNU Affero General Public License v3.0 (AGPLv3)**.
See the [LICENSE](LICENSE) file for more details.

© [Lorenz Pulgar](https://github.com/Lorenzpulgar)
