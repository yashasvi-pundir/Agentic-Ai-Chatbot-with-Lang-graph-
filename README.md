# Agentic AI Chatbot with LangGraph

An end-to-end, multi-user **Agentic AI Chatbot** built with **LangGraph**, **Google Gemini**, and **Streamlit**. It goes beyond a basic single-session LLM wrapper by providing isolated per-user conversation persistence, private PDF RAG pipelines, Human-in-the-Loop (HITL) safety guardrails, live tool calling, and automated cloud deployment.

## Live Demo
- **App URL:** https://agentic-ai-chatbot-with-lang-graph.onrender.com
- *(Note: Hosted on Render's free tier to keep costs at zero. Instances spin down after 15 minutes of inactivity, so the first load after idle time can take ~50–60 seconds to wake up. Storage is ephemeral and resets on sleep/redeploy.)*

---

## Key Features

### Agentic AI, RAG & Guardrails
- **Stateful Orchestration (LangGraph + Gemini):** Multi-turn agent workflows powered by `gemini-3.5-flash-lite` with dynamic tool routing and streaming responses in Streamlit.
- **Multi-User Persistence & History Management:** Each visitor automatically receives an isolated session via `?uid=...` URL parameters backed by SQLite (`SqliteSaver`). Includes LLM-generated conversation titles, individual chat deletion, and a one-click clear-all option.
- **Isolated PDF RAG Pipeline:** Drag-and-drop PDF uploads directly in the chat bar. Documents are chunked, embedded, and indexed into per-user **FAISS** vector stores (`faiss_db/<user_id>/`) so uploads stay private to each session.
- **Human-in-the-Loop (HITL) Guardrails:** High-impact actions (such as placing a stock purchase order) automatically trigger LangGraph's `interrupt()` mechanism, pausing execution and requiring explicit **Approve / Reject** confirmation in the UI before resuming.
- **Live Tools & Observability:** Integrated with **Tavily** (real-time web search), **OpenWeather**, stock price lookups, a math calculator, and **LangSmith** for end-to-end tracing.

### CI/CD & Cloud Infrastructure
- **Dockerized Application:** Containerized with Docker and Buildx layer caching for fast, repeatable builds.
- **Automated CI/CD Pipeline:** 3-stage GitHub Actions workflow covering Continuous Integration, Docker Hub image builds, and automated deployment (includes a self-hosted AWS EC2 runner workflow in the repo; live demo currently hosted on Render over HTTPS).

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Agent Orchestration** | LangGraph, LangChain, LangSmith |
| **LLM & Embeddings** | Google Gemini (`gemini-3.5-flash-lite`) |
| **Frontend** | Streamlit |
| **Persistence & RAG** | SQLite (`SqliteSaver` with WAL mode), FAISS |
| **External Tools** | Tavily Search, OpenWeather API, Stock Lookup, Calculator |
| **DevOps & Hosting** | Docker, GitHub Actions, Render (previously prototyped on AWS EC2) |

---

## Project Structure

```text
.
├── app.py                  # Streamlit UI, ?uid session isolation, HITL controls
├── backend.py              # LangGraph workflow, tools, SqliteSaver, FAISS RAG
├── requirements.txt        # Python dependencies
├── Dockerfile              # Container configuration
├── .github/workflows/      # GitHub Actions CI/CD pipelines
└── README.md               # Project documentation
```

---

## Local Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yashasvi-pundir/Agentic-Ai-Chatbot-with-Lang-graph-.git
   cd Agentic-Ai-Chatbot-with-Lang-graph-
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   Create a `.env` file in the root directory and add your API keys:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key
   TAVILY_API_KEY=your_tavily_api_key
   OPENWEATHER_API_KEY=your_openweather_api_key
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_API_KEY=your_langsmith_api_key
   ```

5. **Run the application**
   ```bash
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser. It will automatically assign a unique `?uid=...` to keep your session isolated.

---

## Production Notes & Known Trade-offs
- **HITL Approval Expiry:** Paused interrupts persist in SQLite without a TTL, so returning to the same `?uid` thread restores the Approve/Reject buttons. For real financial transactions, an `expires_at` timestamp, idempotency key, and fresh price check should be added on resume.
- **Concurrency:** Different users uploading PDFs concurrently write to isolated FAISS directories. For higher traffic, migrating checkpoints and metadata from SQLite to PostgreSQL and adding per-user file locks for FAISS updates is recommended.

---

## Author
**Yashasvi Pundir**  
- GitHub: [@yashasvi-pundir](https://github.com/yashasvi-pundir)