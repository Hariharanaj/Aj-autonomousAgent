# AJ Assistant

AJ Assistant is an autonomous, multi-modal AI software engineering agent. Unlike standard chat wrappers, AJ features deep repository awareness, autonomous file-editing capabilities, a LangGraph state machine for reasoning, and Temporal.io for long-running background tasks.

## 🚀 Key Features

* **Autonomous Graph Execution:** Powered by LangGraph, AJ uses a strict Plan -> Act -> Verify loop. It catches its own syntax errors using AST parsing before writing files.
* **Hybrid Retrieval (RAG):** Uses a 3-stage pipeline: AST chunking with Tree-sitter, dense retrieval via Qdrant, sparse lexical search via BM25, and late-interaction neural reranking via ColBERT.
* **Aider-Style Repo Map:** Compresses massive repositories into a token-efficient architectural skeleton, giving the agent omniscient codebase awareness without destroying your context window.
* **Temporal Background Workers:** For massive refactors or long web-scraping sessions, AJ decouples from the frontend and runs as a resilient background worker, preventing browser timeouts.
* **Free OpenRouter / NVIDIA Integration:** Uses Nemotron 3.5 Lightning (free) for regular and voice requests, and Nemotron 3 Ultra (free) for complex work. If no OpenRouter key is configured, it falls back to local Ollama instead of a paid provider.

## 🛠️ Architecture

* **Frontend:** Next.js (React) + Tailwind CSS (`aj-ui/`)
* **Backend API:** FastAPI + Uvicorn (`assistant_scaffold/src/aj_assistant/api/server.py`)
* **Agent Engine:** LangGraph (`graph_loop.py`)
* **Memory:** aiosqlite (Episodic conversational memory)
* **Vector DB:** Qdrant (Local dense embeddings)

## 💻 Running the Project

**1. Install the backend**
```bash
cd assistant_scaffold
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,voice]"
cp .env.example .env
```

Set `OPENROUTER_API_KEY` in `.env`. The configured model lanes are free OpenRouter endpoints; do not send confidential voice or personal data to free endpoints.

**2. Start the Backend API (FastAPI)**
```bash
cd assistant_scaffold
source .venv/bin/activate
make run
```

**3. Start the Frontend UI (Next.js)**
```bash
cd aj-ui
npm run dev
```
Then open `http://localhost:3000` in your browser.

**4. (Optional) Start Autonomous Mode Workers**
```bash
# Terminal 3: Start Temporal Server
~/.temporalio/bin/temporal server start-dev

# Terminal 4: Start Background Worker
cd assistant_scaffold/src
python3 -m aj_assistant.temporal.worker
```

## 🔒 Security

AJ runs a sandboxed Bash tool using Docker. If `enable_sandbox` is True but Docker is not running, bash commands will safely fail rather than executing on your host machine.
