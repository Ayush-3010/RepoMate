# 🤖 RepoMate

**RepoMate** is an AI agent that reads a GitHub issue, finds the code behind it, and suggests a fix.  
It indexes the repository, searches it with hybrid (semantic + keyword) search, and asks a local code model for the root cause, the exact line to change and a test plan, then lets you chat about the fix. Everything runs locally with Ollama.

---

## ✨ Features

🐙 **GitHub Issue Intake** – Fetch any issue, or list open issues by label (pull requests excluded).  
📚 **Smart Repo Indexing** – Clones the repo, splits code by function and embeds it locally; unchanged files are never re-embedded.  
🔍 **Hybrid Code Search** – Semantic vector search + keyword search (BM25-style scoring), merged with Reciprocal Rank Fusion.  
🛠️ **Grounded Fix Suggestions** – Root cause with `file:line`, the exact corrected line, a test plan and a confidence rating.  
✅ **Answer Validation** – Checks that the fix targets the issue's symptom; a wrong-bug answer gets one corrected retry and is never cached.  
💬 **Chat About the Fix** – Ask follow-up questions, or switch issues with `/issue N` without restarting.  
⚡ **Fix Cache** – Repeat requests are answered in seconds and refreshed automatically when the issue, code or model changes.  
🛡️ **Resilient & Observable** – Timeouts, retries with backoff + jitter, a circuit breaker, and JSON logs with a run ID.  
🔒 **Local & Read-Only** – Runs on your machine; never edits code, pushes or opens pull requests.  

---

## 🛠️ Tech Stack

### **AI & Search**
- Ollama (local LLM runtime)  
- qwen2.5-coder:7b (fixes & chat)  
- nomic-embed-text (embeddings)  
- ChromaDB (vector database)  

### **Core**
- Python 3.12  
- PyGithub (GitHub API)  
- SQLite (fix cache & stats)  
- Rich (terminal UI)  
- python-dotenv  

---

## 🏗️ Architecture

```mermaid
flowchart TD
    ISSUE(["GitHub issue"]) --> GH["github_client<br/>fetch via GitHub API"]
    GH --> IDX["indexer<br/>clone or pull, chunk by function"]
    IDX --> EMB["embeddings<br/>nomic-embed-text via Ollama"]
    EMB --> VDB[("Chroma<br/>vectors")]
    IDX -->|commit sha| HIT{"fix cache hit?"}
    DB[("SQLite<br/>fix cache")] -.->|lookup| HIT
    HIT -->|yes| OUT["fix suggestion"]
    HIT -->|no| RET["retriever<br/>vector + keyword, fused with RRF"]
    VDB --> RET
    RET --> LLM["llm (provider abstraction)<br/>qwen2.5-coder:7b via Ollama"]
    LLM --> VAL{"validation<br/>fix matches the symptom?"}
    VAL -->|no, retry once| LLM
    VAL -->|yes, cache it| DB
    VAL --> OUT
    OUT --> CHAT["chat<br/>follow-ups, /issue N"]
    CHAT -->|each question| RET
```

1. **Fetch** – `github_client` reads the issue.
2. **Index** – `indexer` clones or pulls the repo; only new or changed files are chunked, embedded and stored in Chroma.
3. **Cache** – if the same issue, commit, model and pipeline version were answered before, the cached fix is returned instantly.
4. **Retrieve** – vector and keyword search each rank code chunks; Reciprocal Rank Fusion merges the two rankings.
5. **Generate & validate** – the LLM suggests a fix; a fix that doesn't match the issue's symptom gets one corrected retry, and only passing answers are cached.
6. **Chat** – every follow-up question re-runs retrieval; `/issue N` runs the pipeline for another issue.

---

## 📦 Modules

| Module | What it does |
|---|---|
| `config.py` | Loads all settings from `.env` |
| `github_client.py` | Fetches issues, lists open issues, reports GitHub quota |
| `indexer.py` | Clones or pulls repos, chunks code by function, stores embeddings in Chroma |
| `embeddings.py` | Embedding provider interface (Ollama `nomic-embed-text`) |
| `retriever.py` | Hybrid search: vector + keyword (BM25-style), fused with RRF |
| `prompts.py` | Builds prompts within the model's token budget |
| `validation.py` | Checks that cited lines exist and the fix matches the issue's symptom |
| `llm.py` | LLM provider interface (Ollama `qwen2.5-coder:7b`), streaming, circuit breaker |
| `agent.py` | Runs the fix pipeline (CLI entry point) |
| `chat.py` | Follow-up chat, conversation memory, `/issue` and `/issues` |
| `resilience.py` | Retries with backoff + jitter, circuit breaker |
| `observability.py` | Run ID, JSON logs, metrics |
| `state_db.py` | SQLite connection and schema |
| `fix_cache.py` | Fix cache with TTL, LRU and hit ratio |
| `clean.py` | Storage cleaner (dry run, TTL, LRU) |

---

## 🧠 System Design Highlights

- **Content-addressed caching** – files are hashed, so only changed files are re-embedded.  
- **Smart cache keys** – a cached fix is keyed by repo, issue, `updated_at`, commit, model and pipeline version, so nothing stale is served.  
- **TTL + LRU eviction** – a cached fix is never served after 7 days (its age is checked on read, so no background job is needed); least recently used entries are evicted first.  
- **Idempotent upserts** – deterministic chunk IDs, so re-runs (even after a crash) never duplicate data.  
- **Retries, timeouts & circuit breaker** – exponential backoff with jitter around GitHub and Ollama calls; fail fast when a service keeps failing.  
- **Rate-limit aware** – honors GitHub `Retry-After` and rate-limit reset headers.  
- **Polyglot persistence** – Chroma for vectors, SQLite for cache and stats, files for clones and logs.  
- **Observability** – every log line carries a run ID; metrics and token usage are recorded per run.  

---

## 🧩 Getting Started

### **Prerequisites**
- Python 3.12+  
- Git  
- [Ollama](https://ollama.com)  
- 16 GB RAM recommended (runs on CPU, no GPU needed)  

### **Clone the Repository**
```bash
git clone https://github.com/username/RepoMate.git
cd RepoMate
```

---

## ⚙️ Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

ollama pull qwen2.5-coder:7b
ollama pull nomic-embed-text
```

---

## 🔑 Environment Variables

### **.env**
```
GITHUB_TOKEN=your_github_token
OLLAMA_MODEL=qwen2.5-coder:7b
EMBED_MODEL=nomic-embed-text
```

Use a fine-grained GitHub token with **read-only** access (Contents, Issues, Metadata). All other settings have defaults in `src/config.py`.

---

## 💻 Usage

```powershell
# Suggest a fix for an issue, then chat about it
python -m src.agent username/repo issue-no

# Regenerate instead of using the cached fix
python -m src.agent username/repo issue-no --no-cache

# List open issues
python -m src.github_client username/repo --list

# Index or search a repo on its own
python -m src.indexer username/repo
python -m src.retriever username/repo "your search query"

# Free disk space (dry run first; add --yes to delete)
python -m src.clean --older-than 7

# Run the tests
python -m unittest tests.test_issue_switch -v
```

**Chat commands:** `/issues` list open issues · `/issue N` switch issue · `/chunks` show code in context · `/clear` reset the chat · `/exit` quit

⏱️ On a CPU-only laptop a fix takes about 2–4 minutes; cached fixes return in seconds.

---

## 📂 Project Structure

```
RepoMate/
│── src/               # agent, chat, indexer, retriever, llm, cache...
│── tests/             # offline regression tests
│── requirements.txt
│── README.md
│── .gitignore
```

Created at runtime (git-ignored): `workspace/repos/` (clones), `chroma_db/` (vectors), `state/` (SQLite cache), `logs/` (JSON logs).

---

## 🔒 Security

- The GitHub token is read-only and lives only in `.env` (git-ignored).  
- Issue text is treated as untrusted data, to resist prompt injection.  
- Read-only in V1: no file edits, no pushes, no auto-merge.  
- Future pull requests will be drafts, opened only after your approval.  

---

## 🗺️ Roadmap

- Apply the suggested patch on a separate branch  
- Run tests in a sandbox before and after the fix  
- Open a draft PR only after approval  
- Job queue + GitHub webhooks  
- Evaluation set to measure fix accuracy  
- Hosted models (Gemini / Groq) via config  
- Web UI  

---

## 🤝 Contributing

Contributions are welcome! Open issues or PRs anytime.

---

