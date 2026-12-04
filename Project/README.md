
# Intelligent Conversational Agent — AA Project (Group 42)

Conversational AI agent built in Python with **LangChain** and **LangGraph**, integrated with the ISCTE LLM gateway, real-time web search (Tavily), session-scoped conversation history (`SqliteSaver`), cross-session persistent memory (`user_memory.json`), and a local RAG pipeline (`ChromaDB`).

---

## 1. Pre-requisites & Environment Setup

Make sure you have **Python 3.10+** installed.

### Create and activate a virtual environment (recommended)

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## 2. Environment Configuration (`.env`)

A pre-configured `.env` file is included in the root directory of the submission. If you need to configure or override environment variables manually, ensure the following are set:

```env
# ISCTE Gateway & Models (Required)
OLLAMA_BASE_URL="<ISCTE_GATEWAY_URL>"
OLLAMA_API_KEY="<YOUR_API_KEY>"
OLLAMA_MODEL="llama3.1:latest"

# Web Search Tool (Required)
TAVILY_API_KEY="<YOUR_TAVILY_API_KEY>"

# Storage & Session Configuration (Optional - defaults shown below)
AGENT_STORAGE_DIR="./agent_data"
AGENT_SESSION_ID="default"
```

---

## 3. Running the Agent

### Standard execution (uses `default` session)

```bash
python3 agent.py
```

### Running with a specific session ID (`AGENT_SESSION_ID`)

Conversation history is isolated per `AGENT_SESSION_ID`, while long-term user facts (`user_memory.json`) and the RAG index (`chroma_db`) are shared across sessions:

**Linux / macOS:**

```bash
AGENT_SESSION_ID="session_1" python3 agent.py
```

**Windows (PowerShell):**

```powershell
$env:AGENT_SESSION_ID="session_1"; python3 agent.py
```

### Running with a custom storage directory (`AGENT_STORAGE_DIR`)

```bash
AGENT_STORAGE_DIR="./custom_data" AGENT_SESSION_ID="session_1" python3 agent.py
```

---

## 4. Terminal Commands

Once inside the interactive CLI (`chat()`), the following commands are available:

* `/ingest <folder_path>` — Recursively loads and indexes all `.txt` files from `<folder_path>` into ChromaDB, replacing any previous collection (e.g., `/ingest ./ragDocs`).
* `/reset` — Clears the active session's conversation history (`SqliteSaver`) and deletes persistent user memory (`user_memory.json`), preserving the RAG vector store.
* `exit` or `sair` — Terminates the interactive session.

---

## 5. Programmatic Interface (Automated Evaluation)

The module exposes the three required core functions without triggering blocking I/O on import:

* `answer(prompt: str) -> str`: Processes a user prompt and returns the agent's final response string.
* `reset() -> None`: Clears the active session thread and persistent memory file.
* `ingest(folder: str) -> int`: Indexes `.txt` files from `folder` into the vector store and returns the number of indexed source files.
