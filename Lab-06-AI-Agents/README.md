# PUSL3205 Lab 6: AI Agents with Tools, Memory and RAG

## Overview

This lab builds a local AI agent with Python, LangChain and Ollama. The agent runs on a small local model and uses tools, memory and retrieval-augmented generation (RAG).

| Part | Topic | Status |
|------|-------|--------|
| A | Tool-calling agents (calculator and multi-tool) | Completed |
| B | Short-term and long-term (SQLite) memory | Completed |
| C | RAG over the university handbook (ChromaDB) | Completed |
| D | Google Cloud setup (Calendar API, OAuth client) | Completed |
| E | n8n workflow with Google Calendar tools | Not done (not required by the lecturer) |

## Environment

- OS: Windows
- Python: 3.13 (virtual environment `rag_env`)
- Models (via Ollama):
  - Chat model: `llama3.2:3b`
  - Embedding model: `qwen3-embedding:0.6b`
- Libraries: langchain, langchain-ollama, langchain-chroma, chromadb, pyautogui, pygetwindow, psutil

## Project Structure

```
RAG_Test/
├── agent.py                # Part A: calculator agent
├── agent_multi_tools.py    # Part A: multi-tool agent
├── mem_rag_agent.py        # Parts B and C: memory + RAG agent
├── check_db.py             # Helper: inspects the ChromaDB contents
├── chroma_db/              # Vector database from Lab 5 (collection: university_knowledge)
├── student_memory.db       # SQLite long-term memory (created at runtime)
└── rag_env/                # Python virtual environment
```

## Setup

```powershell
cd D:\PUSL3205\lab6\RAG_Test
.\rag_env\Scripts\Activate.ps1
pip install langchain langchain-ollama langchain-chroma chromadb pyautogui pygetwindow psutil
ollama list
```

`ollama list` must show `llama3.2:3b` and `qwen3-embedding:0.6b`. The Ollama app must be running (http://localhost:11434).

If PowerShell blocks the activation script:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## Part A: Tool-Calling Agents

### A1. Calculator agent

```powershell
python agent.py
```

Test: `Calculate 7*4`

Expected log:
- `[TOOL SELECTED] open_calculator`
- `[TOOL ARGUMENTS] {'expression': '7*4'}`
- `[SUCCESS] Expression entered into Calculator.`

Windows Calculator opens and the expression is typed automatically.

### A2. Multi-tool agent

```powershell
python agent_multi_tools.py
```

| # | Input | Expected tool |
|---|-------|---------------|
| 1 | Calculate 25 × 4 | open_calculator |
| 2 | What is the date today? | get_current_datetime |
| 3 | Open Notepad and write Hello Students | open_notepad |
| 4 | Find all PDF files in D:\PUSL3205 | search_files |
| 5 | Create a file called test.txt in D:\PUSL3205\lab6\RAG_Test with Hello World | create_text_file |
| 6 | Show my computer specifications | get_system_info |

The model chooses a tool from the tool descriptions. If it picks the wrong one, rephrase the request, for example "Use the get_system_info tool to show my computer specifications."

**Safety:** the agent controls the mouse and keyboard. To stop a runaway run, move the mouse to the top-left corner of the screen.

## Part B: Memory (RAG switched off)

In `mem_rag_agent.py` set:

```python
ENABLE_RAG = False
```

Run with a clean database:

```powershell
Remove-Item student_memory.db -ErrorAction SilentlyContinue
python mem_rag_agent.py
```

Tests:
1. `Hi, my name is Alex and I am studying Data Science` saves facts (`[SAVED]` lines).
2. `What is my name?` calls `search_student_memory`.
3. `What is 125 * 8?` calls `calculator` (answer 1000).
4. `What did I just ask you to calculate?` is answered from short-term memory.
5. Restart the agent. `What is my name?` still answers Alex, but the calculation question is forgotten.

### Memory types

| Type | Storage | Lifetime |
|------|---------|----------|
| Short-term | Conversation history in RAM | Cleared on restart |
| Long-term | SQLite file `student_memory.db` | Persists across restarts |
| Working memory | List of tools used in the current turn | One turn |

Inspect the database:

```powershell
python -c "import sqlite3; print(sqlite3.connect('student_memory.db').execute('select * from memories').fetchall())"
```

## Part C: RAG (Retrieval-Augmented Generation)

In `mem_rag_agent.py` set:

```python
ENABLE_RAG = True
COLLECTION_NAME = "university_knowledge"
```

and, inside the search tool, retrieve 8 chunks:

```python
docs = vectorstore.similarity_search(query, k=8)
```

Run:

```powershell
python mem_rag_agent.py
```

The startup banner shows the number of chunks in the vector database. The agent now has three tools: `calculator`, `search_student_memory` and `search_university_knowledge`.

Tests:
1. `What are the main subjects in the Computer Science degree program?`
2. `What is the module code for Computational Theory?` (answer: CS303.3)
3. `My name is Alex and I like machine learning`, then `What is 45 * 12?`, then `What is my name?`
4. `What is the cafeteria menu on Friday?` (the answer should say it is not in the documents)

### Problems found and fixes

| Problem | Cause | Fix |
|---------|-------|-----|
| Startup showed 0 chunks and the agent answered from general knowledge | The code read the default collection `langchain`, which was empty. The Lab 5 data is in `university_knowledge`. | Set `COLLECTION_NAME = "university_knowledge"` |
| "Computational Theory" query returned the wrong chunks | Top-4 retrieval returned unrelated chunks, including 8 from `Lab_sheet_5.pdf` | Retrieve `k=8` and delete the lab sheet chunks from the database |
| Source name had a hash prefix (`e420ab94c440_...pdf`) | `ingest.py` stores `{sha256[:12]}_{filename}` as the source | Display the clean `filename` metadata instead |
| Page number differed from the lab sheet | PyMuPDFLoader numbers pages from 0, so `Page: 12` is page 13 in a PDF viewer | Add 1 to the page number for display |
| One-line `chromadb` command failed with an empty operator | PowerShell treated `$contains` as a variable inside double quotes | Use a script file (`check_db.py`) instead |

Helper commands used:

```powershell
python check_db.py
python -c "import chromadb; c=chromadb.PersistentClient(path='chroma_db'); col=c.get_collection('university_knowledge'); print('before', col.count()); col.delete(where={'source':'80c185f72eac_Lab_sheet_5.pdf'}); print('after', col.count())"
```

After the clean-up the database held 52 chunks, all from the handbook.

### Observations

- The retrieved page differs from the lab sheet example because of my own chunking and handbook file. My `ingest.py` splits each page at the `YEAR 0x` headings and adds the programme name to every chunk.
- Retrieval quality depends on the number of chunks retrieved (`k`) and on unrelated documents in the index.
- Grounding: with the RAG tool the answer comes from the retrieved handbook text. When nothing relevant is found, the model should say so, though a small 3B model can still invent details.
- The terminal log shows only the first part of the tool result, but the model receives all retrieved chunks.

## Part D: Google Cloud Setup

Completed in the Google Cloud Console with my own Google account:

1. Created the project `University AI assistant`.
2. Enabled the Google Calendar API.
3. Configured the Google Auth Platform consent screen (audience: External).
4. Created an OAuth client (Application type: Desktop app).
5. Added my own Gmail address as a test user (publishing status: Testing).

**Security:** the Client ID, Client Secret and downloaded JSON file are kept outside the project folder (`D:\PUSL3205\lab6\google_secrets`) and are not included in this repository or report. The secret is hidden in all screenshots.

## Part E: n8n and Google Calendar Tools

Not completed. The lecturer said this part was not required. Part D prepares the credentials it would use.

## Troubleshooting

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError` | Activate `rag_env` and run the `pip install` command again |
| `Connection refused` | Start the Ollama app and check http://localhost:11434 |
| "Calculator window not found" | Wait a few seconds and retry |
| Typing goes to the wrong window | Close other Calculator or Notepad windows and retry |
| "Running scripts is disabled" | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Memory test saves nothing | Rephrase: `My name is Alex. I study Data Science.` |
| Agent does not use the RAG tool | Rephrase: `Search the university knowledge base: ...` |

## Evidence (Screenshots)

- Part A: calculator agent, and one screenshot per multi-tool test
- Part B: six memory tests and the SQLite database output
- Part C: RAG questions, the cafeteria test, and the 52-chunk startup line
- Part D: project page, Calendar API enabled, OAuth client (secret hidden), test users list