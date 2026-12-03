"""
PUSL 3205 - Lab Sheet 6 - Part B and Part C
Student AI agent with:
  - SHORT-TERM memory : recent conversation turns (Python list)
  - LONG-TERM memory  : facts about the user stored in SQLite (survives restarts)
  - WORKING memory    : scratch data for the current request (tools used / results)

Tools:
  Part B : calculator, search_student_memory
  Part C : + search_university_knowledge (RAG over your Lab 5 ChromaDB)

Set ENABLE_RAG = False to run Part B only, True for Part C.
"""

import os
import re
import json
import sqlite3
from datetime import datetime

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, ToolMessage
)

# ------------------------------------------------------------ settings
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "student_memory.db")

ENABLE_RAG = True                                   # False = Part B, True = Part C
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")     # your Lab 5 vector database
COLLECTION_NAME = "university_knowledge"                            # None = default; set only if ingest.py used a custom name
EMBED_MODEL = "qwen3-embedding:0.6b"                 # MUST be the same model used in ingest.py
LLM_MODEL = "llama3.2:3b"

MAX_STEPS = 5            # safety limit for tool-calling loops
SHORT_TERM_TURNS = 6     # remember the last 6 question/answer pairs

llm = ChatOllama(model=LLM_MODEL, temperature=0, num_ctx=8192)
extractor = ChatOllama(model=LLM_MODEL, temperature=0, format="json")


# ------------------------------------------------- LONG-TERM MEMORY (SQLite)
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS memories (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   fact TEXT NOT NULL UNIQUE COLLATE NOCASE,
                   created_at TEXT NOT NULL
               )"""
        )


def save_memory(fact):
    """Insert a fact. Returns True if it was new, False if it already existed."""
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO memories (fact, created_at) VALUES (?, ?)",
            (fact, datetime.now().isoformat(timespec="seconds")),
        )
        return cur.rowcount == 1


def load_all_memories():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT fact FROM memories ORDER BY id").fetchall()
    return [r[0] for r in rows]


STOPWORDS = {
    "what", "which", "who", "when", "where", "how", "the", "and", "you", "your",
    "are", "was", "does", "did", "tell", "know", "about", "remember", "have",
    "has", "can", "could", "please", "any", "with", "that", "this", "for",
    "user", "users", "his", "her", "its",
}


def search_memories(query):
    facts = load_all_memories()
    if not facts:
        return []
    words = [w for w in re.findall(r"[a-z0-9']+", query.lower())
             if w not in STOPWORDS and len(w) > 2]
    scored = []
    for fact in facts:
        score = sum(1 for w in words if w in fact.lower())
        if score:
            scored.append((score, fact))
    if scored:
        scored.sort(key=lambda x: -x[0])
        return [f for _, f in scored][:5]
    return facts[-10:]   # no keyword hit: let the LLM look at the stored facts


# Cheap filter: only call the LLM extractor if the message sounds personal
PERSONAL_CUES = re.compile(
    r"\b(my|i am|i'm|im|i like|i love|i enjoy|i prefer|i study|i live|i want|"
    r"i work|i have|i need|call me)\b", re.I)

EXTRACT_PROMPT = """You extract long-term facts about the USER from ONE chat message.
Save only facts the user states about THEMSELVES: name, degree, university, year, interests,
preferences, goals, location. Do NOT save questions, greetings, requests or general knowledge.
Write each fact as a short sentence starting with "The user". 
Reply ONLY with JSON in this format: {"memories": ["...", "..."]}
If there is nothing to save reply: {"memories": []}

Examples:
Message: My name is Alex and I study data science
{"memories": ["The user's name is Alex.", "The user studies data science."]}
Message: What are the main subjects in the computer science degree?
{"memories": []}
Message: What is my name?
{"memories": []}
Message: I like machine learning and I want to become a data engineer
{"memories": ["The user likes machine learning.", "The user wants to become a data engineer."]}
"""


def extract_memories(user_text):
    if not PERSONAL_CUES.search(user_text):
        return []
    try:
        reply = extractor.invoke(
            [SystemMessage(content=EXTRACT_PROMPT),
             HumanMessage(content="Message: " + user_text)]
        )
        data = json.loads(reply.content)
        facts = data.get("memories", [])
    except Exception:
        return []
    clean = []
    for f in facts:
        if isinstance(f, str) and 8 <= len(f.strip()) <= 200:
            clean.append(f.strip())
    return clean[:3]


# ------------------------------------------------------------------ tools
@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression such as 125*8 or (12+8)/4. Use for ALL maths."""
    expr = (expression.replace("×", "*").replace("÷", "/")
            .replace("x", "*").replace("X", "*"))
    allowed = set("0123456789+-*/(). ")
    if not expr.strip() or not all(c in allowed for c in expr) or "**" in expr:
        return "Invalid mathematical expression."
    try:
        value = eval(expr, {"__builtins__": {}}, {})
    except Exception:
        return "Could not calculate that expression."
    if isinstance(value, float):
        value = round(value, 10)
    return f"{expr.strip()} = {value}"


@tool
def search_student_memory(query: str) -> str:
    """Search the long-term memory for information the user told us earlier
    (name, degree, interests, goals, preferences). Use it when the user asks about
    themselves, for example 'What is my name?' or 'What do I like?'."""
    found = search_memories(query)
    if not found:
        return "No matching memories found."
    return "Stored memories:\n- " + "\n- ".join(found)


tools = [calculator, search_student_memory]

if ENABLE_RAG:
    from langchain_ollama import OllamaEmbeddings
    from langchain_chroma import Chroma

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    chroma_args = dict(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    if COLLECTION_NAME:
        chroma_args["collection_name"] = COLLECTION_NAME
    vectorstore = Chroma(**chroma_args)

    @tool
    def search_university_knowledge(query: str) -> str:
        """Search the university handbook and documents for information about degree
        programmes, modules, subjects, credits, rules and regulations."""
        print(f"\n[EXECUTING] Searching university knowledge for: '{query}'...")
        docs = vectorstore.similarity_search(query, k=8)
        if not docs:
            return "No relevant information found in the university documents."
        parts = []
        for d in docs:
            src = d.metadata.get("filename", d.metadata.get("source", "unknown"))
            page = d.metadata.get("page")
            page = page + 1 if isinstance(page, int) else "?"
            parts.append(f"Source: {src}, Page: {page}\n{d.page_content[:1200]}")
        return "\n\n".join(parts)

    tools.append(search_university_knowledge)

tool_map = {t.name: t for t in tools}
agent = llm.bind_tools(tools)

SYSTEM_PROMPT = """You are an intelligent student assistant.

Tool rules:
- Any maths or calculation -> calculator. Never calculate yourself.
- Questions about the user themselves or things they told you earlier (name, degree, interests, goals) -> search_student_memory.
"""
if ENABLE_RAG:
    SYSTEM_PROMPT += ("- Questions about the university, degree programmes, modules, subjects, credits "
                      "or rules -> search_university_knowledge.\n")
SYSTEM_PROMPT += """
Do NOT use a tool for greetings, or when the user is only telling you something about themselves.
Just reply politely. Use the earlier conversation to understand follow-up questions.
After a tool returns, answer using ONLY the tool result and do not call the same tool again.
If the tool result does not contain the answer, say you could not find it.
"""

short_term = []   # SHORT-TERM MEMORY: last few Human/AI messages


# ------------------------------------------------------------- agent loop
def run_agent(question):
    global short_term

    # WORKING MEMORY: scratch data for this request only
    working = {"question": question, "tools_used": [], "tool_results": []}

    # --- LONG-TERM MEMORY: detect and save new facts
    new_facts = extract_memories(question)
    saved = [f for f in new_facts if save_memory(f)]
    if saved:
        print("\n[NEW MEMORIES DETECTED]")
        for f in saved:
            print("[SAVED]", f)
    else:
        print("\n[MEMORY] No new information to save.")

    messages = [SystemMessage(content=SYSTEM_PROMPT)] + short_term + [HumanMessage(content=question)]
    answer = "Stopped: too many tool calls. Please rephrase your question."

    for _ in range(MAX_STEPS):
        response = agent.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            answer = response.content
            break

        for call in response.tool_calls:
            print("\n[TOOL SELECTED]", call["name"])
            print("[TOOL ARGUMENTS]", call["args"])

            selected = tool_map.get(call["name"])
            if selected is None:
                result = f"Unknown tool: {call['name']}"
            else:
                try:
                    result = selected.invoke(call["args"])
                except Exception as e:
                    result = f"Tool error: {e}"

            print("[TOOL RESULT]", str(result)[:3000])
            working["tools_used"].append(call["name"])
            working["tool_results"].append(str(result)[:200])
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    # --- SHORT-TERM MEMORY: keep only the question and the final answer
    short_term.append(HumanMessage(content=question))
    short_term.append(AIMessage(content=answer))
    short_term = short_term[-SHORT_TERM_TURNS * 2:]
    print("\n[WORKING MEMORY] Tools used this turn:", working["tools_used"] or "none")
    print("[SHORT-TERM MEMORY] Conversation updated.")

    return answer


def main():
    init_db()
    print("\n===================================")
    print(" INTELLIGENT STUDENT AI AGENT")
    print(" SHORT-TERM MEMORY")
    print(" LONG-TERM SQLITE MEMORY")
    print(" WORKING MEMORY")
    print("===================================")

    if ENABLE_RAG:
        try:
            count = vectorstore._collection.count()
            print(f"[RAG] ChromaDB folder: {CHROMA_DIR}")
            print(f"[RAG] Chunks found in the vector database: {count}")
            if count == 0:
                print("[RAG] WARNING: 0 chunks. Check CHROMA_DIR / COLLECTION_NAME and run ingest.py first.")
        except Exception as e:
            print("[RAG] Could not read the vector database:", e)

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        print("\nAgent:", run_agent(question))


if __name__ == "__main__":
    main()
