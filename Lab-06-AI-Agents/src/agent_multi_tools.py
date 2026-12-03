"""
PUSL 3205 - Lab Sheet 6 - Part A exercise
Desktop AI agent with MULTIPLE tools (Ollama llama3.2:3b + LangChain)

Tools:
  1. open_calculator      - Windows Calculator
  2. get_current_datetime - date and time
  3. open_notepad         - Notepad + typed text
  4. search_files         - find files by name / extension
  5. create_text_file     - create a .txt file
  6. get_system_info      - OS, processor, memory
"""

import os
import fnmatch
import platform
import subprocess
import time
from datetime import datetime

import psutil                 # system information (pip install psutil)
import pyautogui              # keyboard / mouse automation
import pygetwindow as gw      # find and activate windows

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

MODEL = "llama3.2:3b"
MAX_STEPS = 5   # safety limit so the agent can never loop forever

llm = ChatOllama(model=MODEL, temperature=0)


# ---------------------------------------------------------------- helpers
def _wait_for_window(match, timeout=15):
    """Wait until a window whose title satisfies match(title) exists."""
    end = time.time() + timeout
    while time.time() < end:
        for w in gw.getAllWindows():
            if w.title and match(w.title):
                return w
        time.sleep(0.5)
    return None


def _bring_to_front(win):
    try:
        if win.isMinimized:
            win.restore()
        win.activate()
    except Exception:
        pass  # pygetwindow sometimes raises a harmless error even when it worked
    time.sleep(1.5)


def _fmt(value):
    if isinstance(value, float):
        value = round(value, 10)
        if value == int(value):
            return str(int(value))
    return str(value)


# ------------------------------------------------------------------ tools
@tool
def open_calculator(expression: str) -> str:
    """Open Windows Calculator and enter a mathematical expression such as 25*4.
    Use this for every calculation."""
    expr = (expression.replace("×", "*").replace("÷", "/")
            .replace("x", "*").replace("X", "*"))
    allowed = set("0123456789+-*/(). ")

    if not expr.strip() or not all(c in allowed for c in expr) or "**" in expr:
        return "Invalid mathematical expression."

    try:  # compute the real answer in Python so the LLM never has to guess it
        value = _fmt(eval(expr, {"__builtins__": {}}, {}))
    except Exception:
        return "Could not calculate that expression."

    print("\n[EXECUTING] Opening Windows Calculator...")
    subprocess.Popen("calc.exe")
    win = _wait_for_window(lambda t: "calculator" in t.lower())
    if not win:
        return f"Calculator window not found. The answer is {value}."

    _bring_to_front(win)
    pyautogui.click(win.left + 150, win.top + 100)
    pyautogui.write(expr.replace(" ", ""), interval=0.2)
    pyautogui.press("enter")
    time.sleep(1)

    print("[SUCCESS] Expression entered into Calculator.")
    return f"Entered {expr} into Windows Calculator. Result: {value}"


@tool
def get_current_datetime() -> str:
    """Get today's date, the day of the week and the current time."""
    return datetime.now().strftime("Today is %A, %d %B %Y. The time is %I:%M %p.")


@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and type the given text into it."""
    print("\n[EXECUTING] Opening Notepad...")
    subprocess.Popen("notepad.exe")
    win = _wait_for_window(lambda t: t.lower().endswith("notepad"))
    if not win:
        return "Notepad window not found."

    _bring_to_front(win)
    pyautogui.click(win.left + win.width // 2, win.top + win.height // 2)
    time.sleep(0.5)
    pyautogui.write(text, interval=0.05)

    print("[SUCCESS] Text written in Notepad.")
    return f"Opened Notepad and wrote: {text}"


@tool
def search_files(directory: str, pattern: str) -> str:
    """Search for files by name or extension inside a directory and its sub-folders.
    directory = folder path such as D:\\MSC AI.
    pattern = part of a file name, or an extension such as pdf, .pdf or *.pdf."""
    directory = directory.strip().strip('"')
    if not os.path.isdir(directory):
        return f"Directory not found: {directory}"

    p = pattern.strip().lower()
    common_ext = {"pdf", "txt", "docx", "doc", "xlsx", "csv", "py", "png",
                  "jpg", "pptx", "md", "json"}
    if p.startswith("*."):
        p = p[1:]                       # "*.pdf" -> ".pdf"
    if p in common_ext:
        p = "." + p                     # "pdf"   -> ".pdf"

    def matches(name):
        n = name.lower()
        if "*" in p or "?" in p:
            return fnmatch.fnmatch(n, p)
        if p.startswith("."):
            return n.endswith(p)
        return p in n

    found = []
    for root, _dirs, files in os.walk(directory):
        for f in files:
            if matches(f):
                found.append(os.path.join(root, f))
                if len(found) >= 50:
                    break
        if len(found) >= 50:
            break

    if not found:
        return f"No files matching '{pattern}' found in {directory}."
    return f"Found {len(found)} file(s):\n" + "\n".join(found)


@tool
def create_text_file(file_path: str, content: str) -> str:
    """Create a new text file at the given full path (for example D:\\MSC AI\\test.txt)
    and write the given content into it."""
    path = file_path.strip().strip('"')
    folder = os.path.dirname(path)
    if folder and not os.path.isdir(folder):
        return f"Folder not found: {folder}"
    if os.path.exists(path):
        return f"File already exists, nothing was changed: {path}"
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Created file {path} with the content: {content}"


@tool
def get_system_info() -> str:
    """Get the operating system, processor and memory (RAM) of this computer."""
    mem = psutil.virtual_memory()
    return (
        f"OS: {platform.system()} {platform.release()} ({platform.version()})\n"
        f"Processor: {platform.processor()}\n"
        f"CPU cores: {psutil.cpu_count(logical=False)} physical, "
        f"{psutil.cpu_count(logical=True)} logical\n"
        f"RAM: {mem.total / 1024 ** 3:.1f} GB total, "
        f"{mem.available / 1024 ** 3:.1f} GB available"
    )


# --------------------------------------------------------- register tools
tools = [open_calculator, get_current_datetime, open_notepad,
         search_files, create_text_file, get_system_info]
tool_map = {t.name: t for t in tools}
agent = llm.bind_tools(tools)

SYSTEM_PROMPT = r"""
You are a desktop AI agent running on Windows. Use your tools to do what the user asks.

Tool rules:
- Maths or calculations -> open_calculator. Pass the full expression (example: 25*4). Never calculate yourself.
- Date, day or time -> get_current_datetime.
- "Open Notepad and write ..." -> open_notepad. Pass only the text to write.
- Finding files -> search_files. Pass the folder path and the file name or extension.
- "Create a file called X in folder Y with Z" -> create_text_file. Pass the full path (example: D:\MSC AI\test.txt) and the content.
- Computer specifications, operating system, processor or memory -> get_system_info.

After a tool returns, give the user a short final answer based only on the tool result.
Do not call the same tool again.
"""


# ------------------------------------------------------------ agent loop
def run_agent(question):
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=question)]

    for _ in range(MAX_STEPS):
        response = agent.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            return response.content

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

            print("[TOOL RESULT]", result)
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Stopped: too many tool calls. Please rephrase your request."


def main():
    print("\n===================================")
    print(" DESKTOP AI AGENT - MULTIPLE TOOLS")
    print("===================================")
    print("(Type 'exit' to quit. While a tool is typing, do not touch the mouse or keyboard.)")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        print("\nAgent:", run_agent(question))


if __name__ == "__main__":
    main()
