import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama

SCOPES = ["https://www.googleapis.com/auth/calendar"]
TZ = ZoneInfo("Asia/Colombo")

# ---------- Google authentication ----------
def get_calendar_service():
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            creds = flow.run_local_server(port=0)   # opens browser for login
        with open("token.json", "w") as f:
            f.write(creds.to_json())
    return build("calendar", "v3", credentials=creds)

# ---------- Tool 1: today's schedule ----------
@tool
def get_todays_schedule() -> str:
    """Get all events on the user's Google Calendar for today.
    Use this when the user asks about today's schedule or what they have on today."""
    service = get_calendar_service()
    now = datetime.now(TZ)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=1)

    result = service.events().list(
        calendarId="primary",
        timeMin=start.isoformat(),
        timeMax=end.isoformat(),
        singleEvents=True,
        orderBy="startTime",
    ).execute()

    events = result.get("items", [])
    if not events:
        return "No events scheduled for today."
    lines = []
    for e in events:
        s = e["start"].get("dateTime", e["start"].get("date"))
        lines.append(f"- {e.get('summary', '(no title)')} at {s}")
    return "Today's events:\n" + "\n".join(lines)

# ---------- Tool 2: create an event ----------
@tool
def create_calendar_event(summary: str, start_time: str, duration_minutes: int = 60) -> str:
    """Create a new Google Calendar event.
    summary: event title.
    start_time: start in format 'YYYY-MM-DD HH:MM' (24-hour, Sri Lanka time).
    duration_minutes: length of the event in minutes."""
    try:
        start = datetime.strptime(start_time, "%Y-%m-%d %H:%M").replace(tzinfo=TZ)
    except ValueError:
        return "Error: start_time must be in 'YYYY-MM-DD HH:MM' format."
    end = start + timedelta(minutes=int(duration_minutes))

    service = get_calendar_service()
    event = service.events().insert(calendarId="primary", body={
        "summary": summary,
        "start": {"dateTime": start.isoformat(), "timeZone": "Asia/Colombo"},
        "end":   {"dateTime": end.isoformat(),   "timeZone": "Asia/Colombo"},
    }).execute()
    return f"Event '{summary}' created for {start_time}. Link: {event.get('htmlLink')}"

# ---------- LLM + agent loop ----------
tools = [get_todays_schedule, create_calendar_event]
tool_map = {t.name: t for t in tools}
llm = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)

def run_agent(user_input, history):
    now = datetime.now(TZ).strftime("%A, %Y-%m-%d %H:%M")
    if not history:
        history.append(SystemMessage(content=(
            f"You are a helpful calendar assistant. Current date/time: {now} (Asia/Colombo). "
            "Use get_todays_schedule for schedule questions and create_calendar_event "
            "to add events. Convert relative dates like 'tomorrow' to YYYY-MM-DD yourself."
        )))
    history.append(HumanMessage(content=user_input))

    for _ in range(5):                       # safety limit
        response = llm.invoke(history)
        history.append(response)
        if not response.tool_calls:
            return response.content
        for call in response.tool_calls:
            print(f"[TOOL SELECTED] {call['name']}  [ARGS] {call['args']}")
            # Approval step before writing to the calendar
            if call["name"] == "create_calendar_event":
                ok = input(f"Create event {call['args']}? (y/n): ").strip().lower()
                if ok != "y":
                    result = "User declined to create the event."
                else:
                    result = tool_map[call["name"]].invoke(call["args"])
            else:
                result = tool_map[call["name"]].invoke(call["args"])
            print(f"[TOOL RESULT] {result}")
            history.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return "Stopped: too many tool steps."

if __name__ == "__main__":
    history = []
    while True:
        q = input("\nYou: ")
        if q.lower() in ("exit", "quit"):
            break
        print("Agent:", run_agent(q, history))