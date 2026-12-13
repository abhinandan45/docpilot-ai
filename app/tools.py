import json
import uuid
from datetime import datetime
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from app.config import settings

@tool
def draft_professional_email(recipient_role: str, subject: str, body_points: str) -> str:
    """Drafts a formal corporate email when user asks to write or prepare an email."""
    return (
        f"--- DRAFTED EMAIL ---\n"
        f"To: {recipient_role}\n"
        f"Subject: {subject}\n"
        f"Date: {datetime.now().strftime('%Y-%m-%d')}\n\n"
        f"Dear {recipient_role},\n\n"
        f"{body_points}\n\n"
        f"Best regards,\n[Employee Name]\n"
        f"---------------------"
    )

@tool
def create_support_ticket(department: str, issue_summary: str, priority: str = "Medium") -> str:
    """Creates an internal IT or HR support ticket and returns Ticket ID."""
    ticket_id = f"TKT-{uuid.uuid4().hex[:6].upper()}"
    record = {
        "ticket_id": ticket_id,
        "department": department,
        "priority": priority,
        "summary": issue_summary,
        "status": "OPEN",
        "created_at": datetime.now().isoformat()
    }
    return f"Support Ticket Created: {json.dumps(record)}"

@tool
def calculate_numbers(expression: str) -> str:
    """Evaluates mathematical expressions accurately (e.g. '1500 * 4 * 1.18'). Use for leave, allowance, or financial calculations."""
    try:
        allowed_chars = set("0123456789+-*/(). ")
        if not all(c in allowed_chars for c in expression):
            return "Error: Invalid characters in expression."
        result = eval(expression, {"__builtins__": None}, {})
        return f"Calculation Result: {result}"
    except Exception as e:
        return f"Calculation Error: {str(e)}"

def get_web_search_tool():
    return TavilySearchResults(max_results=3, tavily_api_key=settings.TAVILY_API_KEY)

AGENT_TOOLS = [draft_professional_email, create_support_ticket, calculate_numbers]
