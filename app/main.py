from typing import Annotated, List, TypedDict
from langchain_core.messages import BaseMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from app.config import settings
from app.schemas import RouteDecision, GradeDocuments
from app.guardrails import check_prompt_injection
from app.retriever import hybrid_retrieve_and_rerank
from app.tools import AGENT_TOOLS, get_web_search_tool

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    query: str
    is_safe: bool
    security_msg: str
    route: str
    context: str
    sources: List[str]
    tools_used: List[str]

main_llm = ChatGroq(model=settings.LLM_MODEL, temperature=0.2, api_key=settings.GROQ_API_KEY)
fast_llm = ChatGroq(model=settings.FAST_LLM_MODEL, temperature=0, api_key=settings.GROQ_API_KEY)

router_llm = fast_llm.with_structured_output(RouteDecision)
grader_llm = fast_llm.with_structured_output(GradeDocuments)
agent_llm_with_tools = main_llm.bind_tools(AGENT_TOOLS)

async def security_node(state: AgentState):
    latest_query = state["messages"][-1].content
    is_safe, msg = await check_prompt_injection(latest_query)
    if not is_safe:
        return {
            "query": latest_query,
            "is_safe": False,
            "security_msg": msg,
            "route": "blocked",
            "messages": [AIMessage(content=msg)]
        }
    return {"query": latest_query, "is_safe": True, "security_msg": "Safe"}

async def router_node(state: AgentState):
    decision = await router_llm.ainvoke(
        f"Classify this query: '{state['query']}'. Is it 'general_chat' or 'knowledge_or_action'?"
    )
    return {"route": decision.route}

async def general_chat_node(state: AgentState):
    response = await main_llm.ainvoke(state["messages"])
    return {"messages": [response], "sources": [], "tools_used": []}

async def retrieve_and_grade_node(state: AgentState):
    query = state["query"]
    docs = hybrid_retrieve_and_rerank(query, top_k=4)

    if docs:
        context_text = "\n\n".join([f"[{d.metadata.get('source', 'Doc')}]: {d.page_content}" for d in docs])
        grade = await grader_llm.ainvoke(
            f"Query: {query}\n\nRetrieved Context:\n{context_text}\n\nIs this context relevant to answer the query?"
        )
        if grade.binary_score == "yes":
            sources = list({d.metadata.get("source", "Document") for d in docs})
            return {"context": context_text, "sources": sources}

    try:
        web_tool = get_web_search_tool()
        web_results = await web_tool.ainvoke({"query": query})
        web_context = "\n".join([f"[Web - {r.get('url', '')}]: {r.get('content', '')}" for r in web_results])
        return {"context": web_context, "sources": ["Tavily Web Search"]}
    except Exception:
        return {"context": "No relevant internal documents or web results found.", "sources": []}

async def agent_node(state: AgentState):
    sys_prompt = SystemMessage(content=(
        "You are DocPilot AI, an Enterprise Knowledge & Action Assistant. "
        "Use the provided context to answer clearly. Mention source names if available. "
        "Use tools whenever the user asks to draft an email, create a ticket, or calculate numbers.\n\n"
        f"CONTEXT:\n{state.get('context', '')}"
    ))
    messages = [sys_prompt] + state["messages"]
    response = await agent_llm_with_tools.ainvoke(messages)

    used_tools = list(state.get("tools_used", []))
    if response.tool_calls:
        for tc in response.tool_calls:
            used_tools.append(tc["name"])

    return {"messages": [response], "tools_used": used_tools}

tool_executor_node = ToolNode(AGENT_TOOLS)

def route_after_security(state: AgentState):
    return END if not state["is_safe"] else "router_node"

def route_after_classifier(state: AgentState):
    return "general_chat_node" if state["route"] == "general_chat" else "retrieve_and_grade_node"

def should_continue_tools(state: AgentState):
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "tools"
    return END

def build_graph(checkpointer):
    workflow = StateGraph(AgentState)

    workflow.add_node("security_node", security_node)
    workflow.add_node("router_node", router_node)
    workflow.add_node("general_chat_node", general_chat_node)
    workflow.add_node("retrieve_and_grade_node", retrieve_and_grade_node)
    workflow.add_node("agent_node", agent_node)
    workflow.add_node("tools", tool_executor_node)

    workflow.add_edge(START, "security_node")
    workflow.add_conditional_edges("security_node", route_after_security, {END: END, "router_node": "router_node"})
    workflow.add_conditional_edges("router_node", route_after_classifier, {
        "general_chat_node": "general_chat_node",
        "retrieve_and_grade_node": "retrieve_and_grade_node"
    })
    workflow.add_edge("general_chat_node", END)
    workflow.add_edge("retrieve_and_grade_node", "agent_node")
    workflow.add_conditional_edges("agent_node", should_continue_tools, {"tools": "tools", END: END})
    workflow.add_edge("tools", "agent_node")

    return workflow.compile(checkpointer=checkpointer)
