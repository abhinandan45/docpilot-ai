import os
import json
import shutil
import traceback
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.config import settings
from app.schemas import ChatRequest, ChatResponse, UploadResponse
from app.ingestion import ingest_document, ingest_preloaded_kb
from app.graph import build_graph
from app.sessions import init_session_db, save_message, list_sessions, get_session_messages, delete_session

graph_app = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global graph_app
    init_session_db()
    ingest_preloaded_kb()
    async with AsyncSqliteSaver.from_conn_string(settings.SQLITE_DB_PATH) as checkpointer:
        graph_app = build_graph(checkpointer)
        yield

app = FastAPI(title="DocPilot AI API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model": settings.LLM_MODEL}

@app.get("/documents")
async def get_indexed_documents():
    files = [f for f in os.listdir(settings.KB_DIR) if f.lower().endswith(".pdf")]
    return {"documents": files}

@app.get("/tickets")
async def get_raised_tickets():
    if os.path.exists(settings.TICKETS_PATH):
        with open(settings.TICKETS_PATH, "r", encoding="utf-8") as f:
            return {"tickets": json.load(f)}
    return {"tickets": []}

@app.get("/sessions")
async def fetch_sessions():
    return {"sessions": list_sessions()}

@app.get("/sessions/{session_id}")
async def fetch_session_history(session_id: str):
    return {"session_id": session_id, "messages": get_session_messages(session_id)}

@app.delete("/sessions/{session_id}")
async def remove_session(session_id: str):
    delete_session(session_id)
    return {"status": "deleted", "session_id": session_id}

@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    save_path = os.path.join(settings.KB_DIR, file.filename)
    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    chunks_count = ingest_document(save_path, file.filename)
    return UploadResponse(
        filename=file.filename,
        chunks_created=chunks_count,
        message="PDF indexed into ChromaDB & BM25 successfully."
    )

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    save_message(req.session_id, "user", req.query)
    config = {"configurable": {"thread_id": req.session_id}}
    result = await graph_app.ainvoke({"messages": [HumanMessage(content=req.query)]}, config=config)

    answer = result["messages"][-1].content
    sources = result.get("sources", [])
    save_message(req.session_id, "assistant", answer, sources)

    return ChatResponse(
        session_id=req.session_id,
        answer=answer,
        sources=sources,
        route_taken=result.get("route", "unknown"),
        tools_used=result.get("tools_used", [])
    )

@app.post("/chat/stream")
async def chat_stream_endpoint(req: ChatRequest):
    save_message(req.session_id, "user", req.query)
    config = {"configurable": {"thread_id": req.session_id}}

    async def event_generator():
        sources_sent = []
        full_answer = ""
        try:
            async for event in graph_app.astream_events(
                {"messages": [HumanMessage(content=req.query)]},
                config=config,
                version="v2"
            ):
                kind = event["event"]
                node_name = event.get("metadata", {}).get("langgraph_node", "")

                if kind == "on_chain_start" and node_name in ["security_node", "retrieve_and_grade_node", "tools"]:
                    status_map = {
                        "security_node": "Checking security guardrails...",
                        "retrieve_and_grade_node": "Rewriting query & searching knowledge base...",
                        "tools": "Executing action tool..."
                    }
                    yield f"data: {json.dumps({'type': 'status', 'content': status_map[node_name]})}\n\n"

                elif kind == "on_chain_end" and node_name == "retrieve_and_grade_node":
                    out = event["data"].get("output")
                    if isinstance(out, dict) and out.get("sources"):
                        sources_sent = out["sources"]

                elif kind == "on_chat_model_stream" and node_name in ["agent_node", "general_chat_node"]:
                    chunk = event["data"].get("chunk")
                    if chunk and getattr(chunk, "content", None):
                        full_answer += chunk.content
                        yield f"data: {json.dumps({'type': 'token', 'content': chunk.content})}\n\n"

                elif kind == "on_chain_end" and node_name == "security_node":
                    output = event["data"].get("output")
                    if isinstance(output, dict) and not output.get("is_safe", True):
                        blocked_msg = output.get("security_msg", "Blocked")
                        full_answer = blocked_msg
                        yield f"data: {json.dumps({'type': 'token', 'content': blocked_msg})}\n\n"

            if full_answer:
                save_message(req.session_id, "assistant", full_answer, sources_sent)

            if sources_sent:
                yield f"data: {json.dumps({'type': 'sources', 'content': sources_sent})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            traceback.print_exc()
            yield f"data: {json.dumps({'type': 'token', 'content': f'Backend Error: {str(e)}'})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
