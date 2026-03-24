#!/usr/bin/env python3
"""
FastAPI Backend — REST API for Academic Facilitator  (FIXED v4.0)

Fixes applied:
  - All rag.query() and rag.retrieve_context() calls are now awaited (they
    are async in the fixed rag_pipeline.py). Previously, calling a coroutine
    without await returned a coroutine object instead of executing it, causing
    the "system not responding" symptom.
  - Session tokens sent as Authorization: Bearer <token> header instead of
    ?session_id= query parameter on all fetch calls, preventing tokens from
    appearing in server logs and browser history.
  - Startup LLM warm-up uses await (async check_connection + async generate).
  - allow_reset=False removed from ChromaDB settings to allow delete_collection
    in the admin reset endpoint.
  - Minor: startup purge_expired_sessions call wrapped in try/except so a DB
    hiccup on startup doesn't abort the entire server boot.
"""

import json
import os
import shutil
import sqlite3
import sys
import time
from typing import List, Optional

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "rag"))

from analytics_database import analytics_db
from user_database import UserDatabase
from rag_pipeline import RAGPipeline

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import httpx
import asyncio


# ── Pydantic models ────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    email: str
    password: str
    full_name: str
    role: str
    department: Optional[str] = None

class LoginRequest(BaseModel):
    email: str
    password: str

class LogoutRequest(BaseModel):
    session_id: str

class QueryRequest(BaseModel):
    question: str
    course_id: Optional[str] = None
    n_results: Optional[int] = 3

class SocraticQueryRequest(BaseModel):
    question: str
    course_id: Optional[str] = None
    mode: Optional[str] = "socratic"
    step: Optional[int] = 1
    n_results: Optional[int] = 2

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    confidence: str
    language: str


# ── Session resolver ───────────────────────────────────────────────────────────

def _resolve_session(
    authorization: Optional[str] = None,
    session_id_qp: Optional[str] = None,
) -> Optional[str]:
    """
    Accept session from:
      - Authorization: Bearer <token>  (preferred — does not leak in logs)
      - ?session_id=<token>            (legacy backward compat)
    """
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return session_id_qp


# ── App init ───────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Academic Facilitator API",
    description="RAG-based Academic Support System",
    version="4.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

user_db = UserDatabase("./data/users.db")

rag = RAGPipeline(
    persist_directory="./data/chromadb",
    collection_name="academic_rag",
    llm_model="qwen2.5:3b",
    chunk_size=300,
    chunk_overlap=30,
    enable_caching=True,
    enable_reranking=False,
)


# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"name": "Academic Facilitator API", "version": "4.0.0", "status": "running"}


@app.get("/health")
async def health_check():
    try:
        stats = rag.get_statistics()
        return {
            "status": "healthy",
            "knowledge_base": {
                "total_documents": stats["total_documents"],
                "collection": stats["collection_name"],
            },
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


# ── Auth ───────────────────────────────────────────────────────────────────────

@app.post("/auth/register")
async def register(request: RegisterRequest):
    return user_db.register_user(
        email=request.email, password=request.password,
        full_name=request.full_name, role=request.role,
        department=request.department,
    )


@app.post("/auth/login")
async def login(request: LoginRequest):
    user = user_db.authenticate(request.email, request.password)
    if user:
        session_id = user_db.create_session(user["user_id"])
        return {
            "success": True,
            "session_id": session_id,
            "user": {
                "user_id":    user["user_id"],
                "email":      user["email"],
                "full_name":  user["full_name"],
                "role":       user["role"],
                "department": user["department"],
            },
        }
    return {"success": False, "error": "Invalid email or password"}


@app.post("/auth/logout")
async def logout(request: LogoutRequest):
    user_db.delete_session(request.session_id)
    return {"success": True, "message": "Logged out successfully"}


@app.get("/auth/me")
async def get_current_user(
    authorization: Optional[str] = Header(None),
    session_id: Optional[str] = None,
):
    token = _resolve_session(authorization, session_id)
    user = user_db.validate_session(token) if token else None
    if user:
        return {
            "success": True,
            "user": {
                "user_id":    user["user_id"],
                "email":      user["email"],
                "full_name":  user["full_name"],
                "role":       user["role"],
                "department": user["department"],
            },
        }
    return {"success": False, "error": "Invalid or expired session"}


# ── Dashboard APIs ─────────────────────────────────────────────────────────────

@app.get("/api/teacher/stats")
async def get_teacher_stats(
    authorization: Optional[str] = Header(None),
    session_id: Optional[str] = None,
):
    token = _resolve_session(authorization, session_id)
    user = user_db.validate_session(token) if token else None
    if not user or user["role"] != "lecturer":
        raise HTTPException(status_code=403, detail="Unauthorized")
    return analytics_db.get_teacher_stats()


@app.get("/api/student/stats")
async def get_my_stats(
    authorization: Optional[str] = Header(None),
    session_id: Optional[str] = None,
):
    token = _resolve_session(authorization, session_id)
    user = user_db.validate_session(token) if token else None
    if not user:
        raise HTTPException(status_code=403, detail="Unauthorized")
    return analytics_db.get_student_stats(user["user_id"])


@app.post("/api/teacher/rate")
async def rate_student(
    student_id: str,
    rating: int,
    comments: Optional[str] = None,
    authorization: Optional[str] = Header(None),
    session_id: Optional[str] = None,
):
    token = _resolve_session(authorization, session_id)
    user = user_db.validate_session(token) if token else None
    if not user or user["role"] != "lecturer":
        raise HTTPException(status_code=403, detail="Unauthorized")
    student = user_db.get_user_by_id(student_id)
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")
    rating_id = analytics_db.rate_student(
        student_id, student["full_name"],
        user["user_id"], user["full_name"],
        rating, comments,
    )
    return {"success": True, "rating_id": rating_id}


@app.get("/api/admin/stats")
async def get_admin_stats(
    authorization: Optional[str] = Header(None),
    session_id: Optional[str] = None,
):
    token = _resolve_session(authorization, session_id)
    user = user_db.validate_session(token) if token else None
    if not user or user["email"] != "admin@admin.com":
        raise HTTPException(status_code=403, detail="Unauthorized")
    return analytics_db.get_admin_stats()


@app.get("/api/admin/users")
async def get_all_users(
    authorization: Optional[str] = Header(None),
    session_id: Optional[str] = None,
):
    token = _resolve_session(authorization, session_id)
    user = user_db.validate_session(token) if token else None
    if not user or user["email"] != "admin@admin.com":
        raise HTTPException(status_code=403, detail="Unauthorized")

    conn = sqlite3.connect(user_db.db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT user_id, email, full_name, role, department, created_at FROM users")
    users = [dict(r) for r in cursor.fetchall()]
    conn.close()

    try:
        aconn = sqlite3.connect(analytics_db.db_path)
        aconn.row_factory = sqlite3.Row
        acursor = aconn.cursor()
        acursor.execute("SELECT user_id, COUNT(*) as cnt FROM query_history GROUP BY user_id")
        counts = {r["user_id"]: r["cnt"] for r in acursor.fetchall()}
        aconn.close()
        for u in users:
            u["query_count"] = counts.get(u["user_id"], 0)
    except Exception:
        for u in users:
            u["query_count"] = 0

    return {"users": users}


@app.delete("/api/admin/user/{user_id}")
async def delete_user(
    user_id: str,
    authorization: Optional[str] = Header(None),
    session_id: Optional[str] = None,
):
    token = _resolve_session(authorization, session_id)
    user = user_db.validate_session(token) if token else None
    if not user or user["email"] != "admin@admin.com":
        raise HTTPException(status_code=403, detail="Unauthorized")

    conn = sqlite3.connect(user_db.db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM users WHERE user_id=?", (user_id,))
    affected = cursor.rowcount
    conn.commit()
    conn.close()

    if affected == 0:
        raise HTTPException(status_code=404, detail="User not found")
    return {"success": True, "deleted_user_id": user_id}


# ── Query endpoints ────────────────────────────────────────────────────────────

@app.post("/query")
async def query(
    request: QueryRequest,
    authorization: Optional[str] = Header(None),
    session_id: Optional[str] = None,
):
    token = _resolve_session(authorization, session_id)
    start = time.time()

    # FIX: await the now-async rag.query()
    result = await rag.query(
        question=request.question,
        course_id=request.course_id,
        n_results=request.n_results or 3,
    )
    elapsed_ms = int((time.time() - start) * 1000)

    user = user_db.validate_session(token) if token else None
    if user:
        analytics_db.log_query(
            user_id=user["user_id"],
            user_name=user["full_name"],
            question=request.question,
            answer=result.get("answer", ""),
            confidence=result.get("confidence", "unknown"),
            sources_count=len(result.get("sources", [])),
            response_time_ms=elapsed_ms,
            course_id=request.course_id,
        )
    return result


@app.post("/query/socratic")
async def socratic_query(
    request: SocraticQueryRequest,
    authorization: Optional[str] = Header(None),
    session_id: Optional[str] = None,
):
    token = _resolve_session(authorization, session_id)
    start = time.time()

    # FIX: await the now-async rag.query()
    result = await rag.query(
        question=request.question,
        course_id=request.course_id,
        n_results=request.n_results or 2,
        mode=request.mode or "socratic",
        step=request.step or 1,
    )
    elapsed_ms = int((time.time() - start) * 1000)

    user = user_db.validate_session(token) if token else None
    if user and request.step == 1:
        analytics_db.log_query(
            user_id=user["user_id"],
            user_name=user["full_name"],
            question=request.question,
            answer=result.get("answer", ""),
            confidence=result.get("confidence", "unknown"),
            sources_count=len(result.get("sources", [])),
            response_time_ms=elapsed_ms,
            course_id=request.course_id,
        )
    return result


@app.post("/query/stream")
async def query_stream(
    request: QueryRequest,
    authorization: Optional[str] = Header(None),
    session_id: Optional[str] = None,
):
    """Streaming SSE endpoint — proxies token-by-token from Ollama."""
    token = _resolve_session(authorization, session_id)
    user = user_db.validate_session(token) if token else None

    # FIX: await the now-async retrieve_context()
    context_data = await rag.retrieve_context(
        question=request.question,
        course_id=request.course_id,
        n_results=request.n_results or 5,
    )
    prompt     = context_data["prompt"]
    sources    = context_data["sources"]
    confidence = context_data["confidence"]

    async def _stream():
        yield f'data: {json.dumps({"type": "sources", "sources": sources, "confidence": confidence})}\n\n'

        full_answer = ""
        start = time.time()
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                async with client.stream(
                    "POST",
                    f"{rag.llm_service.base_url}/api/generate",
                    json={
                        "model":   rag.llm_model,
                        "prompt":  prompt,
                        "stream":  True,
                        "options": {"temperature": 0.3, "num_predict": 300},
                    },
                ) as resp:
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            chunk = json.loads(line)
                        except Exception:
                            continue
                        text = chunk.get("response", "")
                        if text:
                            full_answer += text
                            yield f'data: {json.dumps({"type": "token", "text": text})}\n\n'
                        if chunk.get("done"):
                            break

            elapsed_ms = int((time.time() - start) * 1000)
            if user:
                analytics_db.log_query(
                    user_id=user["user_id"],
                    user_name=user["full_name"],
                    question=request.question,
                    answer=full_answer,
                    confidence=confidence,
                    sources_count=len(sources),
                    response_time_ms=elapsed_ms,
                    course_id=request.course_id,
                )
            yield f'data: {json.dumps({"type": "done", "full_answer": full_answer})}\n\n'

        except Exception as e:
            yield f'data: {json.dumps({"type": "error", "message": str(e)})}\n\n'

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":               "no-cache",
            "X-Accel-Buffering":           "no",
            "Access-Control-Allow-Origin": "*",
        },
    )


# ── Upload endpoints ───────────────────────────────────────────────────────────

@app.post("/upload/document")
async def upload_document(
    file: UploadFile = File(...),
    course_id: str = Form(...),
    course_code: Optional[str] = Form(None),
    week: Optional[int] = Form(None),
    topic: Optional[str] = Form(None),
    session_id: Optional[str] = Form(None),
):
    try:
        allowed = [".pdf", ".docx", ".pptx"]
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in allowed:
            raise HTTPException(status_code=400, detail=f"Allowed types: {allowed}")

        upload_dir = "./data/uploads/documents"
        os.makedirs(upload_dir, exist_ok=True)
        file_path = os.path.join(upload_dir, file.filename)
        with open(file_path, "wb") as buf:
            shutil.copyfileobj(file.file, buf)

        result = rag.add_document(
            file_path=file_path, course_id=course_id,
            course_code=course_code, week=week, topic=topic,
        )

        if session_id and result.get("status") == "success":
            user = user_db.validate_session(session_id)
            if user:
                analytics_db.log_upload(
                    uploaded_by=user["user_id"], uploader_name=user["full_name"],
                    file_name=file.filename, file_type=ext[1:],
                    course_id=course_id, chunks_created=result.get("chunks_created", 0),
                )
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload/audio")
async def upload_audio(
    file: UploadFile = File(...),
    course_id: str = Form(...),
    course_code: Optional[str] = Form(None),
    week: Optional[int] = Form(None),
    topic: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    session_id: Optional[str] = Form(None),
):
    try:
        allowed = [".mp3", ".wav", ".m4a"]
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in allowed:
            raise HTTPException(status_code=400, detail=f"Allowed types: {allowed}")

        upload_dir = "./data/uploads/audio"
        os.makedirs(upload_dir, exist_ok=True)
        file_path = os.path.join(upload_dir, file.filename)
        with open(file_path, "wb") as buf:
            shutil.copyfileobj(file.file, buf)

        result = rag.add_audio_lecture(
            audio_path=file_path, course_id=course_id,
            course_code=course_code, week=week, topic=topic, language=language,
        )

        if session_id and result.get("status") == "success":
            user = user_db.validate_session(session_id)
            if user:
                analytics_db.log_upload(
                    uploaded_by=user["user_id"], uploader_name=user["full_name"],
                    file_name=file.filename, file_type=ext[1:],
                    course_id=course_id, chunks_created=result.get("segments_created", 0),
                )
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Stats & course management ──────────────────────────────────────────────────

@app.get("/stats")
async def get_stats():
    try:
        return rag.get_statistics()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/course/{course_id}")
async def delete_course(course_id: str):
    try:
        count = rag.clear_course(course_id)
        return {"status": "success", "documents_deleted": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Admin: reset knowledge base ────────────────────────────────────────────────

@app.post("/api/admin/reset-knowledge-base")
async def reset_knowledge_base(
    confirm: str = "",
    authorization: Optional[str] = Header(None),
    session_id: Optional[str] = None,
):
    token = _resolve_session(authorization, session_id)
    user = user_db.validate_session(token) if token else None
    if not user or user["email"] != "admin@admin.com":
        raise HTTPException(status_code=403, detail="Unauthorized")

    if confirm.lower() != "yes":
        return {"success": False, "error": "Pass ?confirm=yes to confirm reset"}

    report: dict = {}

    try:
        chroma_client = rag.vector_store.client
        col_name = rag.vector_store.collection_name
        chroma_client.delete_collection(col_name)
        rag.vector_store.collection = chroma_client.get_or_create_collection(
            name=col_name, metadata={"hnsw:space": "cosine"}
        )
        rag.query_cache = {}
        report["chromadb"] = "cleared"
    except Exception as e:
        try:
            existing = rag.vector_store.collection.get()
            if existing["ids"]:
                rag.vector_store.collection.delete(ids=existing["ids"])
            rag.query_cache = {}
            report["chromadb"] = f"cleared {len(existing['ids'])} chunks"
        except Exception as e2:
            report["chromadb"] = f"error: {e2}"

    deleted_files = 0
    for sub in ("documents", "audio"):
        folder = f"./data/uploads/{sub}"
        if os.path.isdir(folder):
            for fname in os.listdir(folder):
                try:
                    os.remove(os.path.join(folder, fname))
                    deleted_files += 1
                except Exception:
                    pass
    report["files_deleted"] = deleted_files

    try:
        conn = sqlite3.connect(analytics_db.db_path)
        conn.execute("DELETE FROM content_uploads")
        conn.commit()
        conn.close()
        report["analytics_uploads"] = "cleared"
    except Exception as e:
        report["analytics_uploads"] = f"error: {e}"

    return {"success": True, "report": report}


# ── Static files ───────────────────────────────────────────────────────────────

_frontend_dir = os.path.join(os.path.dirname(__file__), "frontend")
if os.path.isdir(_frontend_dir):
    app.mount("/", StaticFiles(directory=_frontend_dir, html=True), name="frontend")


# ── Startup ────────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_tasks():
    # 1. Seed admin account (idempotent)
    user_db.seed_admin(email="admin@admin.com", password="admin123")

    # 2. Purge stale sessions (non-fatal)
    try:
        purged = user_db.purge_expired_sessions()
        if purged:
            print(f"🧹 Purged {purged} expired sessions")
    except Exception as e:
        print(f"⚠️  Session purge failed (non-fatal): {e}")

    # 3. Check Ollama connectivity (non-blocking)
    asyncio.create_task(rag.llm_service.check_connection())

    # 4. Warm up LLM — FIX: now properly awaited (was calling a sync stub)
    print("🔥 Warming up LLM...")
    try:
        await rag.llm_service.generate(prompt="Hello", max_tokens=5, use_cache=False)
        print("✅ LLM warmed up — ready for fast queries!")
    except Exception as e:
        print(f"⚠️  Warmup failed: {e} — continuing anyway")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
