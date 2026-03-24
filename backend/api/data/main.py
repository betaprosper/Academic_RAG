#!/usr/bin/env python3
"""
FastAPI Backend - REST API for Academic Facilitator
"""
import sqlite3
import os
import sys
import json
import shutil
import time

# ── Path setup (do this ONCE before any local imports) ──────────────────────
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rag'))

# ── Local imports ────────────────────────────────────────────────────────────
from analytics_database import analytics_db
from user_database import UserDatabase
from rag_pipeline import RAGPipeline

# ── FastAPI imports ──────────────────────────────────────────────────────────
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List, AsyncGenerator
import httpx
import asyncio


# ── Pydantic models ──────────────────────────────────────────────────────────
class RegisterRequest(BaseModel):
    email: str
    password: str
    full_name: str
    role: str
    department: Optional[str] = None

class LoginRequest(BaseModel):
    email: str
    password: str

class QueryRequest(BaseModel):
    question: str
    course_id: Optional[str] = None
    n_results: Optional[int] = 3

class SocraticQueryRequest(BaseModel):
    question: str
    course_id: Optional[str] = None
    mode: Optional[str] = "socratic"  # "socratic" or "direct"
    step: Optional[int] = 1  # Socratic step (1, 2, or 3)
    n_results: Optional[int] = 2

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    confidence: str
    language: str


# ── App initialization ───────────────────────────────────────────────────────
app = FastAPI(
    title="Academic Facilitator API",
    description="RAG-based Academic Support System",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Single instance of each service (initialized once)
user_db = UserDatabase("./data/users.db")

rag = RAGPipeline(
    persist_directory="./data/chromadb",
    collection_name="academic_rag",
    llm_model="qwen2.5:3b",
    chunk_size=300,  # OPTIMIZED: Smaller chunks
    chunk_overlap=30,  # OPTIMIZED: Less overlap
    enable_caching=True,  # OPTIMIZED: Enable caching
    enable_reranking=False  # OPTIMIZED: Disabled for speed
)


# ── Root / health ────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return {"name": "Academic Facilitator API", "version": "1.0.0", "status": "running"}


@app.get("/health")
async def health_check():
    try:
        stats = rag.get_statistics()
        return {
            "status": "healthy",
            "knowledge_base": {
                "total_documents": stats["total_documents"],
                "collection": stats["collection_name"]
            }
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


# ── Auth routes ──────────────────────────────────────────────────────────────
@app.post("/auth/register")
async def register(request: RegisterRequest):
    return user_db.register_user(
        email=request.email,
        password=request.password,
        full_name=request.full_name,
        role=request.role,
        department=request.department
    )


@app.post("/auth/login")
async def login(request: LoginRequest):
    user = user_db.authenticate(request.email, request.password)
    if user:
        session_id = user_db.create_session(user['user_id'])
        return {
            "success": True,
            "session_id": session_id,
            "user": {
                "user_id":    user['user_id'],
                "email":      user['email'],
                "full_name":  user['full_name'],
                "role":       user['role'],
                "department": user['department']
            }
        }
    return {"success": False, "error": "Invalid email or password"}


@app.post("/auth/logout")
async def logout(session_id: str):
    user_db.delete_session(session_id)
    return {"success": True, "message": "Logged out successfully"}


@app.get("/auth/me")
async def get_current_user(session_id: str):
    user = user_db.validate_session(session_id)
    if user:
        return {
            "success": True,
            "user": {
                "user_id":    user['user_id'],
                "email":      user['email'],
                "full_name":  user['full_name'],
                "role":       user['role'],
                "department": user['department']
            }
        }
    return {"success": False, "error": "Invalid or expired session"}


# ── Dashboard API endpoints ──────────────────────────────────────────────────
@app.get("/api/teacher/stats")
async def get_teacher_stats(session_id: str):
    user = user_db.validate_session(session_id)
    if not user or user['role'] != 'lecturer':
        return {"error": "Unauthorized"}
    return analytics_db.get_teacher_stats()


@app.get("/api/student/stats")
async def get_my_stats(session_id: str):
    user = user_db.validate_session(session_id)
    if not user:
        return {"error": "Unauthorized"}
    return analytics_db.get_student_stats(user['user_id'])


@app.post("/api/teacher/rate")
async def rate_student(session_id: str, student_id: str, rating: int, comments: str = None):
    user = user_db.validate_session(session_id)
    if not user or user['role'] != 'lecturer':
        return {"error": "Unauthorized"}
    student = user_db.get_user_by_id(student_id)
    if not student:
        return {"error": "Student not found"}
    rating_id = analytics_db.rate_student(
        student_id, student['full_name'],
        user['user_id'], user['full_name'],
        rating, comments
    )
    return {"success": True, "rating_id": rating_id}


@app.get("/api/admin/stats")
async def get_admin_stats(session_id: str):
    user = user_db.validate_session(session_id)
    if not user or user['email'] != 'admin@admin.com':
        return {"error": "Unauthorized"}
    return analytics_db.get_admin_stats()


@app.get("/api/admin/users")
async def get_all_users(session_id: str):
    user = user_db.validate_session(session_id)
    if not user or user['email'] != 'admin@admin.com':
        return {"error": "Unauthorized"}
    conn = sqlite3.connect(user_db.db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT user_id, email, full_name, role, department, created_at FROM users")
    users = [dict(row) for row in cursor.fetchall()]
    conn.close()

    # Attach query counts from analytics DB
    try:
        aconn = sqlite3.connect(analytics_db.db_path)
        aconn.row_factory = sqlite3.Row
        acursor = aconn.cursor()
        acursor.execute("SELECT user_id, COUNT(*) as cnt FROM query_history GROUP BY user_id")
        counts = {row['user_id']: row['cnt'] for row in acursor.fetchall()}
        aconn.close()
        for u in users:
            u['query_count'] = counts.get(u['user_id'], 0)
    except Exception:
        for u in users:
            u['query_count'] = 0

    return {"users": users}


@app.delete("/api/admin/user/{user_id}")
async def delete_user(user_id: str, session_id: str):
    user = user_db.validate_session(session_id)
    if not user or user['email'] != 'admin@admin.com':
        return {"error": "Unauthorized"}
    conn = sqlite3.connect(user_db.db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
    cursor.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()
    return {"success": True}


# ── Query endpoint (FIX: session_id is now a proper query parameter) ─────────
@app.post("/query", response_model=QueryResponse)
async def query_system(request: QueryRequest, session_id: Optional[str] = None, mode: Optional[str] = "direct", step: Optional[int] = 1):
    """
    Query the RAG system with optional mode and step.
    Pass session_id as a query parameter to enable analytics tracking.
    
    Args:
        mode: "socratic" for guided questions, "direct" for answers (default: direct)
        step: Socratic step number 1-3 (default: 1)
    """
    try:
        start_ms = int(time.time() * 1000)

        result = rag.query(
            question=request.question,
            course_id=request.course_id,
            n_results=request.n_results,
            mode=mode,
            step=step
        )

        elapsed_ms = int(time.time() * 1000) - start_ms

        if session_id:
            user = user_db.validate_session(session_id)
            if user:
                analytics_db.log_query(
                    user_id=user['user_id'],
                    user_name=user['full_name'],
                    question=request.question,
                    answer=result['answer'][:500],
                    confidence=result['confidence'],
                    sources_count=len(result.get('sources', [])),
                    response_time_ms=elapsed_ms,
                    course_id=request.course_id
                )

        return QueryResponse(**result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Step-by-Step Socratic query endpoint ──────────────────────────────────────
@app.post("/query/socratic")
async def query_socratic(request: SocraticQueryRequest, session_id: Optional[str] = None):
    """
    Step-by-Step Socratic query - guides student through progressive questioning
    
    Modes:
    - socratic: Step-by-step questioning (step 1→2→3)
      - Step 1: Activation question
      - Step 2: Reflective question
      - Step 3: Final hint or acknowledgment
    - direct: Traditional direct answer
    
    Examples:
        Step 1: {"question": "What is recursion?", "mode": "socratic", "step": 1}
        → "What happens when you call a function normally?"
        
        Step 2: {"question": "What is recursion?", "mode": "socratic", "step": 2}
        → "What if a function could call itself? What would happen?"
        
        Step 3: {"question": "What is recursion?", "mode": "socratic", "step": 3}
        → "Think about needing a stopping condition. What would prevent infinite loops?"
    """
    try:
        start_ms = int(time.time() * 1000)
        
        result = rag.query(
            question=request.question,
            course_id=request.course_id,
            n_results=request.n_results,
            mode=request.mode,
            step=request.step
        )
        
        elapsed_ms = int(time.time() * 1000) - start_ms
        
        if session_id:
            user = user_db.validate_session(session_id)
            if user:
                analytics_db.log_query(
                    user_id=user['user_id'],
                    user_name=user['full_name'],
                    question=request.question,
                    answer=result['answer'][:500],
                    confidence=result['confidence'],
                    sources_count=len(result.get('sources', [])),
                    response_time_ms=elapsed_ms,
                    course_id=request.course_id
                )
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



# ── Streaming query endpoint ──────────────────────────────────────────────────
@app.post("/query/stream")
async def query_stream(request: QueryRequest, session_id: Optional[str] = None, mode: Optional[str] = "direct", step: Optional[int] = 1):
    """
    Streaming version of /query using Server-Sent Events (SSE) with Socratic support.

    SSE event types:
      data: {"type": "sources",  "sources": [...], "confidence": "..."}
      data: {"type": "token",    "text": "..."}
      data: {"type": "done",     "full_answer": "..."}
      data: {"type": "error",    "message": "..."}
      
    Args:
        mode: "socratic" or "direct"
        step: Socratic step 1-3
    """
    start_ms = int(time.time() * 1000)

    # ── Try to get RAG context separately so we can stream the LLM part ───────
    try:
        context_result = rag.retrieve_context(
            question=request.question,
            course_id=request.course_id,
            n_results=request.n_results
        )
        sources    = context_result.get("sources", [])
        confidence = context_result.get("confidence", "medium")
        prompt     = context_result.get("prompt", request.question)
        use_ollama = True
    except (AttributeError, Exception):
        use_ollama = False

    # ── FALLBACK: full rag.query() → simulate streaming word-by-word ──────────
    if not use_ollama:
        try:
            result = rag.query(
                question=request.question,
                course_id=request.course_id,
                n_results=request.n_results,
                mode=mode,
                step=step
            )
        except Exception as e:
            async def _err():
                yield f'data: {json.dumps({"type":"error","message":str(e)})}\n\n'
            return StreamingResponse(_err(), media_type="text/event-stream",
                headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no","Access-Control-Allow-Origin":"*"})

        answer     = result.get("answer", "")
        sources    = result.get("sources", [])
        confidence = result.get("confidence", "medium")
        elapsed_ms = int(time.time() * 1000) - start_ms

        # Analytics
        if session_id:
            try:
                user = user_db.validate_session(session_id)
                if user:
                    analytics_db.log_query(
                        user_id=user['user_id'], user_name=user['full_name'],
                        question=request.question, answer=answer[:500],
                        confidence=confidence, sources_count=len(sources),
                        response_time_ms=elapsed_ms, course_id=request.course_id
                    )
            except Exception:
                pass

        async def _word_stream():
            yield f'data: {json.dumps({"type":"sources","sources":sources,"confidence":confidence})}\n\n'
            words = answer.split(" ")
            buf = []
            for i, word in enumerate(words):
                buf.append(word)
                if len(buf) == 4 or i == len(words) - 1:
                    yield f'data: {json.dumps({"type":"token","text":" ".join(buf) + " "})}\n\n'
                    buf = []
                    await asyncio.sleep(0.025)
            yield f'data: {json.dumps({"type":"done","full_answer":answer})}\n\n'

        return StreamingResponse(_word_stream(), media_type="text/event-stream",
            headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no","Access-Control-Allow-Origin":"*"})

    # ── NATIVE STREAMING: retrieve_context() succeeded → call Ollama directly ─
    ollama_url   = "http://localhost:11434/api/generate"
    ollama_model = getattr(rag, 'llm_model', 'qwen2.5:3b')

    async def _ollama_stream() -> AsyncGenerator[str, None]:
        full_answer = []
        try:
            # Emit sources immediately — client renders them before first token
            yield f'data: {json.dumps({"type":"sources","sources":sources,"confidence":confidence})}\n\n'

            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream("POST", ollama_url, json={
                    "model":  ollama_model,
                    "prompt": prompt,
                    "stream": True,
                    "options": {"temperature": 0.1}
                }) as resp:
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        token = chunk.get("response", "")
                        if token:
                            full_answer.append(token)
                            yield f'data: {json.dumps({"type":"token","text":token})}\n\n'
                        if chunk.get("done"):
                            break

            answer_text = "".join(full_answer)
            elapsed_ms  = int(time.time() * 1000) - start_ms

            if session_id:
                try:
                    user = user_db.validate_session(session_id)
                    if user:
                        analytics_db.log_query(
                            user_id=user['user_id'], user_name=user['full_name'],
                            question=request.question, answer=answer_text[:500],
                            confidence=confidence, sources_count=len(sources),
                            response_time_ms=elapsed_ms, course_id=request.course_id
                        )
                except Exception:
                    pass

            yield f'data: {json.dumps({"type":"done","full_answer":answer_text})}\n\n'

        except Exception as e:
            yield f'data: {json.dumps({"type":"error","message":str(e)})}\n\n'

    return StreamingResponse(
        _ollama_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":               "no-cache",
            "X-Accel-Buffering":           "no",
            "Access-Control-Allow-Origin": "*",
        }
    )

# ── Upload document (FIX: session_id is now a proper Form field) ─────────────
@app.post("/upload/document")
async def upload_document(
    file: UploadFile = File(...),
    course_id: str = Form(...),
    course_code: Optional[str] = Form(None),
    week: Optional[int] = Form(None),
    topic: Optional[str] = Form(None),
    session_id: Optional[str] = Form(None)   # ← was missing, caused NameError
):
    """Upload and process a document (PDF, DOCX, PPTX)"""
    try:
        allowed_extensions = ['.pdf', '.docx', '.pptx']
        file_ext = os.path.splitext(file.filename)[1].lower()

        if file_ext not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type. Allowed: {allowed_extensions}"
            )

        upload_dir = "./data/uploads/documents"
        os.makedirs(upload_dir, exist_ok=True)
        file_path = os.path.join(upload_dir, file.filename)

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = rag.add_document(
            file_path=file_path,
            course_id=course_id,
            course_code=course_code,
            week=week,
            topic=topic
        )

        # Log to analytics only when session_id is provided and valid
        if session_id and result.get('status') == 'success':
            user = user_db.validate_session(session_id)
            if user:
                analytics_db.log_upload(
                    uploaded_by=user['user_id'],
                    uploader_name=user['full_name'],
                    file_name=file.filename,
                    file_type=file_ext[1:],
                    course_id=course_id,
                    chunks_created=result.get('chunks_created', 0)
                )

        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Upload audio ─────────────────────────────────────────────────────────────
@app.post("/upload/audio")
async def upload_audio(
    file: UploadFile = File(...),
    course_id: str = Form(...),
    course_code: Optional[str] = Form(None),
    week: Optional[int] = Form(None),
    topic: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    session_id: Optional[str] = Form(None)
):
    """Upload and transcribe audio lecture (MP3, WAV, M4A)"""
    try:
        allowed_extensions = ['.mp3', '.wav', '.m4a']
        file_ext = os.path.splitext(file.filename)[1].lower()

        if file_ext not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type. Allowed: {allowed_extensions}"
            )

        upload_dir = "./data/uploads/audio"
        os.makedirs(upload_dir, exist_ok=True)
        file_path = os.path.join(upload_dir, file.filename)

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = rag.add_audio_lecture(
            audio_path=file_path,
            course_id=course_id,
            course_code=course_code,
            week=week,
            topic=topic,
            language=language
        )

        # Log audio upload to analytics
        if session_id and result.get('status') == 'success':
            user = user_db.validate_session(session_id)
            if user:
                analytics_db.log_upload(
                    uploaded_by=user['user_id'],
                    uploader_name=user['full_name'],
                    file_name=file.filename,
                    file_type=file_ext[1:],
                    course_id=course_id,
                    chunks_created=result.get('segments_created', 0)
                )

        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Stats / course management ─────────────────────────────────────────────────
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



# ── Knowledge base reset (admin only) ────────────────────────────────────────
@app.post("/api/admin/reset-knowledge-base")
async def reset_knowledge_base(session_id: str, confirm: str = ""):
    """
    Wipes ChromaDB collection, all uploaded files, and the content_uploads
    analytics table. Requires admin session + confirm=yes query param.
    """
    # Auth check
    user = user_db.validate_session(session_id)
    if not user or user["email"] != "admin@admin.com":
        return {"success": False, "error": "Unauthorized"}

    # Extra safety: caller must pass ?confirm=yes
    if confirm.lower() != "yes":
        return {"success": False, "error": "Pass ?confirm=yes to confirm reset"}

    report = {}

    # 1. Wipe ChromaDB — delete and recreate the collection
    try:
        chroma_client = rag.vector_store.client
        col_name      = rag.vector_store.collection_name
        chroma_client.delete_collection(col_name)
        rag.vector_store.collection = chroma_client.get_or_create_collection(
            name=col_name,
            metadata={"hnsw:space": "cosine"}
        )
        # Also clear the query cache so stale results are gone
        rag.query_cache = {}
        report["chromadb"] = "cleared"
    except Exception as e:
        # Fallback: delete all documents by fetching their IDs first
        try:
            existing = rag.vector_store.collection.get()
            if existing["ids"]:
                rag.vector_store.collection.delete(ids=existing["ids"])
            rag.query_cache = {}
            report["chromadb"] = f"cleared {len(existing['ids'])} chunks"
        except Exception as e2:
            report["chromadb"] = f"error: {e2}"

    # 2. Delete uploaded files on disk
    deleted_files = 0
    for sub in ("documents", "audio"):
        folder = f"./data/uploads/{sub}"
        if os.path.isdir(folder):
            for fname in os.listdir(folder):
                fpath = os.path.join(folder, fname)
                try:
                    os.remove(fpath)
                    deleted_files += 1
                except Exception:
                    pass
    report["files_deleted"] = deleted_files

    # 3. Clear content_uploads table in analytics DB
    try:
        conn = sqlite3.connect(analytics_db.db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM content_uploads")
        conn.commit()
        conn.close()
        report["analytics_uploads"] = "cleared"
    except Exception as e:
        report["analytics_uploads"] = f"error: {e}"

    return {"success": True, "report": report}

# ── Static files (only mount if directory actually exists) ────────────────────
_frontend_dir = os.path.join(os.path.dirname(__file__), "frontend")
if os.path.isdir(_frontend_dir):
    app.mount("/frontend", StaticFiles(directory=_frontend_dir), name="frontend")


# ── Warmup (add before if __name__) ──────────────────────────────────────────
@app.on_event("startup")
async def startup_warmup():
    """Warm up LLM on startup to eliminate cold start delay"""
    print("🔥 Warming up LLM...")
    try:
        _ = rag.llm_service.generate(
            prompt="Hello",
            max_tokens=5,
            use_cache=False
        )
        print("✅ LLM warmed up - ready for fast queries!")
    except Exception as e:
        print(f"⚠️  Warmup failed: {e}")
        print("   Continuing anyway...")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)