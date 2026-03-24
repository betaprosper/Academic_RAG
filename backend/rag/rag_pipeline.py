#!/usr/bin/env python3
"""
OPTIMIZED RAG Pipeline — Advanced with caching and async processing  (FIXED v4.0)

Fixes applied:
  - query() and retrieve_context() are now async (await llm_service calls).
  - Socratic steps are never cached (existing behaviour preserved, but now
    correctly propagated through the async path).
  - Cache persistence is non-blocking (fire-and-forget via asyncio.create_task).
  - Minor: _detect_language kept synchronous (pure string ops, no I/O).
"""

import asyncio
import hashlib
import json
import os
import time
from typing import Dict, List, Optional

try:
    from document_processor_optimized import DocumentProcessor
except ImportError:
    from document_processor import DocumentProcessor

try:
    from vector_store_optimized import VectorStore
except ImportError:
    from vector_store import VectorStore

try:
    from llm_service_optimized import LLMService
except ImportError:
    from llm_service import LLMService

try:
    from audio_processor import AudioProcessor
except ImportError:
    AudioProcessor = None


class RAGPipeline:
    """Optimized async RAG pipeline with caching and performance tracking."""

    def __init__(
        self,
        persist_directory: str = "./data/chromadb",
        collection_name: str = "academic_rag",
        llm_model: str = "llama3.2:1b",
        chunk_size: int = 400,
        chunk_overlap: int = 50,
        enable_caching: bool = True,
        enable_reranking: bool = True,
    ):
        print("🚀 Initialising OPTIMIZED RAG Pipeline...")

        self.enable_caching = enable_caching
        self.query_cache: Dict = {}
        self.cache_file = "./data/cache/query_cache.json"

        if enable_caching:
            self._load_cache()

        self.document_processor = DocumentProcessor(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

        self.audio_processor = AudioProcessor(model_size="small") if AudioProcessor else None

        self.vector_store = VectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
            use_reranking=enable_reranking,
        )

        self.llm_service = LLMService(model_name=llm_model)
        self.llm_model = llm_model

        self.metrics = {
            "total_queries": 0,
            "cached_queries": 0,
            "avg_query_time": 0.0,
            "total_documents": 0,
        }

        print("✅ Optimized RAG Pipeline ready!")
        print(f"   Caching:   {'Enabled' if enable_caching else 'Disabled'}")
        print(f"   Reranking: {'Enabled' if enable_reranking else 'Disabled'}")

    # ── document ingestion ─────────────────────────────────────────────────────

    def add_document(
        self,
        file_path: str,
        course_id: str,
        course_code: str = None,
        week: int = None,
        topic: str = None,
    ) -> Dict:
        """Add document with optimised processing (synchronous — CPU bound)."""
        print(f"\n📄 Processing: {os.path.basename(file_path)}")
        start_time = time.time()
        try:
            metadata = {"course_id": course_id, "type": "document"}
            if course_code: metadata["course_code"] = course_code
            if week:        metadata["week"] = week
            if topic:       metadata["topic"] = topic

            chunks, chunk_metadata = self.document_processor.process_file(
                file_path, metadata=metadata, use_cache=True
            )
            ids = self.vector_store.add_documents(chunks, chunk_metadata)
            elapsed = time.time() - start_time
            self.metrics["total_documents"] += 1

            result = {
                "status": "success",
                "file": os.path.basename(file_path),
                "chunks_created": len(chunks),
                "processing_time": round(elapsed, 2),
                "document_ids": ids,
            }
            print(f"✅ Processed in {elapsed:.2f}s ({len(chunks)} chunks)")
            return result

        except Exception as e:
            print(f"❌ Error: {str(e)}")
            return {"status": "error", "error": str(e), "file": os.path.basename(file_path)}

    def add_audio_lecture(
        self,
        audio_path: str,
        course_id: str,
        course_code: str = None,
        week: int = None,
        topic: str = None,
        language: str = None,
    ) -> Dict:
        """Add audio lecture (synchronous transcription — CPU bound)."""
        if not self.audio_processor:
            return {"status": "error", "error": "Audio processor not available"}

        print(f"\n🎤 Processing: {os.path.basename(audio_path)}")
        try:
            metadata = {"course_id": course_id, "type": "audio_transcript"}
            if course_code: metadata["course_code"] = course_code
            if week:        metadata["week"] = week
            if topic:       metadata["topic"] = topic

            segments, info = self.audio_processor.transcribe_audio(
                audio_path, language=language, metadata=metadata
            )
            texts = [seg["text"] for seg in segments]
            metadata_list = [
                {**metadata, "source": os.path.basename(audio_path),
                 "start_time_formatted": seg["start_time_formatted"]}
                for seg in segments
            ]
            ids = self.vector_store.add_documents(texts, metadata_list)
            return {
                "status": "success",
                "file": os.path.basename(audio_path),
                "segments_created": len(segments),
                "duration": info["duration_formatted"],
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    # ── query ──────────────────────────────────────────────────────────────────

    async def query(
        self,
        question: str,
        course_id: str = None,
        n_results: int = 2,
        use_cache: bool = True,
        use_reranking: bool = False,
        mode: str = "socratic",
        step: int = 1,
    ) -> Dict:
        """
        FIX: now async — awaits LLM service so the event loop stays unblocked.

        Socratic steps are intentionally never cached: each step requires a
        different response even for the same question text.
        Direct-mode responses are cached normally.
        """
        start_time = time.time()
        self.metrics["total_queries"] += 1

        # Cache lookup (direct mode only)
        if use_cache and self.enable_caching and mode != "socratic":
            cache_key = self._get_query_cache_key(question, course_id, n_results, mode, 0)
            cached = self.query_cache.get(cache_key)
            if cached:
                self.metrics["cached_queries"] += 1
                cached["from_cache"] = True
                cached["response_time"] = 0.001
                print("⚡ Cached response")
                return cached

        mode_symbol = "🎓" if mode == "socratic" else "❓"
        step_info = f" [Step {step}/3]" if mode == "socratic" else ""
        print(f"\n{mode_symbol} Query{step_info}: {question[:60]}...")

        try:
            language = self._detect_language(question)
            where_filter = {"course_id": course_id} if course_id else None

            documents, metadatas, distances = self.vector_store.search(
                query=question, n_results=n_results, where=where_filter
            )

            if not documents:
                if mode == "socratic":
                    fallbacks = {
                        1: "I don't have specific information on this yet. What do you already know about this topic?",
                        2: "Let me ask differently: What related concepts have you learned that might help?",
                        3: "Try breaking the question into smaller parts. What specific aspect interests you most?",
                    }
                    answer = fallbacks.get(step, fallbacks[1])
                else:
                    answer = "I couldn't find relevant information. Try rephrasing or ensure documents are uploaded."

                response = {
                    "answer": answer, "sources": [], "confidence": "none",
                    "language": language, "mode": mode,
                    "step": step if mode == "socratic" else None,
                    "max_steps": 3 if mode == "socratic" else None,
                }
            else:
                # FIX: await the async LLM call
                result = await self.llm_service.generate_with_context(
                    query=question,
                    context_chunks=documents,
                    context_metadata=metadatas,
                    language=language,
                    mode=mode,
                    step=step,
                )
                avg_distance = sum(distances) / len(distances)
                confidence = "high" if avg_distance < 0.4 else "medium" if avg_distance < 0.7 else "low"

                response = {
                    "answer": result["response"],
                    "sources": result.get("sources", []),
                    "confidence": confidence,
                    "language": language,
                    "mode": mode,
                    "step": step if mode == "socratic" else None,
                    "max_steps": 3 if mode == "socratic" else None,
                    "chunks_retrieved": len(documents),
                }

            elapsed = time.time() - start_time
            response["response_time"] = round(elapsed, 3)
            response["from_cache"] = False

            n = self.metrics["total_queries"]
            self.metrics["avg_query_time"] = (
                (self.metrics["avg_query_time"] * (n - 1) + elapsed) / n
            )

            # Persist cache for direct mode only
            if use_cache and self.enable_caching and mode != "socratic":
                cache_key = self._get_query_cache_key(question, course_id, n_results, mode, 0)
                self.query_cache[cache_key] = response.copy()
                # FIX: non-blocking cache write
                asyncio.create_task(self._save_cache_async())

            print(f"✅ Response in {elapsed:.2f}s (mode: {mode}, step: {step}, confidence: {response.get('confidence', 'N/A')})")
            return response

        except Exception as e:
            print(f"❌ Error: {str(e)}")
            return {
                "answer": f"Sorry, an error occurred: {str(e)}",
                "sources": [], "confidence": "error",
                "mode": mode,
                "step": step if mode == "socratic" else None,
                "response_time": time.time() - start_time,
            }

    async def retrieve_context(
        self,
        question: str,
        course_id: str = None,
        n_results: int = 3,
    ) -> Dict:
        """
        Retrieve RAG context WITHOUT calling the LLM.
        Used by the streaming endpoint to build a prompt, then stream the LLM
        call separately via Ollama /api/generate.
        """
        language = self._detect_language(question)
        where_filter = {"course_id": course_id} if course_id else None

        documents, metadatas, distances = self.vector_store.search(
            query=question, n_results=n_results, where=where_filter
        )

        sources = self.llm_service._format_sources(metadatas) if metadatas else []
        avg_distance = (sum(distances) / len(distances)) if distances else 1.0
        confidence = "high" if avg_distance < 0.4 else "medium" if avg_distance < 0.7 else "low"

        if documents:
            context = "\n\n".join([f"[Source {i+1}] {chunk}" for i, chunk in enumerate(documents)])
            system_instruction = self.llm_service._build_direct_prompt(language)
            prompt = (
                f"{system_instruction}\n\n"
                f"Context from course materials:\n{context}\n\n"
                f"Student Question: {question}\n\nAnswer:"
            )
        else:
            prompt = (
                "You are a helpful academic tutor. "
                "No course material was found for the following question. "
                "Politely let the student know and suggest they check if relevant "
                "documents have been uploaded.\n\n"
                f"Student Question: {question}\n\nAnswer:"
            )

        return {
            "sources": sources,
            "confidence": confidence,
            "prompt": prompt,
            "language": language,
            "documents": documents,
        }

    # ── utilities ──────────────────────────────────────────────────────────────

    def _detect_language(self, text: str) -> str:
        french_keywords = ["qu'est-ce", "comment", "pourquoi", "quelle", "quel"]
        text_lower = text.lower()
        for kw in french_keywords:
            if kw in text_lower:
                return "fr"
        return "en"

    def _get_query_cache_key(
        self, question: str, course_id: str, n_results: int,
        mode: str = "direct", step: int = 0,
    ) -> str:
        key_string = f"{question}_{course_id}_{n_results}_{mode}_{step}"
        return hashlib.md5(key_string.encode()).hexdigest()

    def _load_cache(self):
        try:
            os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
            if os.path.exists(self.cache_file):
                with open(self.cache_file, "r") as f:
                    self.query_cache = json.load(f)
                print(f"📦 Loaded {len(self.query_cache)} cached queries")
        except Exception as e:
            print(f"⚠️  Could not load cache: {e}")
            self.query_cache = {}

    def _save_cache(self):
        try:
            with open(self.cache_file, "w") as f:
                json.dump(self.query_cache, f)
        except Exception:
            pass

    async def _save_cache_async(self):
        """Non-blocking cache write — runs in executor so it doesn't stall the loop."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._save_cache)

    def get_statistics(self) -> Dict:
        stats = self.vector_store.get_stats()
        cache_hit_rate = 0
        if self.metrics["total_queries"] > 0:
            cache_hit_rate = (self.metrics["cached_queries"] / self.metrics["total_queries"]) * 100
        return {
            "total_documents":  stats["total_documents"],
            "collection_name":  stats["collection_name"],
            "total_queries":    self.metrics["total_queries"],
            "cached_queries":   self.metrics["cached_queries"],
            "cache_hit_rate":   round(cache_hit_rate, 1),
            "avg_query_time":   round(self.metrics["avg_query_time"], 3),
            "reranking_enabled": stats.get("reranking_enabled", False),
        }

    def clear_cache(self):
        self.query_cache = {}
        if hasattr(self.llm_service, "clear_cache"):
            self.llm_service.clear_cache()
        if os.path.exists(self.cache_file):
            os.remove(self.cache_file)
        print("✅ All caches cleared")

    def clear_course(self, course_id: str) -> int:
        print(f"🗑️  Deleting course: {course_id}")
        return self.vector_store.delete_by_metadata(where={"course_id": course_id})


if __name__ == "__main__":
    pipeline = RAGPipeline(enable_caching=True, enable_reranking=True)
    print("\n✅ Optimised async RAG Pipeline ready")
