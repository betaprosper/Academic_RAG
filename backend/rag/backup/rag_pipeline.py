#!/usr/bin/env python3
"""
OPTIMIZED RAG Pipeline - Advanced with caching and async processing
Features:
- Query caching for instant repeat queries
- Parallel document processing
- Smart retrieval with reranking
- Optimized LLM calls
- Performance metrics
"""

import os
import time
import hashlib
import json
from typing import Dict, List, Optional
from functools import lru_cache


# Import optimized components
try:
    from document_processor_optimized import DocumentProcessor
except:
    from document_processor import DocumentProcessor

try:
    from vector_store_optimized import VectorStore
except:
    from vector_store import VectorStore

try:
    from llm_service_optimized import LLMService
except:
    from llm_service import LLMService

try:
    from audio_processor import AudioProcessor
except:
    AudioProcessor = None


class RAGPipeline:
    """Optimized RAG pipeline with caching and performance tracking"""
    
    def __init__(
        self,
        persist_directory: str = "./data/chromadb",
        collection_name: str = "academic_rag",
        llm_model: str = "llama3.2:1b",
        chunk_size: int = 400,
        chunk_overlap: int = 50,
        enable_caching: bool = True,
        enable_reranking: bool = True
    ):
        """
        Initialize optimized RAG pipeline
        
        Args:
            persist_directory: ChromaDB directory
            collection_name: Collection name
            llm_model: Ollama model
            chunk_size: Words per chunk
            chunk_overlap: Overlap between chunks
            enable_caching: Enable query caching
            enable_reranking: Enable result reranking
        """
        print("🚀 Initializing OPTIMIZED RAG Pipeline...")
        
        self.enable_caching = enable_caching
        self.query_cache = {}
        self.cache_file = "./data/cache/query_cache.json"
        
        # Load cache
        if enable_caching:
            self._load_cache()
        
        # Initialize components
        self.document_processor = DocumentProcessor(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        if AudioProcessor:
            self.audio_processor = AudioProcessor(model_size="small")
        else:
            self.audio_processor = None
        
        self.vector_store = VectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
            use_reranking=enable_reranking
        )
        
        self.llm_service = LLMService(
            model_name=llm_model
        )
        self.llm_model = llm_model  # store for streaming endpoint
        
        # Performance tracking
        self.metrics = {
            "total_queries": 0,
            "cached_queries": 0,
            "avg_query_time": 0,
            "total_documents": 0
        }
        
        print("✅ Optimized RAG Pipeline ready!")
        print(f"   Caching: {'Enabled' if enable_caching else 'Disabled'}")
        print(f"   Reranking: {'Enabled' if enable_reranking else 'Disabled'}")
    
    def add_document(
        self,
        file_path: str,
        course_id: str,
        course_code: str = None,
        week: int = None,
        topic: str = None
    ) -> Dict:
        """
        Add document with optimized processing
        
        Args:
            file_path: Document path
            course_id: Course identifier
            course_code: Course code
            week: Week number
            topic: Document topic
        
        Returns:
            Processing results
        """
        print(f"\n📄 Processing: {os.path.basename(file_path)}")
        start_time = time.time()
        
        try:
            # Prepare metadata
            metadata = {
                "course_id": course_id,
                "type": "document"
            }
            
            if course_code:
                metadata["course_code"] = course_code
            if week:
                metadata["week"] = week
            if topic:
                metadata["topic"] = topic
            
            # Process with caching
            chunks, chunk_metadata = self.document_processor.process_file(
                file_path, 
                metadata=metadata,
                use_cache=True
            )
            
            # Add to vector store
            ids = self.vector_store.add_documents(chunks, chunk_metadata)
            
            elapsed = time.time() - start_time
            self.metrics["total_documents"] += 1
            
            result = {
                "status": "success",
                "file": os.path.basename(file_path),
                "chunks_created": len(chunks),
                "processing_time": round(elapsed, 2),
                "document_ids": ids
            }
            
            print(f"✅ Processed in {elapsed:.2f}s ({len(chunks)} chunks)")
            
            return result
        
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            return {
                "status": "error",
                "error": str(e),
                "file": os.path.basename(file_path)
            }
    
    def add_audio_lecture(
        self,
        audio_path: str,
        course_id: str,
        course_code: str = None,
        week: int = None,
        topic: str = None,
        language: str = None
    ) -> Dict:
        """Add audio lecture (if audio processor available)"""
        if not self.audio_processor:
            return {"status": "error", "error": "Audio processor not available"}
        
        print(f"\n🎤 Processing: {os.path.basename(audio_path)}")
        
        try:
            metadata = {
                "course_id": course_id,
                "type": "audio_transcript"
            }
            
            if course_code:
                metadata["course_code"] = course_code
            if week:
                metadata["week"] = week
            if topic:
                metadata["topic"] = topic
            
            # Transcribe
            segments, info = self.audio_processor.transcribe_audio(
                audio_path,
                language=language,
                metadata=metadata
            )
            
            # Extract texts
            texts = [seg["text"] for seg in segments]
            metadata_list = [
                {
                    **metadata,
                    "source": os.path.basename(audio_path),
                    "start_time_formatted": seg["start_time_formatted"]
                }
                for seg in segments
            ]
            
            # Add to vector store
            ids = self.vector_store.add_documents(texts, metadata_list)
            
            return {
                "status": "success",
                "file": os.path.basename(audio_path),
                "segments_created": len(segments),
                "duration": info["duration_formatted"]
            }
        
        except Exception as e:
            return {
                "status": "error",
                "error": str(e)
            }
    
    def query(
        self,
        question: str,
        course_id: str = None,
        n_results: int = 2,
        use_cache: bool = True,
        use_reranking: bool = False,
        mode: str = "socratic",
        step: int = 1  # NEW: Socratic step (1, 2, or 3)
    ) -> Dict:
        """
        Query with STEP-BY-STEP SOCRATIC or DIRECT mode
        
        Args:
            question: Student question
            course_id: Course filter
            n_results: Number of chunks
            use_cache: Use cached response
            use_reranking: Use reranking (disabled)
            mode: "socratic" for guided questions, "direct" for answers
            step: Socratic step number (1=first, 2=follow-up, 3=final hint)
        
        Returns:
            Response dictionary with mode and step info
        """
        start_time = time.time()
        self.metrics["total_queries"] += 1
        
        # Check cache
        if use_cache and self.enable_caching:
            cache_key = self._get_query_cache_key(question, course_id, n_results)
            cached = self.query_cache.get(cache_key)
            
            if cached:
                self.metrics["cached_queries"] += 1
                cached["from_cache"] = True
                cached["response_time"] = 0.001
                print(f"⚡ Cached response")
                return cached
        
        mode_symbol = "🎓" if mode == "socratic" else "❓"
        step_info = f" [Step {step}/3]" if mode == "socratic" else ""
        print(f"\n{mode_symbol} Query{step_info}: {question[:60]}...")
        
        try:
            # Detect language
            language = self._detect_language(question)
            
            # Prepare filters
            where_filter = {"course_id": course_id} if course_id else None
            
            # Retrieve context
            documents, metadatas, distances = self.vector_store.search(
                query=question,
                n_results=n_results,
                where=where_filter
            )
            
            if not documents:
                if mode == "socratic":
                    if step == 1:
                        answer = "I don't have specific information on this yet. What do you already know about this topic?"
                    elif step == 2:
                        answer = "Let me ask differently: What related concepts have you learned that might help?"
                    else:
                        answer = "Try breaking the question into smaller parts. What specific aspect interests you most?"
                else:
                    answer = "I couldn't find relevant information. Try rephrasing or ensure documents are uploaded."
                
                response = {
                    "answer": answer,
                    "sources": [],
                    "confidence": "none",
                    "language": language,
                    "mode": mode,
                    "step": step if mode == "socratic" else None,
                    "max_steps": 3 if mode == "socratic" else None
                }
            else:
                # Generate response with selected mode and step
                result = self.llm_service.generate_with_context(
                    query=question,
                    context_chunks=documents,
                    context_metadata=metadatas,
                    language=language,
                    mode=mode,
                    step=step  # Pass current step
                )
                
                # Calculate confidence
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
                    "chunks_retrieved": len(documents)
                }
            
            # Calculate timing
            elapsed = time.time() - start_time
            response["response_time"] = round(elapsed, 3)
            response["from_cache"] = False
            
            # Update metrics
            self.metrics["avg_query_time"] = (
                (self.metrics["avg_query_time"] * (self.metrics["total_queries"] - 1) + elapsed) 
                / self.metrics["total_queries"]
            )
            
            # Cache response
            if use_cache and self.enable_caching:
                cache_key = self._get_query_cache_key(question, course_id, n_results)
                self.query_cache[cache_key] = response.copy()
                self._save_cache()
            
            print(f"✅ Response in {elapsed:.2f}s (mode: {mode}, step: {step}, confidence: {response.get('confidence', 'N/A')})")
            
            return response
        
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            return {
                "answer": f"Sorry, error: {str(e)}",
                "sources": [],
                "confidence": "error",
                "mode": mode,
                "step": step if mode == "socratic" else None,
                "response_time": time.time() - start_time
            }
    
    def _detect_language(self, text: str) -> str:
        """Simple language detection"""
        french_keywords = ["qu'est-ce", "comment", "pourquoi", "quelle", "quel"]
        text_lower = text.lower()
        
        for keyword in french_keywords:
            if keyword in text_lower:
                return "fr"
        
        return "en"
    
    def _get_query_cache_key(self, question: str, course_id: str, n_results: int) -> str:
        """Generate cache key"""
        key_string = f"{question}_{course_id}_{n_results}"
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _load_cache(self):
        """Load query cache from disk"""
        try:
            os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
            if os.path.exists(self.cache_file):
                with open(self.cache_file, 'r') as f:
                    self.query_cache = json.load(f)
                print(f"📦 Loaded {len(self.query_cache)} cached queries")
        except Exception as e:
            print(f"⚠️  Could not load cache: {e}")
            self.query_cache = {}
    
    def _save_cache(self):
        """Save query cache to disk"""
        try:
            with open(self.cache_file, 'w') as f:
                json.dump(self.query_cache, f)
        except:
            pass
    
    def get_statistics(self) -> Dict:
        """Get system statistics"""
        stats = self.vector_store.get_stats()
        
        cache_hit_rate = 0
        if self.metrics["total_queries"] > 0:
            cache_hit_rate = (self.metrics["cached_queries"] / self.metrics["total_queries"]) * 100
        
        return {
            "total_documents": stats["total_documents"],
            "collection_name": stats["collection_name"],
            "total_queries": self.metrics["total_queries"],
            "cached_queries": self.metrics["cached_queries"],
            "cache_hit_rate": round(cache_hit_rate, 1),
            "avg_query_time": round(self.metrics["avg_query_time"], 3),
            "reranking_enabled": stats.get("reranking_enabled", False)
        }
    
    def retrieve_context(
        self,
        question: str,
        course_id: str = None,
        n_results: int = 3,
    ) -> dict:
        """
        Retrieve RAG context WITHOUT calling the LLM.
        Used by the streaming endpoint to get sources + build a prompt,
        then stream the LLM call separately via Ollama /api/generate.
        """
        language = self._detect_language(question)
        where_filter = {"course_id": course_id} if course_id else None

        documents, metadatas, distances = self.vector_store.search(
            query=question,
            n_results=n_results,
            where=where_filter
        )

        sources = self.llm_service._format_sources(metadatas) if metadatas else []

        avg_distance = (sum(distances) / len(distances)) if distances else 1.0
        confidence = "high" if avg_distance < 0.4 else "medium" if avg_distance < 0.7 else "low"

        # Build the same prompt the LLM service would use
        if documents:
            context = "\n\n".join([
                f"Source {i+1}: {chunk}"
                for i, chunk in enumerate(documents)
            ])
            system = self.llm_service._build_system_prompt(language)
            prompt = (
                f"{system}\n\n"
                f"Context from course materials:\n{context}\n\n"
                f"Student Question: {question}\n\n"
                f"Please provide a helpful, concise answer based ONLY on the context above."
            )
        else:
            prompt = question

        return {
            "sources": sources,
            "confidence": confidence,
            "prompt": prompt,
            "language": language,
            "documents": documents,
        }


    def clear_cache(self):
        """Clear all caches"""
        self.query_cache = {}
        if hasattr(self.llm_service, "clear_cache"):
            self.llm_service.clear_cache()
        if os.path.exists(self.cache_file):
            os.remove(self.cache_file)
        print("✅ All caches cleared")
    
    def clear_course(self, course_id: str) -> int:
        """Delete course documents"""
        print(f"🗑️  Deleting course: {course_id}")
        count = self.vector_store.delete_by_metadata(where={"course_id": course_id})
        return count


if __name__ == "__main__":
    pipeline = RAGPipeline(enable_caching=True, enable_reranking=True)
    print("\n✅ Optimized RAG Pipeline ready")
    print(f"   Features:")
    print(f"   - Query caching for instant repeats")
    print(f"   - Smart chunking with overlap")
    print(f"   - Result reranking for accuracy")
    print(f"   - Performance metrics tracking")
    print(f"   - Parallel processing")