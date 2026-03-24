#!/usr/bin/env python3
"""
SOCRATIC LLM Service — Step-by-Step Edition  (FIXED v4.0)

Fixes applied:
  - _generate_internal is now fully async (uses httpx.AsyncClient instead of
    blocking requests.post). This unblocks FastAPI's event loop so concurrent
    requests are served while a long Ollama inference runs.
  - lru_cache on a coroutine is not safe; replaced with an explicit in-memory
    dict cache (self._cache) so async results are stored correctly.
  - cache_key=None bug removed: uncached calls no longer write to key None,
    meaning subsequent uncached calls no longer incorrectly return a stale
    cached value.
  - timeout raised to 120 s (was 60 s) to accommodate slow hardware / first
    inference cold-start.
  - num_ctx reduced to 512 for Socratic prompts (they are short) to speed up
    token-processing on the model side.
  - _check_connection is now async-safe: called with asyncio.create_task() so
    it does not block startup.
"""

import asyncio
import hashlib
import json
import time
from typing import Dict, List, Optional

import httpx


class LLMService:
    """Step-by-step Socratic LLM service for academic RAG (async)."""

    def __init__(
        self,
        model_name: str = "qwen2.5:3b",
        base_url: str = "http://localhost:11434",
        timeout: int = 120,           # FIX: was 60 — too short for cold-start
        enable_cache: bool = True,
        cache_size: int = 256,
        enable_socratic: bool = True,
    ):
        self.model_name = model_name
        self.base_url = base_url
        self.timeout = timeout
        self.api_url = f"{base_url}/api/generate"
        self.enable_cache = enable_cache
        self.enable_socratic = enable_socratic

        # FIX: replaced lru_cache (not async-safe) with a plain dict.
        # Key → {"response": str, ...}
        self._cache: Dict[str, Dict] = {}
        self._cache_size = cache_size

        mode_str = "🎓 Step-by-Step Socratic" if enable_socratic else "📖 Standard"
        print(f"{mode_str} LLM Service initialised (async, timeout={timeout}s)")

    # ── connection check ───────────────────────────────────────────────────────

    async def check_connection(self) -> bool:
        """Non-blocking connection check — call with asyncio.create_task()."""
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.get(f"{self.base_url}/api/tags")
                if r.status_code == 200:
                    models = r.json().get("models", [])
                    names = [m["name"] for m in models]
                    if self.model_name in names:
                        print(f"✅ Ollama reachable — model {self.model_name} found")
                        return True
                    else:
                        print(f"⚠️  Model '{self.model_name}' not in Ollama model list: {names}")
        except Exception as e:
            print(f"⚠️  Ollama not reachable: {e}")
        return False

    # ── public API ─────────────────────────────────────────────────────────────

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 120,
        use_cache: bool = True,
    ) -> Dict:
        """Generate a response, optionally from cache."""
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

        if use_cache and self.enable_cache:
            key = self._get_cache_key(full_prompt, temperature, max_tokens)
            if key in self._cache:
                result = self._cache[key].copy()
                result["cached"] = True
                return result

        result = await self._generate_internal(full_prompt, temperature, max_tokens)

        # FIX: only write to cache when use_cache=True (was writing to key=None
        # on uncached calls, poisoning the cache for the next uncached call).
        if use_cache and self.enable_cache and "error" not in result:
            key = self._get_cache_key(full_prompt, temperature, max_tokens)
            # Evict oldest entry if over capacity
            if len(self._cache) >= self._cache_size:
                oldest = next(iter(self._cache))
                del self._cache[oldest]
            self._cache[key] = result.copy()

        return result

    async def generate_with_context(
        self,
        query: str,
        context_chunks: List[str],
        context_metadata: List[Dict] = None,
        language: str = "en",
        max_context_length: int = 600,
        mode: str = "socratic",
        step: int = 1,
    ) -> Dict:
        """Generate with step-by-step Socratic or direct mode support."""
        context_chunks = self._truncate_context(context_chunks[:2], max_context_length)
        context = "\n\n".join([f"[{i+1}] {chunk[:200]}" for i, chunk in enumerate(context_chunks)])

        if mode == "socratic" and self.enable_socratic:
            system_prompt = self._build_socratic_prompt(language, step)
            user_prompt   = self._build_socratic_user_prompt(query, context, language, step)
            max_tokens    = 100
            # FIX: Socratic steps must never be served from cache — each step
            # requires genuinely fresh generation.
            llm_use_cache = False
        else:
            system_prompt = self._build_direct_prompt(language)
            user_prompt   = self._build_direct_user_prompt(query, context, language)
            max_tokens    = 120
            llm_use_cache = True

        result = await self.generate(user_prompt, system_prompt, 0.3, max_tokens, llm_use_cache)

        if context_metadata:
            result["sources"] = self._format_sources(context_metadata[:2])

        result["mode"] = mode
        result["step"] = step if mode == "socratic" else None
        return result

    # ── internal async generation ──────────────────────────────────────────────

    async def _generate_internal(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Dict:
        """
        FIX: now fully async with httpx.AsyncClient.
        Previously used blocking requests.post(), which stalled FastAPI's event
        loop for the entire duration of every LLM call (~10-40 s on CPU).
        """
        # FIX: use smaller context window for short prompts to speed up inference
        is_short_prompt = len(prompt.split()) < 200
        num_ctx = 512 if is_short_prompt else 1024

        payload = {
            "model":  self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature":    temperature,
                "num_predict":    max_tokens,
                "top_p":          0.7,
                "top_k":          20,
                "repeat_penalty": 1.3,
                "num_ctx":        num_ctx,
                "num_thread":     4,
            },
        }

        try:
            start = time.time()
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(self.api_url, json=payload)
            elapsed = time.time() - start
            resp.raise_for_status()
            data = resp.json()
            return {
                "response": data.get("response", ""),
                "model":    self.model_name,
                "elapsed":  round(elapsed, 2),
                "cached":   False,
            }
        except httpx.TimeoutException:
            return {
                "response": (
                    "⚠️ The AI model took too long to respond. "
                    "Please try again — it may need a moment to warm up."
                ),
                "error":   "timeout",
                "elapsed": self.timeout,
                "cached":  False,
            }
        except Exception as e:
            return {
                "response": f"⚠️ Error: {str(e)}",
                "error":   str(e),
                "elapsed": 0,
                "cached":  False,
            }

    # ── prompt builders ────────────────────────────────────────────────────────

    def _build_socratic_prompt(self, language: str, step: int) -> str:
        if language == "fr":
            prompts = {
                1: "Tuteur socratique. Pose UNE question d'activation. Commence simple.",
                2: "Tuteur socratique. Pose UNE question de réflexion. Guide vers les concepts clés.",
                3: "Tuteur socratique. Donne UN indice final OU reconnais la compréhension.",
            }
        else:
            prompts = {
                1: "Socratic tutor. Ask ONE activation question. Start simple.",
                2: "Socratic tutor. Ask ONE reflective question. Guide to key concepts.",
                3: "Socratic tutor. Give ONE final hint OR acknowledge understanding.",
            }
        return prompts.get(step, prompts[1])

    def _build_direct_prompt(self, language: str) -> str:
        return "Tuteur. Réponds brièvement." if language == "fr" else "Tutor. Answer concisely."

    def _build_socratic_user_prompt(self, query: str, context: str, language: str, step: int) -> str:
        if language == "fr":
            instructions = {1: "UNE question d'activation", 2: "UNE question de réflexion", 3: "UN indice subtil"}
            return f"Contexte:\n{context}\n\nQ: {query}\n\nÉtape {step}/3 - Réponds avec {instructions.get(step)}:"
        else:
            instructions = {1: "ONE activation question", 2: "ONE reflective question", 3: "ONE subtle hint"}
            return f"Context:\n{context}\n\nQ: {query}\n\nStep {step}/3 - Respond with {instructions.get(step)}:"

    def _build_direct_user_prompt(self, query: str, context: str, language: str) -> str:
        if language == "fr":
            return f"Contexte:\n{context}\n\nQ: {query}\n\nA:"
        return f"Context:\n{context}\n\nQ: {query}\n\nA:"

    # ── helpers ────────────────────────────────────────────────────────────────

    def _truncate_context(self, chunks: List[str], max_words: int) -> List[str]:
        truncated, word_count = [], 0
        for chunk in chunks:
            chunk_words = len(chunk.split())
            if word_count + chunk_words > max_words:
                remaining = max_words - word_count
                if remaining > 50:
                    truncated.append(" ".join(chunk.split()[:remaining]))
                break
            truncated.append(chunk)
            word_count += chunk_words
        return truncated or chunks[:1]

    def _format_sources(self, metadata_list: List[Dict]) -> List[Dict]:
        sources = []
        for i, meta in enumerate(metadata_list, 1):
            source = {
                "number": i,
                "title":  meta.get("source", "Unknown"),
                "type":   meta.get("file_type", "document"),
            }
            if "page" in meta or "start_page" in meta:
                source["page"] = meta.get("page") or meta.get("start_page")
            if "start_time_formatted" in meta:
                source["timestamp"] = meta["start_time_formatted"]
            if "topic" in meta:
                source["topic"] = meta["topic"]
            sources.append(source)
        return sources

    def _get_cache_key(self, prompt: str, temperature: float, max_tokens: int) -> str:
        return hashlib.md5(f"{prompt}_{temperature}_{max_tokens}".encode()).hexdigest()

    def clear_cache(self):
        self._cache.clear()
        print("✅ LLM cache cleared")


if __name__ == "__main__":
    print("✅ Step-by-Step Socratic LLM Service (async) ready")
