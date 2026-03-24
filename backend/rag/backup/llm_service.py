#!/usr/bin/env python3
"""
SOCRATIC LLM Service for Qwen 2.5:3b - Step-by-Step Edition
Features progressive Socratic questioning for deeper learning
Version: 3.0 - Progressive Socratic Mode
"""

import requests
import hashlib
import json
import time
from typing import Dict, List, Optional
from functools import lru_cache


class LLMService:
    """Step-by-step Socratic LLM service for academic RAG"""
    
    def __init__(
        self,
        model_name: str = "qwen2.5:3b",
        base_url: str = "http://localhost:11434",
        timeout: int = 60,
        enable_cache: bool = True,
        cache_size: int = 256,
        enable_socratic: bool = True
    ):
        """Initialize Step-by-Step Socratic LLM service"""
        self.model_name = model_name
        self.base_url = base_url
        self.timeout = timeout
        self.api_url = f"{base_url}/api/generate"
        self.enable_cache = enable_cache
        self.enable_socratic = enable_socratic
        
        if enable_cache:
            self._generate_cached = lru_cache(maxsize=cache_size)(self._generate_internal)
        
        self._check_connection()
        mode_str = "🎓 Step-by-Step Socratic" if enable_socratic else "📖 Standard"
        print(f"{mode_str} LLM Service initialized")
    
    def _check_connection(self):
        """Check Ollama connection"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m['name'] for m in models]
                
                if self.model_name in model_names:
                    print(f"✅ LLM connected to Ollama")
                    print(f"   Model: {self.model_name}")
                else:
                    print(f"⚠️  Model '{self.model_name}' not found")
        except:
            print(f"⚠️  Ollama not reachable")
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None,
                 temperature: float = 0.3, max_tokens: int = 120, use_cache: bool = True) -> Dict:
        """Generate response with caching"""
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        
        if use_cache and self.enable_cache:
            cache_key = self._get_cache_key(full_prompt, temperature, max_tokens)
            return self._generate_cached(cache_key, full_prompt, temperature, max_tokens)
        return self._generate_internal(None, full_prompt, temperature, max_tokens)
    
    def _generate_internal(self, cache_key, prompt, temperature, max_tokens) -> Dict:
        """Internal generation"""
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "top_p": 0.7,
                "top_k": 20,
                "repeat_penalty": 1.3,
                "num_ctx": 1024,
                "num_thread": 4
            }
        }
        
        try:
            start_time = time.time()
            response = requests.post(self.api_url, json=payload, timeout=self.timeout)
            elapsed = time.time() - start_time
            response.raise_for_status()
            result = response.json()
            
            return {
                "response": result.get("response", ""),
                "model": self.model_name,
                "elapsed": round(elapsed, 2),
                "cached": False
            }
        except Exception as e:
            return {"response": f"⚠️ Error: {str(e)}", "error": str(e)}
    
    def generate_with_context(self, query: str, context_chunks: List[str],
                             context_metadata: List[Dict] = None, language: str = "en",
                             max_context_length: int = 600, mode: str = "socratic",
                             step: int = 1) -> Dict:
        """Generate with step-by-step Socratic support"""
        context_chunks = self._truncate_context(context_chunks[:2], max_context_length)
        context = "\n\n".join([f"[{i+1}] {chunk[:200]}" for i, chunk in enumerate(context_chunks)])
        
        if mode == "socratic" and self.enable_socratic:
            system_prompt = self._build_socratic_prompt(language, step)
            user_prompt = self._build_socratic_user_prompt(query, context, language, step)
            max_tokens = 100
        else:
            system_prompt = self._build_direct_prompt(language)
            user_prompt = self._build_direct_user_prompt(query, context, language)
            max_tokens = 120
        
        result = self.generate(user_prompt, system_prompt, 0.3, max_tokens, True)
        
        if context_metadata:
            result["sources"] = self._format_sources(context_metadata[:2])
        
        result["mode"] = mode
        result["step"] = step if mode == "socratic" else None
        
        return result
    
    def _build_socratic_prompt(self, language: str, step: int) -> str:
        """Build step-specific Socratic prompt"""
        if language == "fr":
            prompts = {
                1: "Tuteur socratique. Pose UNE question d'activation. Commence simple.",
                2: "Tuteur socratique. Pose UNE question de réflexion. Guide vers les concepts clés.",
                3: "Tuteur socratique. Donne UN indice final OU reconnais la compréhension."
            }
        else:
            prompts = {
                1: "Socratic tutor. Ask ONE activation question. Start simple.",
                2: "Socratic tutor. Ask ONE reflective question. Guide to key concepts.",
                3: "Socratic tutor. Give ONE final hint OR acknowledge understanding."
            }
        return prompts.get(step, prompts[1])
    
    def _build_direct_prompt(self, language: str) -> str:
        """Build direct answer prompt"""
        return "Tuteur. Réponds brièvement." if language == "fr" else "Tutor. Answer concisely."
    
    def _build_socratic_user_prompt(self, query: str, context: str, language: str, step: int) -> str:
        """Build step-specific Socratic user prompt"""
        if language == "fr":
            instructions = {
                1: "UNE question d'activation",
                2: "UNE question de réflexion",
                3: "UN indice subtil"
            }
            return f"Contexte:\n{context}\n\nQ: {query}\n\nÉtape {step}/3 - Réponds avec {instructions.get(step)}:"
        else:
            instructions = {
                1: "ONE activation question",
                2: "ONE reflective question",
                3: "ONE subtle hint"
            }
            return f"Context:\n{context}\n\nQ: {query}\n\nStep {step}/3 - Respond with {instructions.get(step)}:"
    
    def _build_direct_user_prompt(self, query: str, context: str, language: str) -> str:
        """Build direct answer prompt"""
        return f"Contexte:\n{context}\n\nQ: {query}\n\nA:" if language == "fr" else f"Context:\n{context}\n\nQ: {query}\n\nA:"
    
    def _truncate_context(self, chunks: List[str], max_words: int) -> List[str]:
        """Truncate context"""
        truncated, word_count = [], 0
        for chunk in chunks:
            chunk_words = len(chunk.split())
            if word_count + chunk_words > max_words:
                remaining = max_words - word_count
                if remaining > 50:
                    truncated.append(' '.join(chunk.split()[:remaining]))
                break
            truncated.append(chunk)
            word_count += chunk_words
        return truncated or chunks[:1]
    
    def _format_sources(self, metadata_list: List[Dict]) -> List[Dict]:
        """Format source citations"""
        sources = []
        for i, meta in enumerate(metadata_list, 1):
            source = {"number": i, "title": meta.get("source", "Unknown"), "type": meta.get("file_type", "document")}
            if "page" in meta or "start_page" in meta:
                source["page"] = meta.get("page") or meta.get("start_page")
            if "start_time_formatted" in meta:
                source["timestamp"] = meta["start_time_formatted"]
            if "topic" in meta:
                source["topic"] = meta["topic"]
            sources.append(source)
        return sources
    
    def _get_cache_key(self, prompt: str, temperature: float, max_tokens: int) -> str:
        """Generate cache key"""
        return hashlib.md5(f"{prompt}_{temperature}_{max_tokens}".encode()).hexdigest()
    
    def clear_cache(self):
        """Clear response cache"""
        if self.enable_cache and hasattr(self, '_generate_cached'):
            self._generate_cached.cache_clear()
            print("✅ LLM cache cleared")


if __name__ == "__main__":
    llm = LLMService(enable_cache=True, enable_socratic=True)
    print("✅ Step-by-Step Socratic LLM Service ready")