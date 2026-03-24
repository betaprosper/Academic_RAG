#!/usr/bin/env python3
"""
OPTIMIZED Document Processor — Advanced RAG with caching  (FIXED v4.0)

Fixes applied:
  - Replaced deprecated PyPDF2 with pypdf (actively maintained successor).
    PyPDF2 has been archived and produces silent extraction failures on many
    modern PDFs. pypdf is a drop-in replacement: same API, better reliability.
    Install: pip install pypdf
  - ThreadPoolExecutor usage preserved for parallel PDF page extraction.
"""

import hashlib
import json
import multiprocessing
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

# FIX: replaced deprecated PyPDF2 with pypdf
from pypdf import PdfReader
import docx
from pptx import Presentation


class DocumentProcessor:
    """Advanced document processor with caching and smart chunking."""

    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 50,
        cache_dir: str = "./data/cache/documents",
        max_workers: int = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.cache_dir = cache_dir
        self.max_workers = max_workers or max(1, multiprocessing.cpu_count() - 1)
        self.supported_formats = [".pdf", ".docx", ".pptx", ".txt", ".md"]

        os.makedirs(cache_dir, exist_ok=True)
        print(f"📄 Document Processor initialised (chunk_size={chunk_size}, overlap={chunk_overlap})")

    # ── public API ─────────────────────────────────────────────────────────────

    def process_file(
        self,
        file_path: str,
        metadata: Dict = None,
        use_cache: bool = True,
    ) -> Tuple[List[str], List[Dict]]:
        if use_cache:
            cached = self._load_from_cache(file_path)
            if cached:
                print(f"✅ Loaded from cache: {os.path.basename(file_path)}")
                return cached

        file_ext = os.path.splitext(file_path)[1].lower()
        if file_ext not in self.supported_formats:
            raise ValueError(f"Unsupported: {file_ext}. Supported: {self.supported_formats}")

        try:
            if file_ext == ".pdf":
                text, page_info = self._extract_pdf(file_path)
            elif file_ext == ".docx":
                text, page_info = self._extract_docx(file_path)
            elif file_ext == ".pptx":
                text, page_info = self._extract_pptx(file_path)
            elif file_ext in (".txt", ".md"):
                text, page_info = self._extract_text(file_path)
            else:
                raise ValueError(f"Unsupported: {file_ext}")
        except Exception as e:
            raise ValueError(f"Error extracting {file_ext.upper()}: {str(e)}")

        text = self._clean_text(text)
        if not text or len(text.strip()) < 10:
            raise ValueError("Document empty or no extractable text")

        chunks = self._chunk_text_with_overlap(text)

        base_metadata = metadata or {}
        chunk_metadata = []
        for i, chunk in enumerate(chunks):
            meta = {
                "chunk_order": i,
                "source":      os.path.basename(file_path),
                "file_type":   file_ext[1:],
                "total_chunks": len(chunks),
                "chunk_size":  len(chunk.split()),
                **base_metadata,
            }
            if page_info:
                meta.update(page_info.get(i, {}))
            chunk_metadata.append(meta)

        if use_cache:
            self._save_to_cache(file_path, chunks, chunk_metadata)

        return chunks, chunk_metadata

    # ── extractors ─────────────────────────────────────────────────────────────

    def _extract_pdf(self, file_path: str) -> Tuple[str, Dict]:
        """
        FIX: uses pypdf.PdfReader (replaces deprecated PyPDF2.PdfReader).
        API is identical — no other changes needed.
        """
        reader = PdfReader(file_path)
        page_info: Dict = {}

        def extract_page(args):
            page_num, page = args
            return page_num, page.extract_text() or ""

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            results = list(ex.map(extract_page, enumerate(reader.pages, start=1)))

        text = ""
        for _, page_text in sorted(results):
            text += page_text + "\n"

        return text, page_info

    def _extract_docx(self, file_path: str) -> Tuple[str, Dict]:
        doc = docx.Document(file_path)
        parts = []
        for para in doc.paragraphs:
            if para.text.strip():
                parts.append(para.text)
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                if row_text:
                    parts.append(row_text)
        return "\n".join(parts), {}

    def _extract_pptx(self, file_path: str) -> Tuple[str, Dict]:
        prs = Presentation(file_path)
        parts = []
        for slide_num, slide in enumerate(prs.slides, start=1):
            slide_texts = [
                shape.text for shape in slide.shapes
                if hasattr(shape, "text") and shape.text.strip()
            ]
            if slide_texts:
                parts.append(f"[Slide {slide_num}] " + " ".join(slide_texts))
        return "\n".join(parts), {}

    def _extract_text(self, file_path: str) -> Tuple[str, Dict]:
        for enc in ("utf-8", "latin-1", "cp1252"):
            try:
                with open(file_path, "r", encoding=enc) as f:
                    return f.read(), {}
            except UnicodeDecodeError:
                continue
        raise Exception("Could not decode file with any known encoding")

    # ── text processing ────────────────────────────────────────────────────────

    def _clean_text(self, text: str) -> str:
        if not text:
            return ""
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"http[s]?://\S+", "", text)
        text = re.sub(r"\S+@\S+", "", text)
        text = re.sub(r"[^\w\s\.\,\!\?\;\:\-\(\)\[\]\'\"]+", " ", text)
        lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 15]
        return "\n".join(lines).strip()

    def _chunk_text_with_overlap(self, text: str) -> List[str]:
        if not text:
            return []
        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks, current_chunk, current_size = [], [], 0

        for sentence in sentences:
            words = sentence.split()
            wc = len(words)
            if current_size + wc > self.chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                overlap = current_chunk[-self.chunk_overlap:] if len(current_chunk) > self.chunk_overlap else current_chunk[:]
                current_chunk = overlap
                current_size = len(overlap)
            current_chunk.extend(words)
            current_size += wc

        if current_chunk:
            chunks.append(" ".join(current_chunk))
        return chunks

    # ── cache ──────────────────────────────────────────────────────────────────

    def _get_file_hash(self, file_path: str) -> str:
        h = hashlib.md5()
        with open(file_path, "rb") as f:
            for block in iter(lambda: f.read(4096), b""):
                h.update(block)
        return h.hexdigest()

    def _load_from_cache(self, file_path: str):
        fh = self._get_file_hash(file_path)
        cf = os.path.join(self.cache_dir, f"{fh}.json")
        if os.path.exists(cf):
            try:
                with open(cf, "r") as f:
                    data = json.load(f)
                return data["chunks"], data["metadata"]
            except Exception:
                return None
        return None

    def _save_to_cache(self, file_path: str, chunks: List[str], metadata: List[Dict]):
        fh = self._get_file_hash(file_path)
        cf = os.path.join(self.cache_dir, f"{fh}.json")
        with open(cf, "w") as f:
            json.dump({"chunks": chunks, "metadata": metadata}, f)


if __name__ == "__main__":
    processor = DocumentProcessor(chunk_size=400, chunk_overlap=50)
    print("✅ Document Processor (pypdf) ready")
