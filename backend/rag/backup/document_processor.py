#!/usr/bin/env python3
"""
OPTIMIZED Document Processor - Advanced RAG with caching and parallel processing
Features:
- Parallel document processing
- Smart text chunking with overlap
- Metadata extraction
- Caching for repeated files
- Memory-efficient streaming
"""

import os
import re
import hashlib
import json
from typing import List, Dict, Tuple
from PyPDF2 import PdfReader
import docx
from pptx import Presentation
from concurrent.futures import ThreadPoolExecutor
import multiprocessing


class DocumentProcessor:
    """Advanced document processor with optimization"""
    
    def __init__(
        self, 
        chunk_size: int = 400,  # Reduced for better precision
        chunk_overlap: int = 50,  # Overlap for context continuity
        cache_dir: str = "./data/cache/documents",
        max_workers: int = None
    ):
        """
        Initialize optimized document processor
        
        Args:
            chunk_size: Words per chunk (smaller = more precise)
            chunk_overlap: Overlapping words between chunks
            cache_dir: Directory for caching processed files
            max_workers: Max parallel workers (None = auto)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.cache_dir = cache_dir
        self.max_workers = max_workers or max(1, multiprocessing.cpu_count() - 1)
        self.supported_formats = ['.pdf', '.docx', '.pptx', '.txt', '.md']
        
        os.makedirs(cache_dir, exist_ok=True)
        print(f"📄 Document Processor initialized (chunk_size={chunk_size}, overlap={chunk_overlap})")
    
    def process_file(
        self, 
        file_path: str, 
        metadata: Dict = None,
        use_cache: bool = True
    ) -> Tuple[List[str], List[Dict]]:
        """
        Process document with caching
        
        Args:
            file_path: Path to document
            metadata: Additional metadata
            use_cache: Whether to use cached results
        
        Returns:
            Tuple of (chunks, chunk_metadata)
        """
        # Check cache first
        if use_cache:
            cached = self._load_from_cache(file_path)
            if cached:
                print(f"✅ Loaded from cache: {os.path.basename(file_path)}")
                return cached
        
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext not in self.supported_formats:
            raise ValueError(f"Unsupported: {file_ext}. Supported: {self.supported_formats}")
        
        # Extract text
        try:
            if file_ext == '.pdf':
                text, page_info = self._extract_pdf_optimized(file_path)
            elif file_ext == '.docx':
                text, page_info = self._extract_docx_optimized(file_path)
            elif file_ext == '.pptx':
                text, page_info = self._extract_pptx(file_path)
            elif file_ext in ['.txt', '.md']:
                text, page_info = self._extract_text(file_path)
            else:
                raise ValueError(f"Unsupported: {file_ext}")
        except Exception as e:
            raise ValueError(f"Error extracting {file_ext.upper()}: {str(e)}")
        
        # Clean text
        text = self._clean_text_advanced(text)
        
        if not text or len(text.strip()) < 10:
            raise ValueError("Document empty or no extractable text")
        
        # Smart chunking with overlap
        chunks = self._chunk_text_with_overlap(text)
        
        # Create metadata
        chunk_metadata = []
        base_metadata = metadata or {}
        
        for i, chunk in enumerate(chunks):
            chunk_meta = {
                "chunk_order": i,
                "source": os.path.basename(file_path),
                "file_type": file_ext[1:],
                "total_chunks": len(chunks),
                "chunk_size": len(chunk.split()),
                **base_metadata
            }
            
            if page_info:
                chunk_meta.update(page_info.get(i, {}))
            
            chunk_metadata.append(chunk_meta)
        
        # Cache results
        if use_cache:
            self._save_to_cache(file_path, chunks, chunk_metadata)
        
        return chunks, chunk_metadata
    
    def _extract_pdf_optimized(self, file_path: str) -> Tuple[str, Dict]:
        """Optimized PDF extraction with parallel page processing"""
        reader = PdfReader(file_path)
        page_info = {}
        
        # Process pages in parallel
        def extract_page(page_num_page):
            page_num, page = page_num_page
            return page_num, page.extract_text()
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            results = list(executor.map(
                extract_page, 
                enumerate(reader.pages, start=1)
            ))
        
        # Combine results
        text = ""
        for page_num, page_text in sorted(results):
            text += page_text + "\n"
        
        return text, page_info
    
    def _extract_docx_optimized(self, file_path: str) -> Tuple[str, Dict]:
        """Optimized DOCX extraction"""
        doc = docx.Document(file_path)
        
        # Extract paragraphs and tables in one pass
        text_parts = []
        
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text_parts.append(paragraph.text)
        
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    text_parts.append(row_text)
        
        return "\n".join(text_parts), {}
    
    def _extract_pptx(self, file_path: str) -> Tuple[str, Dict]:
        """Extract from PowerPoint"""
        prs = Presentation(file_path)
        text_parts = []
        page_info = {}
        
        for slide_num, slide in enumerate(prs.slides, start=1):
            slide_texts = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_texts.append(shape.text)
            
            if slide_texts:
                text_parts.append(f"[Slide {slide_num}] " + " ".join(slide_texts))
        
        return "\n".join(text_parts), page_info
    
    def _extract_text(self, file_path: str) -> Tuple[str, Dict]:
        """Extract plain text"""
        encodings = ['utf-8', 'latin-1', 'cp1252']
        
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    return f.read(), {}
            except UnicodeDecodeError:
                continue
        
        raise Exception("Could not decode file with any encoding")
    
    def _clean_text_advanced(self, text: str) -> str:
        """Advanced text cleaning"""
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Keep only meaningful characters
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\[\]\'\"]+', ' ', text)
        
        # Remove very short lines
        lines = [line.strip() for line in text.split('\n') if len(line.strip()) > 15]
        text = '\n'.join(lines)
        
        return text.strip()
    
    def _chunk_text_with_overlap(self, text: str) -> List[str]:
        """
        Smart chunking with overlap for context continuity
        Uses sentence boundaries for natural chunks
        """
        if not text:
            return []
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            words = sentence.split()
            word_count = len(words)
            
            # If adding sentence exceeds chunk_size
            if current_size + word_count > self.chunk_size and current_chunk:
                # Save current chunk
                chunks.append(' '.join(current_chunk))
                
                # Start new chunk with overlap from previous
                overlap_words = current_chunk[-self.chunk_overlap:] if len(current_chunk) > self.chunk_overlap else current_chunk[:]
                current_chunk = overlap_words
                current_size = len(overlap_words)
            
            # Add sentence
            current_chunk.extend(words)
            current_size += word_count
        
        # Add final chunk
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def _get_file_hash(self, file_path: str) -> str:
        """Generate hash for file caching"""
        hasher = hashlib.md5()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    
    def _load_from_cache(self, file_path: str) -> Tuple[List[str], List[Dict]]:
        """Load processed document from cache"""
        file_hash = self._get_file_hash(file_path)
        cache_file = os.path.join(self.cache_dir, f"{file_hash}.json")
        
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r') as f:
                    data = json.load(f)
                return data['chunks'], data['metadata']
            except:
                return None
        return None
    
    def _save_to_cache(self, file_path: str, chunks: List[str], metadata: List[Dict]):
        """Save processed document to cache"""
        file_hash = self._get_file_hash(file_path)
        cache_file = os.path.join(self.cache_dir, f"{file_hash}.json")
        
        with open(cache_file, 'w') as f:
            json.dump({'chunks': chunks, 'metadata': metadata}, f)


if __name__ == "__main__":
    processor = DocumentProcessor(chunk_size=400, chunk_overlap=50)
    print("✅ Optimized Document Processor ready")
    print(f"   Features: caching, parallel processing, smart chunking")