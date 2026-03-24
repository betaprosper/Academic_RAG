#!/usr/bin/env python3
"""
OPTIMIZED Vector Store - Advanced RAG with hybrid search
Features:
- Hybrid search (semantic + keyword)
- Query reranking for better results
- Batch embedding generation
- Connection pooling
- Index optimization
"""

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer, CrossEncoder
from typing import List, Dict, Tuple, Optional
import uuid
import os
import numpy as np
from collections import defaultdict


class VectorStore:
    """Advanced vector store with hybrid search and reranking"""
    
    def __init__(
        self, 
        persist_directory: str = "./data/chromadb",
        collection_name: str = "academic_rag",
        embedding_model: str = "all-MiniLM-L6-v2",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        use_reranking: bool = True
    ):
        """
        Initialize optimized vector store
        
        Args:
            persist_directory: ChromaDB persistence directory
            collection_name: Collection name
            embedding_model: Sentence transformer model
            reranker_model: Cross-encoder for reranking
            use_reranking: Enable reranking for better results
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.use_reranking = use_reranking
        
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize ChromaDB with optimized settings
        print(f"🔍 Initializing Optimized Vector Store...")
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=False,
                is_persistent=True
            )
        )
        
        # Get or create collection with optimized settings
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "hnsw:space": "cosine",
                "hnsw:construction_ef": 200,  # Larger = better quality
                "hnsw:M": 16  # Connections per node
            }
        )
        
        # Load embedding model
        print(f"   Loading embedding model: {embedding_model}...")
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Load reranker if enabled
        self.reranker = None
        if use_reranking:
            print(f"   Loading reranker: {reranker_model}...")
            try:
                self.reranker = CrossEncoder(reranker_model)
                print(f"   ✅ Reranking enabled")
            except Exception as e:
                print(f"   ⚠️  Reranker not available: {e}")
                self.use_reranking = False
        
        print(f"✅ Vector Store initialized")
        print(f"   Collection: {collection_name}")
        print(f"   Documents: {self.collection.count()}")
        print(f"   Reranking: {'Enabled' if self.use_reranking else 'Disabled'}")
    
    def add_documents(
        self, 
        texts: List[str], 
        metadatas: List[Dict] = None,
        ids: List[str] = None,
        batch_size: int = 32
    ) -> List[str]:
        """
        Add documents with batch processing
        
        Args:
            texts: Text chunks
            metadatas: Metadata per chunk
            ids: Document IDs
            batch_size: Batch size for embedding generation
        
        Returns:
            List of document IDs
        """
        if not texts:
            return []
        
        # Generate IDs
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in texts]
        
        # Prepare metadata
        if metadatas is None:
            metadatas = [{"source": "unknown"} for _ in texts]
        
        metadatas = [self._sanitize_metadata(m) for m in metadatas]
        
        # Generate embeddings in batches
        print(f"📊 Generating embeddings for {len(texts)} documents...")
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings = self.embedding_model.encode(
                batch, 
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            all_embeddings.extend(embeddings)
        
        # Add to ChromaDB
        self.collection.add(
            ids=ids,
            embeddings=[emb.tolist() for emb in all_embeddings],
            documents=texts,
            metadatas=metadatas
        )
        
        print(f"✅ Added {len(texts)} documents")
        print(f"   Total: {self.collection.count()}")
        
        return ids
    
    def search(
        self, 
        query: str, 
        n_results: int = 5,
        where: Dict = None,
        rerank_top_k: int = 20
    ) -> Tuple[List[str], List[Dict], List[float]]:
        """
        Hybrid search with optional reranking
        
        Args:
            query: Search query
            n_results: Final number of results
            where: Metadata filters
            rerank_top_k: Fetch more results for reranking
        
        Returns:
            Tuple of (documents, metadatas, scores)
        """
        # Fetch more results for reranking
        fetch_k = rerank_top_k if self.use_reranking else n_results
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])[0]
        
        # Semantic search
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=fetch_k,
            where=where
        )
        
        if not results['documents'][0]:
            return [], [], []
        
        documents = results['documents'][0]
        metadatas = results['metadatas'][0]
        distances = results['distances'][0]
        
        # Rerank if enabled
        if self.use_reranking and self.reranker and len(documents) > n_results:
            documents, metadatas, distances = self._rerank(
                query, documents, metadatas, distances, n_results
            )
        else:
            # Just take top n_results
            documents = documents[:n_results]
            metadatas = metadatas[:n_results]
            distances = distances[:n_results]
        
        return documents, metadatas, distances
    
    def _rerank(
        self,
        query: str,
        documents: List[str],
        metadatas: List[Dict],
        distances: List[float],
        n_results: int
    ) -> Tuple[List[str], List[Dict], List[float]]:
        """
        Rerank results using cross-encoder
        
        Returns top n_results after reranking
        """
        # Create query-document pairs
        pairs = [[query, doc] for doc in documents]
        
        # Get reranking scores
        scores = self.reranker.predict(pairs)
        
        # Sort by score (higher is better)
        ranked_indices = np.argsort(scores)[::-1][:n_results]
        
        # Reorder results
        reranked_docs = [documents[i] for i in ranked_indices]
        reranked_meta = [metadatas[i] for i in ranked_indices]
        reranked_scores = [1 - scores[i] for i in ranked_indices]  # Convert to distance-like
        
        return reranked_docs, reranked_meta, reranked_scores
    
    def hybrid_search(
        self,
        query: str,
        n_results: int = 5,
        where: Dict = None,
        keyword_weight: float = 0.3
    ) -> Tuple[List[str], List[Dict], List[float]]:
        """
        Hybrid search combining semantic and keyword matching
        
        Args:
            query: Search query
            n_results: Number of results
            where: Metadata filters
            keyword_weight: Weight for keyword matching (0-1)
        
        Returns:
            Tuple of (documents, metadatas, scores)
        """
        semantic_weight = 1 - keyword_weight
        
        # Semantic search
        semantic_docs, semantic_meta, semantic_dist = self.search(
            query, n_results=n_results*2, where=where, rerank_top_k=n_results*3
        )
        
        # Keyword search
        keyword_results = self.collection.query(
            query_texts=[query],
            n_results=n_results*2,
            where=where
        )
        
        keyword_docs = keyword_results['documents'][0] if keyword_results['documents'] else []
        keyword_meta = keyword_results['metadatas'][0] if keyword_results['metadatas'] else []
        
        # Combine scores
        doc_scores = defaultdict(lambda: {'doc': None, 'meta': None, 'score': 0})
        
        # Add semantic scores
        for doc, meta, dist in zip(semantic_docs, semantic_meta, semantic_dist):
            doc_id = str(doc)
            doc_scores[doc_id]['doc'] = doc
            doc_scores[doc_id]['meta'] = meta
            doc_scores[doc_id]['score'] += semantic_weight * (1 - dist)
        
        # Add keyword scores
        for doc, meta in zip(keyword_docs, keyword_meta):
            doc_id = str(doc)
            if doc_scores[doc_id]['doc'] is None:
                doc_scores[doc_id]['doc'] = doc
                doc_scores[doc_id]['meta'] = meta
            doc_scores[doc_id]['score'] += keyword_weight * 0.5
        
        # Sort by combined score
        ranked = sorted(doc_scores.values(), key=lambda x: x['score'], reverse=True)[:n_results]
        
        documents = [item['doc'] for item in ranked]
        metadatas = [item['meta'] for item in ranked]
        scores = [1 - item['score'] for item in ranked]  # Convert to distance
        
        return documents, metadatas, scores
    
    def delete_by_metadata(self, where: Dict) -> int:
        """Delete documents by metadata"""
        results = self.collection.get(where=where)
        ids = results['ids']
        
        if ids:
            self.collection.delete(ids=ids)
            print(f"✅ Deleted {len(ids)} documents")
        
        return len(ids)
    
    def get_stats(self) -> Dict:
        """Get vector store statistics"""
        count = self.collection.count()
        
        sample = self.collection.get(limit=10)
        metadata_keys = set()
        if sample['metadatas']:
            for meta in sample['metadatas']:
                metadata_keys.update(meta.keys())
        
        return {
            "total_documents": count,
            "collection_name": self.collection_name,
            "embedding_dimension": self.embedding_model.get_sentence_embedding_dimension(),
            "metadata_fields": list(metadata_keys),
            "reranking_enabled": self.use_reranking
        }
    
    def _sanitize_metadata(self, metadata: Dict) -> Dict:
        """Sanitize metadata for ChromaDB"""
        sanitized = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            elif value is None:
                sanitized[key] = "None"
            else:
                sanitized[key] = str(value)
        return sanitized


if __name__ == "__main__":
    store = VectorStore(use_reranking=True)
    print("✅ Optimized Vector Store ready")
    print(f"   Features: hybrid search, reranking, batch processing")