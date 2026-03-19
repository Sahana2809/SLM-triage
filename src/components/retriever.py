# components/retriever.py
"""
Policy Retriever - FAISS + SentenceTransformers

Used by Analyst for RAG-based policy Q&A.

Vector Store Structure:
vectorstore/
├── index.faiss
├── chunks.json (or texts.json)
└── metadata.json (optional)
"""

import os
import json
import logging
import numpy as np
from typing import List, Dict, Any

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False


class PolicyRetriever:
    """FAISS-based policy document retriever."""

    def __init__(
        self,
        vectorstore_dir: str,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        top_k: int = 5
    ):
        self.logger = logging.getLogger(__name__)
        self.vectorstore_dir = vectorstore_dir
        self.top_k = top_k

        self.index = None
        self.chunks = []
        self.encoder = None

        self._load_encoder(embedding_model_name)
        self._load_index()

    def _load_encoder(self, model_name: str):
        """Load SentenceTransformer encoder."""
        if not ST_AVAILABLE:
            self.logger.warning("sentence-transformers not installed.")
            return

        try:
            self.encoder = SentenceTransformer(model_name)
            self.logger.info(f"Encoder loaded: {model_name}")
        except Exception as e:
            self.logger.error(f"Failed to load encoder: {e}")

    def _load_index(self):
        """Load FAISS index and chunks."""
        if not FAISS_AVAILABLE:
            self.logger.warning("FAISS not installed.")
            return

        if not os.path.exists(self.vectorstore_dir):
            self.logger.warning(f"Vectorstore not found: {self.vectorstore_dir}")
            return

        # Try different index filenames
        index_paths = [
            os.path.join(self.vectorstore_dir, "index.faiss"),
            os.path.join(self.vectorstore_dir, "faiss.index"),
        ]
        
        for index_path in index_paths:
            if os.path.exists(index_path):
                try:
                    self.index = faiss.read_index(index_path)
                    self.logger.info(f"FAISS index loaded from {index_path}")
                    break
                except Exception as e:
                    self.logger.error(f"Failed to load index: {e}")

        # Load chunks
        chunk_paths = [
            os.path.join(self.vectorstore_dir, "chunks.json"),
            os.path.join(self.vectorstore_dir, "texts.json"),
        ]
        
        for chunk_path in chunk_paths:
            if os.path.exists(chunk_path):
                try:
                    with open(chunk_path, "r", encoding="utf-8") as f:
                        self.chunks = json.load(f)
                    self.logger.info(f"Loaded {len(self.chunks)} chunks")
                    break
                except Exception as e:
                    self.logger.error(f"Failed to load chunks: {e}")

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """
        Retrieve top-k relevant policy chunks.
        
        Returns:
            List of dicts with 'text' and 'score'
        """
        if not self.index or not self.chunks or not self.encoder:
            self.logger.warning("Retriever not fully initialized.")
            return []

        try:
            # Encode query
            query_vec = self.encoder.encode([query])
            query_vec = np.array(query_vec).astype(np.float32)

            # Search
            distances, indices = self.index.search(query_vec, self.top_k)

            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx < 0 or idx >= len(self.chunks):
                    continue

                chunk = self.chunks[idx]
                
                # Handle both dict and string chunks
                if isinstance(chunk, dict):
                    result = chunk.copy()
                else:
                    result = {"text": chunk}
                
                result["score"] = float(dist)
                results.append(result)

            return results

        except Exception as e:
            self.logger.error(f"Retrieval failed: {e}")
            return []
