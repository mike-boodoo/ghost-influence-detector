"""
EmbeddingBank – Multi-model re-vectorization for ghost influence detection.
"""

from typing import List, Dict
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class EmbeddingBank:
    """Embed text under multiple strong embedding models."""

    def __init__(self, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        self._load_models()

    def _load_models(self):
        model_ids = [
            "sentence-transformers/all-mpnet-base-v2",
            "sentence-transformers/all-MiniLM-L6-v2",
            "BAAI/bge-large-en-v1.5",
        ]
        for mid in model_ids:
            short_name = mid.split("/")[-1]
            try:
                self.models[short_name] = SentenceTransformer(mid, device=self.device)
            except Exception as e:
                print(f"[EmbeddingBank] Could not load {mid}: {e}")

    def embed(self, texts: List[str]) -> Dict[str, np.ndarray]:
        """Return normalized embeddings from every model in the bank."""
        results = {}
        for name, model in self.models.items():
            try:
                emb = model.encode(
                    texts,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                )
                results[name] = emb
            except Exception as e:
                print(f"[EmbeddingBank] Embedding failed for {name}: {e}")
        return results
