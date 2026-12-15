"""
GhostFeatureExtractor – Combine tokenization + embedding signals into a feature vector.
"""

from typing import List, Dict, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .tokenizers import TokenizerBank
from .embeddings import EmbeddingBank


class GhostFeatureExtractor:
    """
    Extract a rich feature vector designed to capture residual AI influence.

    Features include:
    - Multi-tokenizer distributional statistics
    - Per-embedding moments and norms
    - Cross-model similarity / divergence
    - Optional distances to reference centroids
    """

    def __init__(self):
        self.tokenizer_bank = TokenizerBank()
        self.embedding_bank = EmbeddingBank()

    def extract(
        self,
        text: str,
        reference_embeddings: Optional[Dict[str, np.ndarray]] = None,
    ) -> np.ndarray:
        features = []

        # --- A. Tokenization features ---
        tok_stats = self.tokenizer_bank.analyze(text)
        for name, stats in tok_stats.items():
            if "error" in stats:
                features.extend([0.0] * 5)
                continue
            features.extend([
                stats["num_tokens"],
                stats["avg_token_length"],
                stats["token_length_std"],
                stats["unique_ratio"],
                stats["compression_ratio"],
            ])

        # --- B. Embedding features ---
        emb_dict = self.embedding_bank.embed([text])
        embeddings = []
        for name, emb in emb_dict.items():
            vec = emb[0]
            embeddings.append(vec)
            features.extend([
                float(np.mean(vec)),
                float(np.std(vec)),
                float(np.linalg.norm(vec)),
            ])

        # Cross-model consistency
        if len(embeddings) >= 2:
            sims = []
            for i in range(len(embeddings)):
                for j in range(i + 1, len(embeddings)):
                    sim = cosine_similarity(
                        embeddings[i].reshape(1, -1),
                        embeddings[j].reshape(1, -1),
                    )[0][0]
                    sims.append(sim)
            features.extend([
                float(np.mean(sims)),
                float(np.std(sims)),
                float(np.min(sims)),
                float(np.max(sims)),
            ])
        else:
            features.extend([0.0] * 4)

        # --- C. Optional reference distance features ---
        if reference_embeddings is not None:
            for ref_name, ref_centroid in reference_embeddings.items():
                for emb in embeddings:
                    dist = float(np.linalg.norm(emb - ref_centroid))
                    cos = float(
                        cosine_similarity(
                            emb.reshape(1, -1), ref_centroid.reshape(1, -1)
                        )[0][0]
                    )
                    features.extend([dist, cos])

        return np.array(features, dtype=np.float32)
