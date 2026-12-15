"""
Ghost Influence Detector
------------------------
Detect residual AI influence in text via multi-tokenizer analysis
and multi-embedding re-vectorization.
"""

from .detector import GhostInfluenceDetector
from .features import GhostFeatureExtractor
from .tokenizers import TokenizerBank
from .embeddings import EmbeddingBank

__version__ = "0.1.0"
__all__ = [
    "GhostInfluenceDetector",
    "GhostFeatureExtractor",
    "TokenizerBank",
    "EmbeddingBank",
]
