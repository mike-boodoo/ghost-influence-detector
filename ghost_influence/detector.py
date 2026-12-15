"""
GhostInfluenceDetector – Trainable scorer for residual AI influence.
"""

from typing import List, Dict
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from .features import GhostFeatureExtractor


class GhostInfluenceDetector:
    """
    End-to-end detector that extracts multi-view features and scores
    the probability of residual AI influence.
    """

    def __init__(self):
        self.feature_extractor = GhostFeatureExtractor()
        self.classifier = GradientBoostingClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.08,
            random_state=42,
        )
        self.is_fitted = False
        self.feature_dim = None

    def fit(self, texts: List[str], labels: List[int]):
        """
        Fit the detector.

        Parameters
        ----------
        texts : list of str
            Training texts.
        labels : list of int
            0 = pure human, 1 = AI-influenced (extendable to multi-class).
        """
        X = np.vstack([self.feature_extractor.extract(t) for t in texts])
        self.feature_dim = X.shape[1]
        self.classifier.fit(X, labels)
        self.is_fitted = True
        print(f"[GhostInfluenceDetector] Fitted on {len(texts)} examples "
              f"(feature dim = {self.feature_dim})")

    def predict_proba(self, text: str) -> float:
        """Return probability that the text carries AI influence."""
        if not self.is_fitted:
            raise RuntimeError("Detector has not been fitted yet. Call .fit() first.")
        feat = self.feature_extractor.extract(text).reshape(1, -1)
        return float(self.classifier.predict_proba(feat)[0][1])

    def predict(self, text: str, threshold: float = 0.5) -> Dict:
        """
        Score a text and return a structured result.

        Returns
        -------
        dict with keys:
            influence_probability : float
            is_influenced : bool
            confidence : float  (0–1, distance from decision boundary)
        """
        prob = self.predict_proba(text)
        return {
            "influence_probability": prob,
            "is_influenced": prob >= threshold,
            "confidence": abs(prob - 0.5) * 2,
        }
