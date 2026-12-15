"""
TokenizerBank – Multi-tokenizer analysis for ghost influence detection.
"""

from typing import Dict
import numpy as np
import tiktoken
from transformers import AutoTokenizer


class TokenizerBank:
    """Run text through multiple tokenizers and extract distributional statistics."""

    def __init__(self):
        self.tokenizers = {}
        self._load_tokenizers()

    def _load_tokenizers(self):
        # OpenAI cl100k_base (used by GPT-4 family)
        try:
            self.tokenizers["openai_cl100k"] = tiktoken.get_encoding("cl100k_base")
        except Exception as e:
            print(f"[TokenizerBank] Could not load openai_cl100k: {e}")

        # HuggingFace tokenizers approximating major model families
        hf_models = {
            "llama": "meta-llama/Meta-Llama-3-8B-Instruct",
            "mistral": "mistralai/Mistral-7B-Instruct-v0.2",
            "gemma": "google/gemma-2-9b-it",
        }
        for name, model_id in hf_models.items():
            try:
                self.tokenizers[name] = AutoTokenizer.from_pretrained(
                    model_id, use_fast=True, trust_remote_code=True
                )
            except Exception as e:
                print(f"[TokenizerBank] Could not load {name}: {e}")

    def analyze(self, text: str) -> Dict[str, Dict]:
        """
        Return tokenization statistics for every available tokenizer.

        Features per tokenizer:
        - num_tokens
        - avg_token_length
        - token_length_std
        - unique_ratio
        - compression_ratio (chars / tokens)
        """
        results = {}
        for name, tok in self.tokenizers.items():
            try:
                if name.startswith("openai"):
                    token_ids = tok.encode(text)
                    decoded = [tok.decode([t]) for t in token_ids]
                else:
                    encoded = tok(text, add_special_tokens=False, return_tensors=None)
                    token_ids = encoded["input_ids"]
                    decoded = tok.convert_ids_to_tokens(token_ids)

                lengths = [len(t) for t in decoded] if decoded else [0]
                results[name] = {
                    "num_tokens": len(token_ids),
                    "avg_token_length": float(np.mean(lengths)) if lengths else 0.0,
                    "token_length_std": float(np.std(lengths)) if lengths else 0.0,
                    "unique_ratio": len(set(token_ids)) / max(len(token_ids), 1),
                    "compression_ratio": len(text) / max(len(token_ids), 1),
                }
            except Exception as e:
                results[name] = {"error": str(e)}
        return results
