# Ghost Influence Detector

**Detect residual AI influence ("ghost" signatures) in human-authored text** by re-tokenizing and re-vectorizing under multiple models.

This is an experimental research pipeline exploring the idea that prior interaction with specific AI systems leaves detectable geometric and distributional traces in later writing — even after human editing.

> **Core idea**: Multi-tokenizer statistics + multi-embedding geometry can surface latent influence that traditional stylometry and watermark detectors miss.

---

## Features

- **TokenizerBank** – Runs text through multiple tokenizers (OpenAI cl100k, Llama, Mistral, Gemma, etc.) and extracts distributional fingerprints.
- **EmbeddingBank** – Re-vectorizes text under several strong embedding models.
- **GhostFeatureExtractor** – Builds a rich feature vector from tokenization stats, embedding moments, cross-model similarity, and optional reference distances.
- **GhostInfluenceDetector** – Trains a classifier on these features to score the probability of AI influence.

---

## Quick Start

```bash
pip install -r requirements.txt
```

```python
from ghost_influence import GhostInfluenceDetector

detector = GhostInfluenceDetector()

# Fit on labeled examples (0 = pure human, 1 = AI-influenced)
detector.fit(texts, labels)

# Score new text
result = detector.predict("Your text here...")
print(result)
# {'influence_probability': 0.73, 'is_influenced': True, 'confidence': 0.46}
```

See `examples/basic_usage.py` for a complete runnable example.

---

## Project Structure

```
ghost-influence-detector/
├── ghost_influence/
│   ├── __init__.py
│   ├── tokenizers.py      # TokenizerBank
│   ├── embeddings.py      # EmbeddingBank
│   ├── features.py        # GhostFeatureExtractor
│   └── detector.py        # GhostInfluenceDetector
├── examples/
│   └── basic_usage.py
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Research Context

This code implements the core **tokenization + vectorization** stage of a larger experimental framework exploring:

1. Whether residual AI influence is detectable after human rewriting.
2. Whether recovered "ghost nodes" can improve next-question anticipation.
3. Multi-view geometric methods as a complement to watermarks (SynthID, C2PA) and classical detectors.

See the experimental design discussion that led to this repository for the full hypothesis chain.

---

## Limitations (Important)

- This is **research / experimental** code, not production-ready forensics.
- Performance depends heavily on the quality and diversity of training data.
- Signal is expected to degrade with heavy paraphrasing, translation, or multi-model contamination.
- Always treat scores as probabilistic indicators, never as definitive proof of authorship or influence.

---

## License

MIT License – see [LICENSE](LICENSE).

---

## Citation / Origin

Developed as part of an exploratory conversation on AI provenance, ghost nodes, and anticipatory modeling (December 2026).
