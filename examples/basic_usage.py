"""
Basic usage example for Ghost Influence Detector.
"""

from ghost_influence import GhostInfluenceDetector

# --- Toy labeled data (replace with real controlled influence corpus) ---
human_texts = [
    "The old lighthouse stood against the crashing waves, its beam cutting through the fog like a memory that refused to fade.",
    "She walked the market stalls every Saturday, bargaining for spices and stories in equal measure.",
    "Rain collected in the hollows of the stone steps, reflecting the grey sky above the quiet courtyard.",
]

ai_influenced_texts = [
    "The lighthouse, a solitary sentinel, projected its luminous arc across the turbulent waters, embodying resilience amidst chaos.",
    "Every Saturday she navigated the vibrant marketplace, engaging in nuanced negotiations for both culinary ingredients and cultural narratives.",
    "Precipitation accumulated within the recessed contours of the weathered masonry, creating transient mirrors of the overcast firmament.",
]

texts = human_texts + ai_influenced_texts
labels = [0] * len(human_texts) + [1] * len(ai_influenced_texts)

# --- Train ---
detector = GhostInfluenceDetector()
detector.fit(texts, labels)

# --- Inference ---
test_texts = [
    "The ancient tower continued its eternal watch over the restless sea, its light a persistent challenge to the encroaching darkness.",
    "I went to the store and bought milk and bread because we were out.",
]

print("\n=== Ghost Influence Detection Results ===\n")
for text in test_texts:
    result = detector.predict(text)
    print(f"Text: {text[:70]}...")
    print(f"  Influence Probability : {result['influence_probability']:.3f}")
    print(f"  Flagged as Influenced : {result['is_influenced']}")
    print(f"  Confidence            : {result['confidence']:.3f}")
    print()
