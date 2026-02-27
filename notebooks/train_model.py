import pandas as pd
from cognitive_model import CognitivePatternAnalyzer

# Load dataset
df = pd.read_csv("cognitive_patterns_v3.csv", sep=";")

model = CognitivePatternAnalyzer()

model.train(
    texts=df["text"].tolist(),
    labels=df["label"].tolist()
)

# Test prediction
print(
    model.predict(
        "I feel overwhelmed but I will try to organize everything tonight."
    )
)