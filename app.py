from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from cognitive_model import CognitivePatternAnalyzer

app = FastAPI(title="Cognitive Pattern Analyzer API")

# Cargar y entrenar modelo al iniciar
df = pd.read_csv("data/cognitive_patterns_v1.csv", sep=";")

model = CognitivePatternAnalyzer()
model.train(
    texts=df["text"].tolist(),
    labels=df["label"].tolist()
)

class TextInput(BaseModel):
    text: str

@app.get("/")
def root():
    return {"message": "API running"}

@app.post("/predict")
def predict_pattern(input: TextInput):
    return model.predict(input.text)