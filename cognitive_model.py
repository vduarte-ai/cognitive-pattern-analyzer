import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

class CognitivePatternAnalyzer:
    
    def __init__(self):
        self.model_emb = SentenceTransformer("all-MiniLM-L6-v2")
        self.clf = LogisticRegression(max_iter=2000)
        self.le = LabelEncoder()
        self.is_trained = False
    
    def train(self, texts, labels):
        # Encode labels
        y = self.le.fit_transform(labels)
        
        # Generate embeddings
        X_embeddings = self.model_emb.encode(texts)
        
        # Train classifier
        self.clf.fit(X_embeddings, y)
        
        self.is_trained = True
    
    def predict(self, text):
        if not self.is_trained:
            raise ValueError("Model not trained yet.")
        
        embedding = self.model_emb.encode([text])
        probs = self.clf.predict_proba(embedding)[0]
        
        top_indices = np.argsort(probs)[::-1][:3]
        
        results = [
            {
                "label": self.le.inverse_transform([i])[0],
                "probability": round(float(probs[i]), 3)
            }
            for i in top_indices
        ]
        
        return {
            "text": text,
            "top_predictions": results
        }