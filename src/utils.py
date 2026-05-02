import joblib
import os

def load_model(path="models/house_model.pkl"):
    if not os.path.exists(path):
        raise FileNotFoundError("Model file not found. Run main.py first.")
    
    if os.path.getsize(path) == 0:
        raise ValueError("Model file is empty. Re-train model.")

    return joblib.load(path)