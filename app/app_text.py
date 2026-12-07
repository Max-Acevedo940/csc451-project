# Streamlit app for a short-text model (tweets, reviews) using scikit-learn.
# This folder needs:      app_text.py, best_text.joblib


import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_FILE = APP_DIR / "best_text.joblib"
VECTORIZER_FILE = None             
                                   # vectorizer was saved separately from the model
USE_CLEAN_TEXT = True              # CHANGE: set False if training did NOT clean text


# ---------------------------------------------------------------
# 1. Text cleaning (must match what was done before fitting)
# ---------------------------------------------------------------
def clean_text(text):
    text = str(text).lower()
    if not USE_CLEAN_TEXT:
        return text
    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)
    text = re.sub(r"@\w+", " <user> ", text)
    text = re.sub(r"^rt\b", " ", text)
    text = re.sub(r"&amp;", " and ", text)
    return " ".join(text.split())


# ---------------------------------------------------------------
# 2. Load the model (replaces the Torch model classes + load_model)
# ---------------------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_FILE)
    vectorizer = joblib.load(VECTORIZER_FILE) if VECTORIZER_FILE else None
    return model, vectorizer


def get_vectorizer(model, vectorizer):
    """Find the text vectorizer, whether it is separate or inside a Pipeline."""
    if vectorizer is not None:
        return vectorizer
    if hasattr(model, "steps"):  # sklearn Pipeline
        for _, step in model.steps:
            if hasattr(step, "vocabulary_"):
                return step
    return None


# ---------------------------------------------------------------
# 3. Predict one text (returns a numpy array of probabilities)
# ---------------------------------------------------------------
def predict(model, vectorizer, text):
    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned]) if vectorizer is not None else [cleaned]

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[0]

# ---------------------------------------------------------------
# 4. The page
# ---------------------------------------------------------------
# CHANGE: your project's title and instructions.
st.title("Hate Speech Detection")
st.write("Paste a tweet (up to 280 characters), then click Predict.")

model, vectorizer = load_model()
classes = [str(c) for c in model.classes_]
vec = get_vectorizer(model, vectorizer)

text = st.text_area("Tweet", max_chars=280, height=120)

if st.button("Predict") and text.strip():
    probs = predict(model, vectorizer, text)
    best = int(probs.argmax())
    st.subheader(f"Prediction: {classes[best]}")
    st.write(f"Confidence: {probs[best]:.1%}")

    chart = pd.DataFrame({"class": classes, "probability": probs.tolist()})
    st.bar_chart(chart, x="class", y="probability")

    # Words the model has never seen (works for word-level vectorizers)
    if vec is not None:
        try:
            tokens = vec.build_tokenizer()(clean_text(text))
            unknown = [t for t in tokens if t not in vec.vocabulary_]
            if unknown:
                st.caption(f"Words the model has never seen: {', '.join(unknown)}")
        except Exception:
            pass

st.caption("A class project model. Do not rely on it for real decisions.")