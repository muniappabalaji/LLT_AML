from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys
from typing import Any

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import clean_text

MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
VECTORIZER_PATH = PROJECT_ROOT / "models" / "vectorizer.pkl"


@lru_cache(maxsize=1)
def load_artifacts() -> tuple[Any, Any]:
    """Load the trained model and vectorizer from disk once per process."""
    missing_files = [
        str(path)
        for path in (MODEL_PATH, VECTORIZER_PATH)
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Missing trained artifact(s): "
            + ", ".join(missing_files)
            + ". Run `python -m src.model_training` first."
        )

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def predict_message(text: str) -> dict[str, float | str]:
    """Predict whether a message is spam and return a confidence score."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text must be a non-empty string.")

    model, vectorizer = load_artifacts()
    cleaned_text = clean_text(text)
    vectorized_text = vectorizer.transform([cleaned_text])

    predicted_label = int(model.predict(vectorized_text)[0])
    probabilities = model.predict_proba(vectorized_text)[0]
    confidence = float(probabilities[predicted_label])

    return {
        "prediction": "Spam" if predicted_label == 1 else "Not Spam",
        "confidence": round(confidence, 4),
    }


if __name__ == "__main__":
    sample_text = "Congratulations, you won a free prize. Claim now!"
    print(predict_message(sample_text))
