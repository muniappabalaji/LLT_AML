from __future__ import annotations

import re
import socket
import string
from pathlib import Path
from typing import Iterable

import nltk
import pandas as pd
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "spam.csv"

LABEL_ALIASES = ("label", "category", "class", "target", "v1")
MESSAGE_ALIASES = ("message", "text", "email", "sms", "content", "body", "v2")

_STOP_WORDS: set[str] | None = None


def get_stop_words() -> set[str]:
    """Return English stopwords, downloading the NLTK corpus when needed."""
    global _STOP_WORDS

    if _STOP_WORDS is None:
        try:
            _STOP_WORDS = set(stopwords.words("english"))
        except LookupError:
            previous_timeout = socket.getdefaulttimeout()
            socket.setdefaulttimeout(10)

            try:
                nltk.download("stopwords", quiet=True, raise_on_error=False)
                _STOP_WORDS = set(stopwords.words("english"))
            except Exception:
                _STOP_WORDS = set(ENGLISH_STOP_WORDS)
            finally:
                socket.setdefaulttimeout(previous_timeout)

    return _STOP_WORDS


def clean_text(text: object) -> str:
    """Lowercase text, remove punctuation, and drop English stopwords."""
    if pd.isna(text):
        return ""

    lowered = str(text).lower()
    without_punctuation = lowered.translate(str.maketrans("", "", string.punctuation))
    words = re.findall(r"\b\w+\b", without_punctuation)
    stop_words = get_stop_words()

    return " ".join(word for word in words if word not in stop_words)


def _read_csv(file_path: Path) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Could not find spam dataset at {file_path}. "
            "Place spam.csv inside the data/ directory before training."
        )

    try:
        return pd.read_csv(file_path)
    except UnicodeDecodeError:
        return pd.read_csv(file_path, encoding="latin-1")


def _find_column(columns: Iterable[object], aliases: tuple[str, ...]) -> object | None:
    normalized_columns = {str(column).strip().lower(): column for column in columns}

    for alias in aliases:
        if alias in normalized_columns:
            return normalized_columns[alias]

    return None


def _select_label_and_message_columns(df: pd.DataFrame) -> pd.DataFrame:
    label_column = _find_column(df.columns, LABEL_ALIASES)
    message_column = _find_column(df.columns, MESSAGE_ALIASES)

    if label_column is None or message_column is None:
        if len(df.columns) < 2:
            raise ValueError("spam.csv must contain label and message columns.")
        label_column, message_column = df.columns[:2]

    selected = df[[label_column, message_column]].copy()
    selected.columns = ["label", "message"]
    return selected


def load_and_preprocess_data(file_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load spam.csv and return a cleaned DataFrame with label and message columns."""
    df = _read_csv(Path(file_path))
    df = _select_label_and_message_columns(df)
    df = df.dropna(subset=["label", "message"])

    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    df["message"] = df["message"].apply(clean_text)
    df = df[df["message"].str.len() > 0]

    return df[["label", "message"]].reset_index(drop=True)


if __name__ == "__main__":
    processed_data = load_and_preprocess_data()
    print(processed_data.head())
    print(f"Rows: {len(processed_data)}")
