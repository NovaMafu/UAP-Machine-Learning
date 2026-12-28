"""Konfigurasi fitur, preprocessing, dan utilitas bersama (dipakai train.py dan app.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "exam_score"
SEED = 42

# --- Definisi fitur -------------------------------------------------------
NUMERIC = ["age", "study_hours", "class_attendance", "sleep_hours"]
ORDINAL = {  # urutan kategori dari rendah -> tinggi
    "sleep_quality": ["poor", "average", "good"],
    "facility_rating": ["low", "medium", "high"],
    "exam_difficulty": ["easy", "moderate", "hard"],
    "internet_access": ["no", "yes"],
}
NOMINAL = ["gender", "course", "study_method"]
FEATURES = NUMERIC + list(ORDINAL) + NOMINAL

CHOICES = {
    "gender": ["female", "male", "other"],
    "course": ["b.tech", "b.sc", "b.com", "bca", "bba", "ba", "diploma"],
    "study_method": ["coaching", "self-study", "mixed", "group study", "online videos"],
    **ORDINAL,
}

# --- Kategori nilai (untuk Accuracy / F1) --------------------------------
GRADE_BINS = [-np.inf, 40, 55, 70, 85, np.inf]
GRADE_LABELS = ["E", "D", "C", "B", "A"]
GRADE_RANGES = {"E": "≤ 40", "D": "40–55", "C": "55–70", "B": "70–85", "A": "> 85"}


def to_grade(scores) -> np.ndarray:
    """Ubah skor numerik (0-100) menjadi kategori E/D/C/B/A."""
    return np.asarray(pd.cut(np.asarray(scores), bins=GRADE_BINS, labels=GRADE_LABELS).astype(str))


def build_preprocessor() -> ColumnTransformer:
    """Numerik -> StandardScaler, ordinal -> OrdinalEncoder, nominal -> OneHot."""
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("ord", OrdinalEncoder(categories=list(ORDINAL.values())), list(ORDINAL)),
            ("nom", OneHotEncoder(categories=[CHOICES[c] for c in NOMINAL], sparse_output=False), NOMINAL),
        ],
        verbose_feature_names_out=False,
    )


def original_feature(processed_name: str) -> str:
    """Petakan nama kolom hasil one-hot (mis. 'course_bca') ke fitur asli ('course')."""
    for col in NOMINAL:
        if processed_name.startswith(col + "_"):
            return col
    return processed_name


def group_contributions(contribs: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Jumlahkan nilai SHAP kolom one-hot menjadi satu nilai per fitur asli."""
    cols = [original_feature(n) for n in names]
    return pd.DataFrame(contribs, columns=cols).T.groupby(level=0).sum().T
