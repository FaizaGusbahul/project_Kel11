import joblib
import os
import pandas as pd
from typing import Dict, Any

# ============================================================
# 1. LOAD ARTIFACTS (MODEL, SCALER, ENCODER)
# ============================================================
def load_artifacts() -> Dict[str, Any]:
    """
    Memuat model, scaler, dan encoder dari folder artifacts/.
    """
    artifacts = {}
    base_path = "artifacts"

    model_path = os.path.join(base_path, "model.pkl")
    scaler_path = os.path.join(base_path, "scaler.pkl")

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError("Model atau Scaler tidak ditemukan di folder artifacts/")

    artifacts["model"] = joblib.load(model_path)
    artifacts["scaler"] = joblib.load(scaler_path)

    # Coba muat semua encoder label_*.pkl jika ada
    for file in os.listdir(base_path):
        if file.startswith("label_") and file.endswith(".pkl"):
            key = file.replace(".pkl", "")
            artifacts[key] = joblib.load(os.path.join(base_path, file))

    return artifacts


# ============================================================
# 2. ENCODE CATEGORICAL
# ============================================================
def encode_categorical_columns(df: pd.DataFrame, encoders: Dict[str, Any]) -> pd.DataFrame:
    """
    Melakukan encoding pada kolom kategorikal menggunakan encoder yang disimpan.
    """
    df_encoded = df.copy()
    for col, encoder in encoders.items():
        col_name = col.replace("label_", "")
        if col_name in df_encoded.columns:
            df_encoded[col_name] = encoder.transform(df_encoded[col_name])
    return df_encoded


# ============================================================
# 3. SCALING INPUT
# ============================================================
def preprocess_input(df: pd.DataFrame, scaler) -> pd.DataFrame:
    """
    Menyesuaikan input numerik menggunakan scaler.
    """
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
    df_scaled = df.copy()
    df_scaled[numeric_cols] = scaler.transform(df_scaled[numeric_cols])
    return df_scaled
