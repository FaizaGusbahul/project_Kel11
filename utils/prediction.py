import pandas as pd
from typing import Dict, Any
from .preprocessing import encode_categorical_columns, preprocess_input

def predict_from_form(model, scaler, encoders: Dict[str, Any], data_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fungsi prediksi dari data input form.
    - data_dict: dict dari input Streamlit form
    """
    df_input = pd.DataFrame(data_dict)

    # Encode kategorikal & scale numerik
    if encoders:
        df_input = encode_categorical_columns(df_input, encoders)
    if scaler:
        df_input = preprocess_input(df_input, scaler)

    # Prediksi
    y_pred = model.predict(df_input)
    y_prob = None

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(df_input)[:, 1][0]  # probabilitas kelas positif

    return {
        "label": "ADA" if y_pred[0] == 1 else "TIDAK ADA",
        "probabilitas": float(y_prob) if y_prob is not None else None
    }
