# utils/__init__.py

"""
Package utils untuk aplikasi Analisis Air Minum Jawa Barat.

Modul-modul utama:
- preprocessing: Fungsi untuk memuat artifacts dan preprocessing data.
- prediction: Fungsi untuk melakukan prediksi.
- visualization: Fungsi untuk visualisasi data.
"""

# Import dari modul preprocessing
from .preprocessing import (
    load_artifacts,
    preprocess_input,
    encode_categorical_columns
)

# Import dari modul prediction
from .prediction import (
    predict_from_form,
    predict_from_csv
)

# Import dari modul visualization
from .visualization import (
    plot_map,
    plot_simple_map
)

# Daftar semua yang diekspor (untuk kontrol eksplisit)
__all__ = [
    # Preprocessing
    "load_artifacts",
    "preprocess_input",
    "encode_categorical_columns",
    # Prediction
    "predict_from_form",
    "predict_from_csv",
    # Visualization
    "plot_map",
    "plot_simple_map"
]

# Versi package (opsional, untuk tracking)
__version__ = "1.0.0"
