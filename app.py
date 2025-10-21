import streamlit as st
import pandas as pd
import joblib
import logging
from typing import Dict, Any
from utils.preprocessing import load_artifacts, preprocess_input, encode_categorical_columns
from utils.prediction import predict_from_form
from utils.visualization import plot_simple_map

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ============================================================
# 1. SETUP PAGE
# ============================================================
st.set_page_config(page_title="Analisis Air Minum Jawa Barat", layout="wide", page_icon="💧")
st.title("💧 Analisis & Prediksi Ketersediaan Air Minum Jawa Barat")
st.markdown("""
Aplikasi ini membantu menganalisis dan memprediksi ketersediaan air minum yang layak berdasarkan data survei per desa di Jawa Barat.  
Gunakan sidebar untuk navigasi antara **visualisasi data** dan **prediksi wilayah**.
""")

# ============================================================
# 2. LOAD ARTIFACTS DENGAN CACHING
# ============================================================
@st.cache_resource(show_spinner=False)
def load_ml_artifacts() -> Dict[str, Any]:
    """Load model, scaler, dan encoders dengan caching untuk performa."""
    try:
        artifacts = load_artifacts()
        logger.info("Artifacts berhasil dimuat.")
        return artifacts
    except FileNotFoundError as e:
        st.error(f"❌ File artifacts tidak ditemukan: {e}")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error memuat artifacts: {e}")
        st.stop()

with st.spinner("⏳ Memuat model dan resource... mohon tunggu sebentar"):
    artifacts = load_ml_artifacts()

model = artifacts["model"]
scaler = artifacts["scaler"]
encoders = {k: v for k, v in artifacts.items() if k.startswith("label_")}
st.success("✅ Model dan resource berhasil dimuat.")

# ============================================================
# 3. NAVIGASI MODE
# ============================================================
mode = st.sidebar.radio("Navigasi", ["📊 Visualisasi Data", "🔮 Prediksi Air Layak"])

# ============================================================
# 4. VISUALISASI DATA
# ============================================================
if mode == "📊 Visualisasi Data":
    st.header("📊 Visualisasi Distribusi Sumber Air Minum")
    st.markdown("Unggah file **CSV** hasil survei per desa untuk melihat distribusi sumber air di setiap kabupaten/kota.")

    uploaded_file = st.file_uploader("Unggah file data.csv", type=["csv"])
    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            st.success("✅ Data berhasil diunggah.")
            st.dataframe(df.head())

            if "bps_nama_kabupaten_kota" in df.columns:
                kabupaten_list = sorted(df["bps_nama_kabupaten_kota"].dropna().unique())
                kabupaten = st.selectbox("Pilih Kabupaten/Kota", kabupaten_list)

                df_filtered = df[df["bps_nama_kabupaten_kota"] == kabupaten]

                # Batasi titik agar tidak berat saat render
                if len(df_filtered) > 1000:
                    df_filtered = df_filtered.sample(1000)
                    st.warning("⚠️ Data besar, hanya menampilkan 1000 titik pertama untuk mempercepat loading.")

                # Coba tampilkan peta jika ada koordinat
                if {"latitude", "longitude"}.issubset(df_filtered.columns):
                    m = plot_simple_map(df_filtered, lat_col="latitude", lon_col="longitude", popup_col="bps_nama_desa_kelurahan")
                    st.subheader(f"Peta Distribusi Sumber Air - {kabupaten}")
                    st.components.v1.html(m._repr_html_(), height=500)
                else:
                    st.info("Data tidak memiliki kolom koordinat, menampilkan statistik dasar.")
                    sumber_cols = [c for c in df_filtered.columns if "ketersediaan_air_minum_sumber" in c]
                    if sumber_cols:
                        st.subheader("Distribusi Sumber Air di Kabupaten Ini")
                        st.bar_chart(df_filtered[sumber_cols].sum())
                    else:
                        st.warning("Tidak ditemukan kolom sumber air di data yang diunggah.")
            else:
                st.error("Kolom 'bps_nama_kabupaten_kota' tidak ditemukan di dataset.")
        except Exception as e:
            st.error(f"❌ Error memproses file: {e}")
            logger.error(f"Error memproses uploaded file: {e}")
    else:
        st.info("Unggah file data.csv untuk memulai visualisasi.")

# ============================================================
# 5. PREDIKSI AIR LAYAK
# ============================================================
elif mode == "🔮 Prediksi Air Layak":
    st.header("🔮 Prediksi Ketersediaan Air Minum Layak per Desa")
    st.markdown("Masukkan nama wilayah dan kondisi sumber air yang tersedia untuk mendapatkan prediksi kelayakan air minum.")

    with st.form("prediction_form"):
        kabupaten = st.text_input("Nama Kabupaten/Kota", placeholder="Contoh: Kabupaten Bogor")
        kecamatan = st.text_input("Nama Kecamatan", placeholder="Contoh: Gunung Putri")

        sumber_air_options = [
            "ketersediaan_air_minum_sumber_ledeng_meteran",
            "ketersediaan_air_minum_sumber_ledeng_tanpa_meteran",
            "ketersediaan_air_minum_sumber_sumur",
            "ketersediaan_air_minum_sumber_sumur_bor",
            "ketersediaan_air_minum_sumber_mata_air",
            "ketersediaan_air_minum_sumber_sungai",
            "ketersediaan_air_minum_sumber_hujan",
            "ketersediaan_air_minum_sumber_lainnya",
        ]

        sumber_air = st.multiselect(
            "Pilih sumber air yang ADA di desa ini:",
            sumber_air_options,
            help="Pilih semua sumber air yang tersedia. Jika tidak ada, biarkan kosong."
        )

        submitted = st.form_submit_button("🔍 Prediksi")

        if submitted:
            if not kabupaten or not kecamatan:
                st.error("Harap isi nama kabupaten dan kecamatan.")
            else:
                data_dict = {
                    "bps_nama_kabupaten_kota": [kabupaten],
                    "bps_nama_kecamatan": [kecamatan],
                }
                for s in sumber_air_options:
                    data_dict[s] = [1 if s in sumber_air else 0]

                try:
                    result = predict_from_form(model, scaler, encoders, data_dict)
                    label = result.get("label", "Tidak diketahui")
                    prob = result.get("probabilitas", None)

                    st.success(f"Hasil Prediksi: **{label}**" + (f" (Probabilitas: {prob:.2f})" if prob else ""))

                    if label == "ADA":
                        st.info("✅ Desa ini kemungkinan memiliki ketersediaan air minum yang layak.")
                    else:
                        st.warning("⚠️ Desa ini kemungkinan kekurangan sumber air minum layak.")

                    st.caption("Prediksi ini bersifat estimasi. Verifikasi dengan data lapangan tetap diperlukan.")
                except Exception as e:
                    st.error(f"Terjadi kesalahan saat prediksi: {e}")
                    logger.error(f"Prediction error: {e}")

# ============================================================
# 6. FOOTER
# ============================================================
st.sidebar.markdown("---")
st.sidebar.write("👩🏻‍💻 *Developed by Kelompok 11*")
