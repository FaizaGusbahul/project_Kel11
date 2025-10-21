import folium
from folium.plugins import MarkerCluster
import pandas as pd

def plot_simple_map(df: pd.DataFrame, lat_col="latitude", lon_col="longitude", popup_col=None):
    """
    Membuat peta sederhana menggunakan folium.
    """
    if df.empty or lat_col not in df.columns or lon_col not in df.columns:
        raise ValueError("DataFrame harus memiliki kolom latitude dan longitude")

    # Batasi jumlah titik untuk performa
    if len(df) > 1000:
        df = df.sample(1000)

    m = folium.Map(location=[df[lat_col].mean(), df[lon_col].mean()], zoom_start=9)
    marker_cluster = MarkerCluster().add_to(m)

    for _, row in df.iterrows():
        popup_text = str(row[popup_col]) if popup_col and popup_col in df.columns else ""
        folium.Marker(
            location=[row[lat_col], row[lon_col]],
            popup=popup_text,
            icon=folium.Icon(color="blue", icon="tint", prefix="fa")
        ).add_to(marker_cluster)
    return m
