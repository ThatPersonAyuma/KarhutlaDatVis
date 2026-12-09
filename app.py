"""Aplikasi Streamlit Standalone: Dashboard Penyebaran & Prakiraan Hotspot Indonesia.

Siap dideploy sebagai satu file tunggal (misalnya streamlit_app.py / app.py)
tanpa bergantung pada modul paket eksternal. Menggunakan artefak:
- models/xgb_titik_panas.json
- models/model_card.json
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

# ---------------------------------------------------------
# 1. KONFIGURASI HALAMAN & STYLING CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="Dashboard Penyebaran & Prakiraan Hotspot Indonesia",
    layout="wide",
    initial_sidebar_state="collapsed"
)

WARNA = {
    "latar": "#FAF3EB",
    "kartu": "#FFFDF9",
    "garis": "#2C2C2C",
    "teks": "#1E1E1E",
    "redup": "#555555",
    "grid": "#E5DFD7",
    "konteks": "#D8D0C5",
    "rendah": "#F4A261",
    "sedang": "#E76F51",
    "tinggi": "#B5171E",
}

st.markdown(f"""
<style>
    .block-container {{
        padding-top: 3.4rem !important;
        padding-bottom: 1.2rem;
        padding-left: 1.5rem;
        padding-right: 1.5rem;
        background-color: {WARNA['latar']};
    }}
    .stApp {{
        background-color: {WARNA['latar']};
    }}
    .dashboard-header-box {{
        background-color: {WARNA['kartu']};
        border: 2px solid {WARNA['garis']};
        border-radius: 14px;
        padding: 12px 20px;
        margin-bottom: 0.75rem;
        box-shadow: 2px 2px 0px rgba(44,44,44,0.1);
        text-align: center;
    }}
    .main-dashboard-title {{
        font-size: 1.65rem;
        font-weight: 800;
        color: {WARNA['teks']};
        margin: 0;
        line-height: 1.25;
        letter-spacing: -0.3px;
    }}
    .main-dashboard-subtitle {{
        font-size: 0.85rem;
        font-weight: 500;
        color: {WARNA['redup']};
        margin-top: 3px;
    }}
    [data-testid="stVerticalBlockBorderWrapper"], div[class*="st-key-kartu"] {{
        background-color: {WARNA['kartu']};
        border: 2px solid {WARNA['garis']} !important;
        border-radius: 14px !important;
        padding: 12px 14px !important;
        box-shadow: 2px 2px 0px rgba(44,44,44,0.1);
    }}
    .kpi-pill {{
        background-color: {WARNA['latar']};
        border: 1.8px solid {WARNA['garis']};
        border-radius: 10px;
        padding: 9px 12px;
        margin-bottom: 10px;
        text-align: center;
    }}
    .kpi-pill:last-child {{ margin-bottom: 0px; }}
    .kpi-title {{ font-size: 0.82rem; font-weight: 600; color: {WARNA['redup']}; margin-bottom: 2px; }}
    .kpi-value {{ font-size: 1.3rem; font-weight: 800; color: {WARNA['teks']}; }}
    .kpi-note {{ font-size: 0.75rem; color: {WARNA['redup']}; margin-top: 2px; }}
    .kpi-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; padding-bottom: 1rem; }}
    .kpi-grid .kpi-pill {{ margin-bottom: 0; }}
    .kpi-grid .kpi-wide {{ grid-column: 1 / -1; }}
    .section-header {{
        font-size: 0.95rem;
        font-weight: 700;
        color: {WARNA['garis']};
        text-align: center;
        margin-bottom: 6px;
    }}
    div[data-testid="stRadio"] > div {{
        justify-content: center;
        background-color: {WARNA['kartu']};
        border: 2px solid {WARNA['garis']};
        border-radius: 12px;
        padding: 6px 14px;
        box-shadow: 2px 2px 0px rgba(44,44,44,0.1);
    }}
    .pred-result-box {{
        background-color: {WARNA['latar']};
        border: 2px solid {WARNA['garis']};
        border-radius: 12px;
        padding: 14px;
        text-align: center;
        margin-top: 4px;
    }}
    [data-testid="stCode"] .token.keyword, [data-testid="stCode"] .token.function {{ color: #2B5B84; }}
    [data-testid="stCode"] .token.operator, [data-testid="stCode"] .token.decorator {{ color: #9C3D1F; }}
    [data-testid="stCode"] .token.punctuation, [data-testid="stCode"] .token.comment {{ color: #5E5A55; }}
    [data-testid="stCode"] .token.string {{ color: #2E6B3A; }}
    button[aria-label^="Help for"] {{ padding: 4px; margin: -4px; }}
    @media (max-width: 640px) {{ button[aria-label^="Help for"] {{ padding: 14px; margin: -14px; }} }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. JUDUL UTAMA DASHBOARD
# ---------------------------------------------------------
st.markdown("""
<div class="dashboard-header-box">
    <div class="main-dashboard-title">Dashboard Penyebaran & Prakiraan Hotspot Indonesia</div>
    <div class="main-dashboard-subtitle">Monitoring Sebaran Titik Panas, Analisis Spasial-Meteorologi, dan Prediksi Prioritas Patroli (XGBoost)</div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 3. KONTRAK SKEMA & ENGINE INFERENSI MANDIRI (STANDALONE)
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
FOLDER_MODEL = BASE_DIR / "models"
PATH_MODEL = FOLDER_MODEL / "xgb_titik_panas.json"
PATH_KARTU = FOLDER_MODEL / "model_card.json"
CONTOH_FITUR = BASE_DIR / "data" / "sample" / "fitur_contoh_2025-09-15.csv"

FITUR = [
    "temperature_mean_week",
    "temperature_max_week",
    "temperature_min_week",
    "humidity_mean_week",
    "rainfall_sum_week",
    "wind_speed_mean_week",
    "solar_radiation_mean_week",
    "hotspot_count_week",
    "hotspot_lag_1w",
    "hotspot_lag_2w",
    "hotspot_lag_4w",
    "rainfall_sum_4w_including_current",
    "temperature_mean_4w_including_current",
    "humidity_mean_4w_including_current",
    "target_week_sin",
    "target_week_cos",
    "grid_latitude",
    "grid_longitude",
]
TARGET = "target_hotspot_next_week"
FITUR_HITUNGAN = ["hotspot_count_week", "hotspot_lag_1w", "hotspot_lag_2w", "hotspot_lag_4w"]
KOLOM_IDENTITAS = ["POWER_Grid_ID", "week_start", "target_week_start", "grid_latitude", "grid_longitude"]
MINGGU_PER_TAHUN = 52.1775

KOLOM_CUACA_HARIAN = [
    "POWER_Grid_ID", "POWER_Grid_Latitude", "POWER_Grid_Longitude", "NASA_Date_UTC",
    "T2M", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR", "WS10M", "ALLSKY_SFC_SW_DWN",
]
KOLOM_DETEKSI = ["POWER_Grid_ID", "NASA_Date_UTC"]
AMBANG_HUJAN_WASPADA_MM = 50.0

SUMBER_CONTOH = "Contoh: minggu 15 September 2025"
SUMBER_FITUR = "Unggah CSV fitur mingguan"
SUMBER_HARIAN = "Unggah data harian NASA POWER + SiPongi"
POLA_GRID = re.compile(r"LAT_([mp])(\d+)d(\d+)_LON_([mp])(\d+)d(\d+)")
BULAN_ID = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

PROVINCE_AREA = {
    "Riau": 87023, "Jambi": 50058, "Sumatera Selatan": 91592,
    "Kalimantan Barat": 147307, "Kalimantan Tengah": 153564,
    "Kalimantan Selatan": 38744, "Kalimantan Timur": 129066,
    "Kalimantan Utara": 75467, "Papua": 319036, "Papua Selatan": 117849,
    "Sulawesi Tengah": 61841, "Sulawesi Tenggara": 38067,
    "Nusa Tenggara Timur": 48718, "Nusa Tenggara Barat": 18572,
    "Aceh": 57956, "Sumatera Utara": 72981, "Lampung": 34623,
    "Bangka Belitung": 16424
}

FEATURE_GROUPS = {
    "Historis Hotspot (Lag)": {
        "hotspot_count_week": "Hotspot Periode Ini (t)",
        "hotspot_lag_1w": "Hotspot Lag 1 Periode",
        "hotspot_lag_2w": "Hotspot Lag 2 Periode",
        "hotspot_lag_4w": "Hotspot Lag 4 Periode",
        "deteksi_modis": "Deteksi MODIS Nasional",
    },
    "Meteorologi & Iklim": {
        "hujan_mm_hari": "Curah Hujan (mm/hari)",
        "rainfall_sum_4w_including_current": "Akumulasi Hujan (4 Periode)",
        "rh": "Kelembaban Relatif (RH %)",
        "humidity_mean_4w_including_current": "Rata-rata RH (4 Periode)",
    },
    "Siklus Musiman": {
        "target_week_sin": "Siklus Musim (Sin)",
        "target_week_cos": "Siklus Musim (Cos)",
    }
}

CONFIDENCE_COLORS = {
    "Low": WARNA["rendah"],
    "Medium": WARNA["sedang"],
    "High": WARNA["tinggi"]
}


class PeringatanInput(UserWarning):
    """Peringatan validasi input inferensi model."""


def cari_periode_kosong(deteksi: pd.DataFrame, tgl_mulai: str, tgl_akhir: str, min_hari: int = 14) -> list[tuple[str, str]]:
    """Mendeteksi rentang tanggal berturut-turut tanpa deteksi pada data."""
    if deteksi.empty or "NASA_Date_UTC" not in deteksi.columns:
        return [(tgl_mulai, tgl_akhir)]
    tgl_ada = set(pd.to_datetime(deteksi["NASA_Date_UTC"], errors="coerce").dropna().dt.normalize())
    semua_tgl = pd.date_range(pd.Timestamp(tgl_mulai).normalize(), pd.Timestamp(tgl_akhir).normalize(), freq="D")
    kosong = []
    awal_run = None
    akhir_run = None
    for d in semua_tgl:
        if d not in tgl_ada:
            if awal_run is None:
                awal_run = d
            akhir_run = d
        else:
            if awal_run is not None and (akhir_run - awal_run).days + 1 >= min_hari:
                kosong.append((str(awal_run.date()), str(akhir_run.date())))
            awal_run = akhir_run = None
    if awal_run is not None and (akhir_run - awal_run).days + 1 >= min_hari:
        kosong.append((str(awal_run.date()), str(akhir_run.date())))
    return kosong


def kena_periode_kosong(df_fitur: pd.DataFrame, periode_kosong: list[tuple[str, str]]) -> pd.Series:
    """Menandai baris minggu yang bersinggungan dengan periode data kosong."""
    if not periode_kosong or "week_start" not in df_fitur.columns:
        return pd.Series(False, index=df_fitur.index)
    ws = pd.to_datetime(df_fitur["week_start"], errors="coerce")
    we = ws + pd.Timedelta(days=6)
    mask = pd.Series(False, index=df_fitur.index)
    for mulai_str, akhir_str in periode_kosong:
        m = pd.Timestamp(mulai_str)
        a = pd.Timestamp(akhir_str)
        mask |= (ws <= a) & (we >= m)
    return mask


def bangun_fitur_mingguan(cuaca_harian: pd.DataFrame, deteksi: pd.DataFrame) -> pd.DataFrame:
    """Membangun 18 fitur mingguan (Senin-Minggu) dari data harian NASA POWER dan SiPongi."""
    hilang_c = [c for c in KOLOM_CUACA_HARIAN if c not in cuaca_harian.columns]
    if hilang_c:
        raise KeyError(f"Kolom cuaca harian tidak lengkap: {', '.join(hilang_c)}")
    hilang_d = [c for c in KOLOM_DETEKSI if c not in deteksi.columns]
    if hilang_d:
        raise KeyError(f"Kolom deteksi tidak lengkap: {', '.join(hilang_d)}")

    c = cuaca_harian.copy()
    c["NASA_Date_UTC"] = pd.to_datetime(c["NASA_Date_UTC"], errors="coerce")
    c = c.dropna(subset=["POWER_Grid_ID", "NASA_Date_UTC"])
    c["week_start"] = c["NASA_Date_UTC"] - pd.to_timedelta(c["NASA_Date_UTC"].dt.weekday, unit="D")

    for col in ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR", "WS10M", "ALLSKY_SFC_SW_DWN",
                "POWER_Grid_Latitude", "POWER_Grid_Longitude"]:
        c[col] = pd.to_numeric(c[col], errors="coerce")

    agg_c = (
        c.groupby(["POWER_Grid_ID", "week_start"], as_index=False)
        .agg(
            n_hari=("NASA_Date_UTC", "nunique"),
            grid_latitude=("POWER_Grid_Latitude", "first"),
            grid_longitude=("POWER_Grid_Longitude", "first"),
            temperature_mean_week=("T2M", "mean"),
            temperature_max_week=("T2M_MAX", "max"),
            temperature_min_week=("T2M_MIN", "min"),
            humidity_mean_week=("RH2M", "mean"),
            rainfall_sum_week=("PRECTOTCORR", "sum"),
            wind_speed_mean_week=("WS10M", "mean"),
            solar_radiation_mean_week=("ALLSKY_SFC_SW_DWN", "mean"),
        )
    )
    agg_c = agg_c[agg_c["n_hari"] == 7].drop(columns=["n_hari"])
    if agg_c.empty:
        return pd.DataFrame()

    d = deteksi.copy()
    d["NASA_Date_UTC"] = pd.to_datetime(d["NASA_Date_UTC"], errors="coerce")
    d = d.dropna(subset=["POWER_Grid_ID", "NASA_Date_UTC"])
    d["week_start"] = d["NASA_Date_UTC"] - pd.to_timedelta(d["NASA_Date_UTC"].dt.weekday, unit="D")
    agg_d = d.groupby(["POWER_Grid_ID", "week_start"], as_index=False).size().rename(columns={"size": "hotspot_count_week"})

    df = agg_c.merge(agg_d, on=["POWER_Grid_ID", "week_start"], how="left")
    df["hotspot_count_week"] = df["hotspot_count_week"].fillna(0).astype(int)
    df = df.sort_values(["POWER_Grid_ID", "week_start"]).reset_index(drop=True)

    grp = df.groupby("POWER_Grid_ID", group_keys=False)
    df["hotspot_lag_1w"] = grp["hotspot_count_week"].shift(1)
    df["hotspot_lag_2w"] = grp["hotspot_count_week"].shift(2)
    df["hotspot_lag_4w"] = grp["hotspot_count_week"].shift(4)

    df["rainfall_sum_4w_including_current"] = grp["rainfall_sum_week"].transform(lambda s: s.rolling(4, min_periods=4).sum())
    df["temperature_mean_4w_including_current"] = grp["temperature_mean_week"].transform(lambda s: s.rolling(4, min_periods=4).mean())
    df["humidity_mean_4w_including_current"] = grp["humidity_mean_week"].transform(lambda s: s.rolling(4, min_periods=4).mean())

    df["target_week_start"] = df["week_start"] + pd.Timedelta(days=7)
    iso_week = df["target_week_start"].dt.isocalendar().week.astype(float)
    df["target_week_sin"] = np.sin(2.0 * np.pi * iso_week / MINGGU_PER_TAHUN)
    df["target_week_cos"] = np.cos(2.0 * np.pi * iso_week / MINGGU_PER_TAHUN)

    next_hs = df[["POWER_Grid_ID", "week_start", "hotspot_count_week"]].rename(
        columns={"week_start": "target_week_start", "hotspot_count_week": TARGET}
    )
    df = df.merge(next_hs, on=["POWER_Grid_ID", "target_week_start"], how="left")

    df = df.dropna(subset=FITUR).reset_index(drop=True)
    for col in FITUR_HITUNGAN:
        df[col] = df[col].round().astype(int)
    return df


class StandaloneModelTitikPanas:
    """Wrapper mandiri untuk model XGBoost Titik Panas & model_card.json."""

    def __init__(self, booster: xgb.Booster, kartu: dict):
        self.booster = booster
        self.kartu = kartu
        self.fitur = list(kartu.get("fitur", FITUR))

    @classmethod
    def muat(cls, folder_model: Path = FOLDER_MODEL) -> "StandaloneModelTitikPanas":
        path_model = folder_model / "xgb_titik_panas.json"
        path_kartu = folder_model / "model_card.json"
        if not path_model.exists():
            raise FileNotFoundError(f"Berkas model tidak ditemukan: {path_model}")

        kartu = {}
        if path_kartu.exists():
            with open(path_kartu, "r", encoding="utf-8") as f:
                kartu = json.load(f)

            sha_expected = kartu.get("artefak", {}).get("sha256")
            if sha_expected:
                sha_actual = hashlib.sha256(path_model.read_bytes()).hexdigest()
                if sha_actual != sha_expected:
                    warnings.warn(
                        f"Checksum SHA-256 model berbeda dengan model_card.json ({sha_actual[:12]} != {sha_expected[:12]}).",
                        PeringatanInput,
                    )

        booster = xgb.Booster()
        booster.load_model(str(path_model))
        return cls(booster=booster, kartu=kartu)

    def prediksi(self, df_fitur: pd.DataFrame) -> np.ndarray:
        hilang = [c for c in self.fitur if c not in df_fitur.columns]
        if hilang:
            raise KeyError(f"Kolom fitur berikut tidak ditemukan: {', '.join(hilang)}")

        X = df_fitur[self.fitur].apply(pd.to_numeric, errors="coerce")
        if X.isna().any().any():
            kol_na = X.columns[X.isna().any()].tolist()
            raise ValueError(f"Terdapat nilai kosong/non-numerik pada kolom fitur: {', '.join(kol_na)}")

        for col in FITUR_HITUNGAN:
            if col in X.columns and (X[col] < 0).any():
                raise ValueError(f"Fitur hitungan '{col}' tidak boleh bernilai negatif.")

        dmat = xgb.DMatrix(X, feature_names=self.fitur)
        raw_pred = np.asarray(self.booster.predict(dmat), dtype=float)

        transformasi = str(self.kartu.get("target", {}).get("transformasi", "")).lower()
        if "log1p" in transformasi:
            raw_pred = np.expm1(np.maximum(0.0, raw_pred))

        return np.maximum(0.0, raw_pred)

    def prediksi_tabel(self, df_fitur: pd.DataFrame) -> pd.DataFrame:
        pred = self.prediksi(df_fitur)
        hasil = pd.DataFrame(index=df_fitur.index)
        for col in KOLOM_IDENTITAS:
            if col in df_fitur.columns:
                hasil[col] = df_fitur[col].values

        hasil["prediksi_titik_panas"] = pred
        hujan_4w = pd.to_numeric(df_fitur["rainfall_sum_4w_including_current"], errors="coerce")
        hasil["hujan_4mgg_mm"] = hujan_4w.values
        hasil["grid_waspada_hujan"] = (hujan_4w <= AMBANG_HUJAN_WASPADA_MM).values

        periode_kosong_kartu = self.kartu.get("data", {}).get("periode_kosong", [])
        hasil["data_tidak_lengkap"] = kena_periode_kosong(df_fitur, periode_kosong_kartu).values

        if "target_week_start" in hasil.columns:
            hasil["peringkat_prioritas"] = (
                hasil.groupby("target_week_start")["prediksi_titik_panas"]
                .rank(ascending=False, method="first")
                .astype(int)
            )
        else:
            hasil["peringkat_prioritas"] = (
                hasil["prediksi_titik_panas"].rank(ascending=False, method="first").astype(int)
            )
        return hasil


def prakiraan_dari_harian(
    model: StandaloneModelTitikPanas,
    cuaca_harian: pd.DataFrame,
    deteksi: pd.DataFrame,
    minggu_fitur: str | None = None
) -> pd.DataFrame:
    """Bangun fitur dari data harian lalu prakirakan minggu setelah minggu fitur terpilih."""
    fitur = bangun_fitur_mingguan(cuaca_harian, deteksi)
    if fitur.empty:
        raise ValueError("Tidak ada minggu fitur yang lengkap. Butuh minimal 5 minggu data harian berturut-turut.")
    minggu = pd.Timestamp(minggu_fitur) if minggu_fitur else fitur["week_start"].max()
    if minggu.weekday() != 0:
        raise ValueError(f"Minggu fitur harus hari Senin, bukan {minggu.date()} ({minggu.day_name()}).")
    pilih = fitur[fitur["week_start"].eq(minggu)].reset_index(drop=True)
    if pilih.empty:
        tersedia = fitur["week_start"].drop_duplicates().sort_values()
        raise ValueError(
            f"Minggu fitur {minggu.date()} tidak tersedia. Rentang: {tersedia.min().date()} s.d. {tersedia.max().date()}"
        )

    hasil = model.prediksi_tabel(pilih)
    tanggal_det = pd.to_datetime(deteksi["NASA_Date_UTC"], errors="coerce").dropna()
    baru = (
        cari_periode_kosong(
            deteksi,
            str(pd.to_datetime(cuaca_harian["NASA_Date_UTC"]).min().date()),
            str(tanggal_det.max().date())
        )
        if len(tanggal_det) else []
    )
    hasil["data_tidak_lengkap"] |= kena_periode_kosong(pilih, baru)
    if TARGET in pilih and pilih[TARGET].notna().any():
        hasil["aktual_titik_panas"] = pilih[TARGET].values
    return hasil.sort_values("peringkat_prioritas").reset_index(drop=True)


# ---------------------------------------------------------
# 4. CACHED LOADERS & HELPER FUNCTIONS
# ---------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(BASE_DIR / "data" / "processed" / "titik_panas_ringkas.csv")
    df["Tanggal"] = pd.to_datetime(df["Tanggal"], format="%Y-%m-%d", errors="coerce")
    df = df.dropna(subset=["Tanggal"])

    conf_map = {
        "low": "Low", "rendah": "Low", "l": "Low",
        "medium": "Medium", "sedang": "Medium", "nominal": "Medium", "m": "Medium",
        "high": "High", "tinggi": "High", "h": "High"
    }
    df["Confidence"] = (
        df["Confidence"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(conf_map)
        .fillna(df["Confidence"].astype(str).str.strip().str.capitalize())
    )

    df["pulau"] = df["pulau"].astype(str).str.strip()
    df["provinsi"] = df["provinsi"].astype(str).str.strip()
    df["kabkota"] = df["kabkota"].astype(str).str.strip()
    df["sensor"] = df["sensor"].astype(str).str.strip().str.upper()

    df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")

    df["tahun"] = df["Tanggal"].dt.year
    df["bulan"] = df["Tanggal"].dt.strftime("%b")
    df["tahun_bulan"] = df["Tanggal"].dt.strftime("%Y-%m")
    df["periode_str"] = df["Tanggal"].dt.to_period("M").dt.to_timestamp().dt.strftime("%Y-%m-%d")

    if "luas_km2" not in df.columns:
        df["luas_km2"] = df["provinsi"].map(lambda p: PROVINCE_AREA.get(p, 55000))

    df_cuaca = pd.read_csv(BASE_DIR / "data" / "processed" / "cuaca_bulanan_nasional.csv")
    df_cuaca["periode_dt"] = pd.to_datetime(df_cuaca["periode"], errors="coerce")
    df_cuaca = df_cuaca.dropna(subset=["periode_dt"]).sort_values("periode_dt").reset_index(drop=True)
    df_cuaca["periode_str"] = df_cuaca["periode_dt"].dt.strftime("%Y-%m-%d")
    df_cuaca["tahun"] = df_cuaca["periode_dt"].dt.year

    for col in ["hujan_mm_hari", "rh", "deteksi_modis"]:
        if col in df_cuaca.columns:
            df_cuaca[col] = pd.to_numeric(df_cuaca[col], errors="coerce")

    hs_per_periode = df.groupby("periode_str").size().rename("hotspot_count_week").reset_index()
    df_cuaca = df_cuaca.merge(hs_per_periode, on="periode_str", how="left")
    df_cuaca["hotspot_count_week"] = df_cuaca["hotspot_count_week"].fillna(df_cuaca.get("deteksi_modis", 0))

    df_cuaca["hotspot_lag_1w"] = df_cuaca["hotspot_count_week"].shift(1)
    df_cuaca["hotspot_lag_2w"] = df_cuaca["hotspot_count_week"].shift(2)
    df_cuaca["hotspot_lag_4w"] = df_cuaca["hotspot_count_week"].shift(4)
    df_cuaca["rainfall_sum_4w_including_current"] = df_cuaca["hujan_mm_hari"].rolling(4, min_periods=1).sum()
    df_cuaca["humidity_mean_4w_including_current"] = df_cuaca["rh"].rolling(4, min_periods=1).mean()

    bulan_idx = df_cuaca["periode_dt"].dt.month
    df_cuaca["target_week_sin"] = np.sin(2 * np.pi * bulan_idx / 12.0)
    df_cuaca["target_week_cos"] = np.cos(2 * np.pi * bulan_idx / 12.0)
    df_cuaca["hotspot_next_period"] = df_cuaca["hotspot_count_week"].shift(-1)

    cuaca_cols = [
        "periode_str", "hujan_mm_hari", "rh", "deteksi_modis",
        "hotspot_count_week", "hotspot_lag_1w", "hotspot_lag_2w", "hotspot_lag_4w",
        "rainfall_sum_4w_including_current", "humidity_mean_4w_including_current",
        "target_week_sin", "target_week_cos"
    ]
    df = df.merge(df_cuaca[cuaca_cols], on="periode_str", how="left")
    return df, df_cuaca


@st.cache_resource
def muat_model_standalone() -> StandaloneModelTitikPanas:
    return StandaloneModelTitikPanas.muat(FOLDER_MODEL)


@st.cache_data
def baca_csv(sumber) -> pd.DataFrame:
    return pd.read_csv(sumber)


def koordinat(grid_id: str) -> tuple[float, float]:
    m = POLA_GRID.fullmatch(str(grid_id))
    if not m:
        return float("nan"), float("nan")
    lat = float(f"{m[2]}.{m[3]}") * (-1 if m[1] == "m" else 1)
    lon = float(f"{m[5]}.{m[6]}") * (-1 if m[4] == "m" else 1)
    return lat, lon


def jalankan(fungsi, *args):
    with warnings.catch_warnings(record=True) as tercatat:
        warnings.simplefilter("always", PeringatanInput)
        hasil = fungsi(*args)
    pesan = [str(w.message) for w in tercatat if issubclass(w.category, PeringatanInput)]
    return hasil, pesan


def prakiraan_dari_fitur(model: StandaloneModelTitikPanas, fitur: pd.DataFrame) -> pd.DataFrame:
    fitur_valid = fitur.copy()
    # Jika kolom suhu 4 minggu tidak ada di CSV unggahan namun suhu mingguan ada, gunakan suhu mingguan
    if "temperature_mean_4w_including_current" not in fitur_valid.columns and "temperature_mean_week" in fitur_valid.columns:
        fitur_valid["temperature_mean_4w_including_current"] = fitur_valid["temperature_mean_week"]

    hasil = model.prediksi_tabel(fitur_valid)
    if TARGET in fitur_valid and fitur_valid[TARGET].notna().any():
        hasil["aktual_titik_panas"] = fitur_valid[TARGET].to_numpy()
    urut = [k for k in ["target_week_start", "peringkat_prioritas"] if k in hasil]
    return hasil.sort_values(urut).reset_index(drop=True)


def format_tanggal_id(t: pd.Timestamp) -> str:
    return f"{t.day} {BULAN_ID[t.month - 1]} {t.year}"


def rentang_minggu(awal: pd.Timestamp) -> str:
    akhir = awal + pd.Timedelta(days=6)
    if (awal.year, awal.month) == (akhir.year, akhir.month):
        return f"{awal.day}–{format_tanggal_id(akhir)}"
    if awal.year == akhir.year:
        return f"{awal.day} {BULAN_ID[awal.month - 1]} – {format_tanggal_id(akhir)}"
    return f"{format_tanggal_id(awal)} – {format_tanggal_id(akhir)}"


def format_angka(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def format_lokasi(lat: float, lon: float) -> str:
    if pd.isna(lat) or pd.isna(lon):
        return "-"
    ns = "LS" if lat < 0 else "LU"
    ew = "BB" if lon < 0 else "BT"
    return f"{abs(lat):.2f}° {ns}, {abs(lon):.2f}° {ew}".replace(".", ",")


def catatan_grid(baris) -> str:
    isi = []
    if baris.get("grid_waspada_hujan", False):
        isi.append("Kering")
    if baris.get("data_tidak_lengkap", False):
        isi.append("Data tidak lengkap")
    return ", ".join(isi)


def pil_kpi(judul: str, nilai: str, catatan_kecil: str = "", lebar: bool = False) -> str:
    catatan_html = f'<div class="kpi-note">{html.escape(catatan_kecil)}</div>' if catatan_kecil else ""
    kelas = "kpi-pill kpi-wide" if lebar else "kpi-pill"
    return (
        f'<div class="{kelas}"><div class="kpi-title">{html.escape(judul)}</div>'
        f'<div class="kpi-value">{html.escape(nilai)}</div>{catatan_html}</div>'
    )


def json_aman(rekaman: list[dict]) -> str:
    return json.dumps(rekaman, ensure_ascii=False).replace("<", "\\u003c")


df_raw, df_cuaca_raw = load_data()

# ---------------------------------------------------------
# 5. NAVIGASI SLIDE (3 SLIDE) & FILTER TAHUN GLOBAL
# ---------------------------------------------------------
slide_aktif = st.radio(
    "Navigasi Slide",
    options=[
        "Slide 1: Overview, Confidence & Tren Waktu",
        "Slide 2: Analisis Spasial, Cuaca & Korelasi Prediktif",
        "Slide 3: Prakiraan Grid, Eksplorasi & Simulasi Prediksi (XGBoost)"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

tahun_tersedia = sorted(
    set(df_raw["tahun"].dropna().unique()).union(set(df_cuaca_raw["tahun"].dropna().unique()))
)
with st.container(border=True):
    col_filter_label, col_filter_slider = st.columns([1.2, 3.8], vertical_alignment="center")
    with col_filter_label:
        st.markdown('<div class="section-header" style="text-align:left;margin-bottom:0;">Filter Tahun Global</div>', unsafe_allow_html=True)
    with col_filter_slider:
        if len(tahun_tersedia) > 1:
            rentang_tahun = st.select_slider(
                "Pilih Rentang Tahun Global",
                options=tahun_tersedia,
                value=(min(tahun_tersedia), max(tahun_tersedia)),
                label_visibility="collapsed"
            )
            tahun_min, tahun_max = rentang_tahun[0], rentang_tahun[1]
        elif len(tahun_tersedia) == 1:
            tahun_min = tahun_max = tahun_tersedia[0]
            st.markdown(f"<div style='font-weight:700;'>Tahun Aktif: {tahun_min}</div>", unsafe_allow_html=True)
        else:
            tahun_min = tahun_max = None
            st.markdown("<div style='font-weight:700;'>Tahun tidak tersedia</div>", unsafe_allow_html=True)

if tahun_min is not None and tahun_max is not None:
    df_year = df_raw[(df_raw["tahun"] >= tahun_min) & (df_raw["tahun"] <= tahun_max)].copy()
    df_cuaca_year = df_cuaca_raw[(df_cuaca_raw["tahun"] >= tahun_min) & (df_cuaca_raw["tahun"] <= tahun_max)].copy()
else:
    df_year = df_raw.copy()
    df_cuaca_year = df_cuaca_raw.copy()

GLOBAL_MAX_CONF = int(df_year.groupby("Confidence").size().max()) if not df_year.empty else 10


# ---------------------------------------------------------
# 6. FUNGSI RENDER D3.JS CHARTS (SLIDE 1, SLIDE 2 & SLIDE 3)
# ---------------------------------------------------------
def render_d3_confidence(data_json, y_max_const):
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #chart {{ width: 100%; height: 275px; }}
            .tooltip {{
                position: absolute; background: #2C2C2C; color: #fff;
                padding: 6px 10px; border-radius: 6px; font-size: 12px;
                pointer-events: none; opacity: 0; transition: opacity 0.15s;
            }}
        </style>
    </head>
    <body>
        <div id="chart"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const data = {data_json};
            const yMaxConst = {y_max_const};

            function draw() {{
                const container = document.getElementById("chart");
                const width = Math.max(container.getBoundingClientRect().width, 280);
                const height = 275;
                const margin = {{top: 25, right: 20, bottom: 35, left: 55}};

                d3.select("#chart").selectAll("*").remove();
                const svg = d3.select("#chart").append("svg").attr("width", width).attr("height", height);

                const x = d3.scaleBand()
                    .domain(data.map(d => d.Confidence))
                    .range([margin.left, width - margin.right])
                    .padding(0.38);

                const y = d3.scaleLinear()
                    .domain([0, Math.max(yMaxConst * 1.15, 5)])
                    .nice()
                    .range([height - margin.bottom, margin.top]);

                const color = d3.scaleOrdinal()
                    .domain(["Low", "Medium", "High"])
                    .range(["{CONFIDENCE_COLORS['Low']}", "{CONFIDENCE_COLORS['Medium']}", "{CONFIDENCE_COLORS['High']}"]);

                svg.append("g")
                    .attr("transform", `translate(${{margin.left}},0)`)
                    .call(d3.axisLeft(y).ticks(5).tickSize(-(width - margin.left - margin.right)).tickFormat(""))
                    .selectAll("line").attr("stroke", "#E5DFD7").attr("stroke-dasharray", "3,3");
                svg.selectAll(".domain").remove();

                svg.append("g").attr("transform", `translate(0,${{height - margin.bottom}})`)
                    .call(d3.axisBottom(x)).selectAll("text").style("font-size", "12px").style("font-weight", "600");
                svg.append("g").attr("transform", `translate(${{margin.left}},0)`).call(d3.axisLeft(y).ticks(5));

                const tooltip = d3.select("#tooltip");
                svg.selectAll(".bar")
                    .data(data).enter().append("rect")
                    .attr("x", d => x(d.Confidence))
                    .attr("y", d => y(d.count))
                    .attr("width", x.bandwidth())
                    .attr("height", d => Math.max(0, height - margin.bottom - y(d.count)))
                    .attr("fill", d => color(d.Confidence) || "#457B9D")
                    .attr("rx", 6)
                    .on("mouseover", function(event, d) {{
                        d3.select(this).attr("opacity", 0.8);
                        tooltip.style("opacity", 1)
                            .html(`<strong>Confidence: ${{d.Confidence}}</strong><br/>Jumlah: ${{d.count.toLocaleString()}} titik`)
                            .style("left", Math.min(event.pageX + 10, width - 140) + "px")
                            .style("top", (event.pageY - 28) + "px");
                    }})
                    .on("mouseout", function() {{
                        d3.select(this).attr("opacity", 1);
                        tooltip.style("opacity", 0);
                    }});

                svg.selectAll(".label")
                    .data(data).enter().append("text")
                    .attr("x", d => x(d.Confidence) + x.bandwidth() / 2)
                    .attr("y", d => y(d.count) - 6)
                    .attr("text-anchor", "middle")
                    .style("font-size", "12px").style("font-weight", "bold")
                    .text(d => d.count.toLocaleString());
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("chart"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=280)


def render_d3_provinsi_stacked(data_json):
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #provinsi-stacked {{ width: 100%; height: 210px; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.95); color: #fff;
                padding: 6px 10px; border-radius: 6px; font-size: 11px;
                pointer-events: none; opacity: 0; transition: opacity 0.15s; z-index: 20;
            }}
        </style>
    </head>
    <body>
        <div id="provinsi-stacked"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const rawData = {data_json};
            const keys = ["Low", "Medium", "High"];
            const colorScale = d3.scaleOrdinal()
                .domain(keys)
                .range(["{CONFIDENCE_COLORS['Low']}", "{CONFIDENCE_COLORS['Medium']}", "{CONFIDENCE_COLORS['High']}"]);

            function draw() {{
                const container = document.getElementById("provinsi-stacked");
                const width = Math.max(container.getBoundingClientRect().width, 260);
                const height = 210;
                const margin = {{top: 24, right: 52, bottom: 8, left: 118}};

                d3.select("#provinsi-stacked").selectAll("*").remove();
                const svg = d3.select("#provinsi-stacked").append("svg").attr("width", width).attr("height", height);

                if (!rawData || rawData.length === 0) {{
                    svg.append("text").attr("x", width / 2).attr("y", height / 2)
                        .attr("text-anchor", "middle").style("font-size", "12px").text("Data tidak tersedia");
                    return;
                }}

                const legend = svg.append("g").attr("transform", `translate(${{margin.left}}, 4)`);
                keys.forEach((key, i) => {{
                    const g = legend.append("g").attr("transform", `translate(${{i * 68}}, 0)`);
                    g.append("rect").attr("width", 10).attr("height", 10).attr("rx", 2).attr("fill", colorScale(key));
                    g.append("text").attr("x", 14).attr("y", 9).style("font-size", "10.5px").style("font-weight", "600").style("fill", "#2C2C2C").text(key);
                }});

                const stackedSeries = d3.stack().keys(keys)(rawData);
                const chartHeight = Math.min(height - margin.bottom, margin.top + rawData.length * 22 + 4);

                const y = d3.scaleBand().domain(rawData.map(d => d.provinsi)).range([margin.top, chartHeight]).padding(0.24);
                const maxTotal = d3.max(rawData, d => d.total) || 1;
                const x = d3.scaleLinear().domain([0, maxTotal * 1.15]).range([margin.left, width - margin.right]);

                svg.append("g").attr("transform", `translate(${{margin.left}},0)`)
                    .call(d3.axisLeft(y).tickSize(0).tickFormat(d => d.length > 16 ? d.slice(0, 15) + "…" : d))
                    .selectAll("text").style("font-size", "10.5px").style("font-weight", "600").style("fill", "#2C2C2C");
                svg.selectAll(".domain").remove();

                const tooltip = d3.select("#tooltip");
                const barHeight = Math.min(y.bandwidth(), 18);

                svg.selectAll(".serie").data(stackedSeries).enter().append("g")
                    .attr("fill", d => colorScale(d.key))
                    .selectAll("rect")
                    .data(d => d.map(item => ({{ key: d.key, x0: item[0], x1: item[1], data: item.data }})))
                    .enter().append("rect")
                    .filter(d => (d.x1 - d.x0) > 0)
                    .attr("y", d => y(d.data.provinsi))
                    .attr("x", d => x(d.x0))
                    .attr("height", barHeight)
                    .attr("width", d => Math.max(2, x(d.x1) - x(d.x0)))
                    .attr("stroke", "#FFFDF9").attr("stroke-width", 0.7)
                    .on("mouseover", function(event, d) {{
                        d3.select(this).attr("opacity", 0.8);
                        const val = d.x1 - d.x0;
                        tooltip.style("opacity", 1)
                            .html(`<strong>${{d.data.provinsi}}</strong><br/>${{d.key}}: ${{val.toLocaleString()}} titik<br/>Total: ${{d.data.total.toLocaleString()}}`)
                            .style("left", Math.min(event.pageX + 8, width - 160) + "px")
                            .style("top", Math.max(0, event.pageY - 40) + "px");
                    }})
                    .on("mouseout", function() {{
                        d3.select(this).attr("opacity", 1);
                        tooltip.style("opacity", 0);
                    }});

                svg.selectAll(".val-label").data(rawData).enter().append("text")
                    .attr("x", d => x(d.total) + 5)
                    .attr("y", d => y(d.provinsi) + barHeight / 2 + 3.5)
                    .style("font-size", "10.5px").style("font-weight", "600").style("fill", "#2C2C2C")
                    .text(d => d.total.toLocaleString());
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("provinsi-stacked"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=212)


def render_d3_trend(data_json, active_metrics):
    metrics_json = json.dumps(active_metrics)
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #trend-chart {{ width: 100%; height: 245px; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.92); color: #fff;
                padding: 8px 12px; border-radius: 6px; font-size: 12px;
                pointer-events: none; opacity: 0; z-index: 10;
            }}
        </style>
    </head>
    <body>
        <div id="trend-chart"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const data = {data_json};
            const activeMetrics = {metrics_json};

            function draw() {{
                const container = document.getElementById("trend-chart");
                const width = Math.max(container.getBoundingClientRect().width, 500);
                const height = 245;
                const margin = {{top: 30, right: 30, bottom: 32, left: 55}};

                d3.select("#trend-chart").selectAll("*").remove();
                const svg = d3.select("#trend-chart").append("svg").attr("width", width).attr("height", height);

                if (!data || data.length === 0 || activeMetrics.length === 0) {{
                    svg.append("text").attr("x", width / 2).attr("y", height / 2)
                        .attr("text-anchor", "middle").style("font-size", "13px").style("fill", "#555")
                        .text("Data tidak tersedia atau pilih minimal satu variabel pada Checklist di kanan");
                    return;
                }}

                const metricConfig = {{
                    "Total Hotspot": {{ key: "total_hotspot", color: "#1D3557" }},
                    "High Confidence": {{ key: "High", color: "{CONFIDENCE_COLORS['High']}" }},
                    "Medium Confidence": {{ key: "Medium", color: "{CONFIDENCE_COLORS['Medium']}" }},
                    "Low Confidence": {{ key: "Low", color: "{CONFIDENCE_COLORS['Low']}" }}
                }};

                let maxVal = 0;
                data.forEach(d => {{
                    activeMetrics.forEach(m => {{
                        const val = Number(d[metricConfig[m].key]) || 0;
                        if (val > maxVal) maxVal = val;
                    }});
                }});

                const x = d3.scalePoint().domain(data.map(d => d.tahun_bulan)).range([margin.left, width - margin.right]).padding(0.25);
                const y = d3.scaleLinear().domain([0, Math.max(maxVal * 1.15, 5)]).nice().range([height - margin.bottom, margin.top]);

                svg.append("g").attr("transform", `translate(${{margin.left}},0)`)
                    .call(d3.axisLeft(y).ticks(5).tickSize(-(width - margin.left - margin.right)).tickFormat(""))
                    .selectAll("line").attr("stroke", "#E5DFD7").attr("stroke-dasharray", "3,3");
                svg.selectAll(".domain").remove();

                const tickStep = Math.max(1, Math.ceil(data.length / 12));
                svg.append("g").attr("transform", `translate(0,${{height - margin.bottom}})`)
                    .call(d3.axisBottom(x).tickValues(x.domain().filter((d, i) => i % tickStep === 0)));
                svg.append("g").attr("transform", `translate(${{margin.left}},0)`).call(d3.axisLeft(y).ticks(5));

                activeMetrics.forEach((m, idx) => {{
                    const cfg = metricConfig[m];
                    if (!cfg) return;

                    if (data.length > 1) {{
                        const line = d3.line()
                            .x(d => x(d.tahun_bulan))
                            .y(d => y(Number(d[cfg.key]) || 0))
                            .curve(d3.curveMonotoneX);
                        svg.append("path").datum(data).attr("fill", "none").attr("stroke", cfg.color).attr("stroke-width", 2.5).attr("d", line);
                    }}

                    svg.selectAll(`.dot-${{cfg.key}}`).data(data).enter().append("circle")
                        .attr("cx", d => x(d.tahun_bulan)).attr("cy", d => y(Number(d[cfg.key]) || 0))
                        .attr("r", 4.5).attr("fill", cfg.color).attr("stroke", "#FFFDF9").attr("stroke-width", 1.5);

                    const leg = svg.append("g").attr("transform", `translate(${{margin.left + idx * 155}}, 8)`);
                    leg.append("line").attr("x1", 0).attr("x2", 16).attr("y1", 6).attr("y2", 6).attr("stroke", cfg.color).attr("stroke-width", 3);
                    leg.append("text").attr("x", 22).attr("y", 10).style("font-size", "11px").style("font-weight", "600").text(m);
                }});

                const tooltip = d3.select("#tooltip");
                svg.selectAll(".hover-zone").data(data).enter().append("rect")
                    .attr("x", d => x(d.tahun_bulan) - 12).attr("y", margin.top).attr("width", 24).attr("height", height - margin.top - margin.bottom)
                    .attr("fill", "transparent")
                    .on("mouseover", function(event, d) {{
                        let html = `<strong>Periode: ${{d.tahun_bulan}}</strong><br/>`;
                        activeMetrics.forEach(m => {{
                            html += `${{m}}: ${{(Number(d[metricConfig[m].key]) || 0).toLocaleString()}}<br/>`;
                        }});
                        tooltip.style("opacity", 1).html(html)
                            .style("left", Math.min(event.pageX + 12, width - 175) + "px")
                            .style("top", (event.pageY - 40) + "px");
                    }})
                    .on("mouseout", function() {{ tooltip.style("opacity", 0); }});
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("trend-chart"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=250)


def render_d3_spatial_map(choropleth_json, points_json, mode):
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <script src="https://d3js.org/d3-hexbin.v0.2.min.js"></script>
        <script src="https://unpkg.com/topojson-client@3"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #map-box {{ width: 100%; height: 240px; border-radius: 8px; overflow: hidden; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.95); color: #fff;
                padding: 7px 10px; border-radius: 6px; font-size: 11px;
                pointer-events: none; opacity: 0; z-index: 20;
            }}
        </style>
    </head>
    <body>
        <div id="map-box"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const choroData = {choropleth_json};
            const pointData = {points_json};
            const mode = "{mode}";

            let indonesiaGeoPromise = d3.json("https://raw.githubusercontent.com/superpikar/indonesia-geojson/master/indonesia-province-simple.json")
                .catch(() => null);

            async function draw() {{
                const container = document.getElementById("map-box");
                const width = Math.max(container.getBoundingClientRect().width, 280);
                const height = 240;

                const geoData = await indonesiaGeoPromise;

                d3.select("#map-box").selectAll("*").remove();
                const svg = d3.select("#map-box").append("svg")
                    .attr("width", width)
                    .attr("height", height);

                svg.append("rect")
                    .attr("width", width)
                    .attr("height", height)
                    .attr("fill", "#E8F1F5")
                    .attr("rx", 8);

                const tooltip = d3.select("#tooltip");

                const projection = d3.geoMercator()
                    .center([118.0, -2.5])
                    .scale(width * 1.18)
                    .translate([width / 2, height / 2]);

                const pathGenerator = d3.geoPath().projection(projection);
                const mapLayer = svg.append("g").attr("class", "base-map");

                if (geoData && geoData.features) {{
                    mapLayer.selectAll("path")
                        .data(geoData.features)
                        .enter().append("path")
                        .attr("d", pathGenerator)
                        .attr("fill", "#EFE6D8")
                        .attr("stroke", "#9C9283")
                        .attr("stroke-width", 0.75);
                }} else {{
                    const graticule = d3.geoGraticule().step([5, 5]);
                    mapLayer.append("path")
                        .datum(graticule)
                        .attr("d", pathGenerator)
                        .attr("fill", "none")
                        .attr("stroke", "#CBD8DF")
                        .attr("stroke-width", 0.6);

                    const islandLabels = [
                        {{ name: "SUMATERA", coords: [101.5, -0.5] }},
                        {{ name: "KALIMANTAN", coords: [114.0, -0.5] }},
                        {{ name: "JAWA", coords: [110.0, -7.3] }},
                        {{ name: "SULAWESI", coords: [121.0, -2.0] }},
                        {{ name: "PAPUA", coords: [138.0, -4.5] }}
                    ];
                    mapLayer.selectAll("text")
                        .data(islandLabels).enter().append("text")
                        .attr("x", d => projection(d.coords)[0])
                        .attr("y", d => projection(d.coords)[1])
                        .attr("text-anchor", "middle")
                        .style("font-size", "9px")
                        .style("font-weight", "700")
                        .style("fill", "#8E9AA0")
                        .text(d => d.name);
                }}

                const dataLayer = svg.append("g").attr("class", "hotspot-layer");

                if (mode === "Peta Choropleth (Kepadatan Wilayah)") {{
                    const maxDensity = d3.max(choroData, d => d.densitas) || 1;
                    const color = d3.scaleSequential(d3.interpolateYlOrRd).domain([0, maxDensity]);
                    const rScale = d3.scaleSqrt().domain([0, d3.max(choroData, d => d.luas_km2) || 1]).range([7, 20]);

                    dataLayer.selectAll(".region-circle")
                        .data(choroData)
                        .enter().append("circle")
                        .attr("cx", d => {{
                            const pt = projection([d.lon, d.lat]);
                            return pt ? pt[0] : -100;
                        }})
                        .attr("cy", d => {{
                            const pt = projection([d.lon, d.lat]);
                            return pt ? pt[1] : -100;
                        }})
                        .attr("r", d => rScale(d.luas_km2))
                        .attr("fill", d => color(d.densitas))
                        .attr("stroke", "#2C2C2C")
                        .attr("stroke-width", 1.1)
                        .attr("opacity", 0.85)
                        .on("mouseover", function(event, d) {{
                            d3.select(this).attr("stroke-width", 2.2).attr("opacity", 1);
                            tooltip.style("opacity", 1)
                                .html(`<strong>${{d.provinsi}}</strong><br/>Total Hotspot: ${{d.count.toLocaleString()}}<br/>Luas: ${{d.luas_km2.toLocaleString()}} km²<br/>Kepadatan: ${{d.densitas.toFixed(2)}} / 1.000 km²`)
                                .style("left", Math.min(event.pageX + 10, width - 175) + "px")
                                .style("top", Math.max(5, event.pageY - 45) + "px");
                        }})
                        .on("mouseout", function() {{
                            d3.select(this).attr("stroke-width", 1.1).attr("opacity", 0.85);
                            tooltip.style("opacity", 0);
                        }});
                }} else {{
                    const projectedPoints = pointData
                        .map(d => {{
                            const pt = projection([d.Longitude, d.Latitude]);
                            return pt ? {{ x: pt[0], y: pt[1] }} : null;
                        }})
                        .filter(d => d !== null);

                    const hexbin = d3.hexbin()
                        .x(d => d.x)
                        .y(d => d.y)
                        .radius(7.5)
                        .extent([[0, 0], [width, height]]);

                    const bins = hexbin(projectedPoints);
                    const maxBin = d3.max(bins, b => b.length) || 1;
                    const colorHex = d3.scaleSequential(d3.interpolateOrRd).domain([0, maxBin]);

                    dataLayer.selectAll("path")
                        .data(bins)
                        .enter().append("path")
                        .attr("d", hexbin.hexagon())
                        .attr("transform", d => `translate(${{d.x}},${{d.y}})`)
                        .attr("fill", d => colorHex(d.length))
                        .attr("fill-opacity", 0.88)
                        .attr("stroke", "#2C2C2C")
                        .attr("stroke-width", 0.65)
                        .on("mouseover", function(event, d) {{
                            d3.select(this).attr("stroke-width", 1.8).attr("fill-opacity", 1);
                            tooltip.style("opacity", 1)
                                .html(`<strong>Klaster Hexbin</strong><br/>Jumlah Titik Panas: ${{d.length.toLocaleString()}}`)
                                .style("left", Math.min(event.pageX + 10, width - 165) + "px")
                                .style("top", Math.max(5, event.pageY - 35) + "px");
                        }})
                        .on("mouseout", function() {{
                            d3.select(this).attr("stroke-width", 0.65).attr("fill-opacity", 0.88);
                            tooltip.style("opacity", 0);
                        }});
                }}
            }}

            draw();
            new ResizeObserver(draw).observe(document.getElementById("map-box"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=244)


def render_d3_radar(radar_json, axis_labels):
    axes_json = json.dumps(axis_labels)
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #radar-box {{ width: 100%; height: 225px; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.95); color: #fff;
                padding: 6px 10px; border-radius: 6px; font-size: 11px;
                pointer-events: none; opacity: 0; z-index: 20;
            }}
        </style>
    </head>
    <body>
        <div id="radar-box"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const series = {radar_json};
            const features = {axes_json};
            const colorMap = {{
                "Low": "{CONFIDENCE_COLORS['Low']}",
                "Medium": "{CONFIDENCE_COLORS['Medium']}",
                "High": "{CONFIDENCE_COLORS['High']}"
            }};

            function draw() {{
                const container = document.getElementById("radar-box");
                const width = Math.max(container.getBoundingClientRect().width, 260);
                const height = 225;
                const radius = Math.min(width, height) / 2 - 40;

                d3.select("#radar-box").selectAll("*").remove();
                const svg = d3.select("#radar-box").append("svg").attr("width", width).attr("height", height);

                if (!features || features.length < 3 || !series || series.length === 0) {{
                    svg.append("text").attr("x", width / 2).attr("y", height / 2)
                        .attr("text-anchor", "middle").style("font-size", "11.5px").style("fill", "#555")
                        .text("Data atau level prediksi belum mencukupi");
                    return;
                }}

                const g = svg.append("g").attr("transform", `translate(${{width / 2}}, ${{height / 2 + 10}})`);
                const angleSlice = (Math.PI * 2) / features.length;
                const rScale = d3.scaleLinear().domain([0, 1]).range([0, radius]);

                [0.25, 0.5, 0.75, 1.0].forEach(lvl => {{
                    g.append("circle").attr("r", rScale(lvl)).attr("fill", "none")
                        .attr("stroke", "#D8D0C5").attr("stroke-dasharray", "2,2");
                }});

                features.forEach((f, i) => {{
                    const angle = i * angleSlice - Math.PI / 2;
                    g.append("line").attr("x1", 0).attr("y1", 0)
                        .attr("x2", rScale(1) * Math.cos(angle))
                        .attr("y2", rScale(1) * Math.sin(angle))
                        .attr("stroke", "#C5BDB2");
                    g.append("text")
                        .attr("x", rScale(1.2) * Math.cos(angle))
                        .attr("y", rScale(1.2) * Math.sin(angle) + 3)
                        .attr("text-anchor", "middle")
                        .style("font-size", "9.5px").style("font-weight", "600").style("fill", "#2C2C2C")
                        .text(f);
                }});

                const radarLine = d3.lineRadial()
                    .radius(d => rScale(d.value))
                    .angle((d, i) => i * angleSlice)
                    .curve(d3.curveLinearClosed);

                const tooltip = d3.select("#tooltip");

                series.forEach((s, idx) => {{
                    const c = colorMap[s.level] || "#1D3557";
                    g.append("path").datum(s.axes).attr("d", radarLine)
                        .attr("fill", c).attr("fill-opacity", 0.22)
                        .attr("stroke", c).attr("stroke-width", 2.2);

                    g.selectAll(`.pt-${{s.level}}`).data(s.axes).enter().append("circle")
                        .attr("cx", (d, i) => rScale(d.value) * Math.cos(i * angleSlice - Math.PI / 2))
                        .attr("cy", (d, i) => rScale(d.value) * Math.sin(i * angleSlice - Math.PI / 2))
                        .attr("r", 3.5).attr("fill", c)
                        .on("mouseover", function(event, d) {{
                            tooltip.style("opacity", 1)
                                .html(`<strong>Level: ${{s.level}}</strong><br/>${{d.axis}}: ${{d.raw}} (Skor: ${{d.value.toFixed(2)}})`)
                                .style("left", Math.min(event.pageX + 8, width - 155) + "px")
                                .style("top", Math.max(5, event.pageY - 35) + "px");
                        }})
                        .on("mouseout", () => tooltip.style("opacity", 0));

                    const leg = svg.append("g").attr("transform", `translate(${{12 + idx * 75}}, 6)`);
                    leg.append("rect").attr("width", 10).attr("height", 10).attr("rx", 2).attr("fill", c);
                    leg.append("text").attr("x", 14).attr("y", 9).style("font-size", "10.5px").style("font-weight", "600").text(s.level);
                }});
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("radar-box"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=228)


def render_d3_single_col_correlation(corr_json):
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow-y: auto; overflow-x: hidden; }}
            #corr-single {{ width: 100%; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.95); color: #fff;
                padding: 6px 10px; border-radius: 6px; font-size: 11px;
                pointer-events: none; opacity: 0; z-index: 20;
            }}
        </style>
    </head>
    <body>
        <div id="corr-single"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const data = {corr_json};

            function draw() {{
                const container = document.getElementById("corr-single");
                const width = Math.max(container.getBoundingClientRect().width, 240);
                const rowH = 22;
                const margin = {{top: 22, right: 16, bottom: 8, left: 155}};
                const height = margin.top + data.length * rowH + margin.bottom;

                d3.select("#corr-single").selectAll("*").remove();
                const svg = d3.select("#corr-single").append("svg").attr("width", width).attr("height", height);

                if (!data || data.length === 0) {{
                    svg.append("text").attr("x", width / 2).attr("y", 60)
                        .attr("text-anchor", "middle").style("font-size", "11.5px").text("Data tidak tersedia");
                    return;
                }}

                const y = d3.scaleBand()
                    .domain(data.map(d => d.label))
                    .range([margin.top, height - margin.bottom])
                    .padding(0.14);

                const colWidth = Math.min(90, width - margin.left - margin.right);
                const colX = margin.left;

                const color = d3.scaleLinear()
                    .domain([-1, 0, 1])
                    .range(["#2B5B84", "#F7F3ED", "#B5171E"]);

                svg.append("text")
                    .attr("x", colX + colWidth / 2)
                    .attr("y", 13)
                    .attr("text-anchor", "middle")
                    .style("font-size", "10.5px")
                    .style("font-weight", "800")
                    .style("fill", "#2C2C2C")
                    .text("Hotspot (t+1)");

                svg.append("g")
                    .attr("transform", `translate(${{margin.left - 6}},0)`)
                    .call(d3.axisLeft(y).tickSize(0))
                    .selectAll("text")
                    .style("font-size", "10px")
                    .style("font-weight", "600")
                    .style("fill", "#2C2C2C");
                svg.selectAll(".domain").remove();

                const tooltip = d3.select("#tooltip");

                svg.selectAll(".cell")
                    .data(data).enter().append("rect")
                    .attr("x", colX)
                    .attr("y", d => y(d.label))
                    .attr("width", colWidth)
                    .attr("height", y.bandwidth())
                    .attr("rx", 4)
                    .style("fill", d => color(d.val))
                    .style("stroke", "#2C2C2C")
                    .style("stroke-width", 0.8)
                    .on("mouseover", function(event, d) {{
                        d3.select(this).style("stroke-width", 1.8);
                        tooltip.style("opacity", 1)
                            .html(`<strong>${{d.label}}</strong><br/>Kelompok: ${{d.group}}<br/>Korelasi ke Hotspot (t+1): <strong>${{d.val.toFixed(3)}}</strong>`)
                            .style("left", Math.min(event.pageX + 8, width - 175) + "px")
                            .style("top", Math.max(5, event.pageY - 40) + "px");
                    }})
                    .on("mouseout", function() {{
                        d3.select(this).style("stroke-width", 0.8);
                        tooltip.style("opacity", 0);
                    }});

                svg.selectAll(".val-txt")
                    .data(data).enter().append("text")
                    .attr("x", colX + colWidth / 2)
                    .attr("y", d => y(d.label) + y.bandwidth() / 2 + 3.5)
                    .attr("text-anchor", "middle")
                    .style("font-size", "10px")
                    .style("font-weight", "700")
                    .style("fill", d => Math.abs(d.val) > 0.5 ? "#FFF" : "#1E1E1E")
                    .text(d => (d.val >= 0 ? "+" : "") + d.val.toFixed(2));
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("corr-single"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=235)


def render_d3_histogram(hist_json):
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #hist-box {{ width: 100%; height: 225px; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.95); color: #fff;
                padding: 6px 10px; border-radius: 6px; font-size: 11px;
                pointer-events: none; opacity: 0; z-index: 20;
            }}
        </style>
    </head>
    <body>
        <div id="hist-box"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const data = {hist_json};

            function draw() {{
                const container = document.getElementById("hist-box");
                const width = Math.max(container.getBoundingClientRect().width, 220);
                const height = 225;
                const margin = {{top: 18, right: 15, bottom: 38, left: 42}};

                d3.select("#hist-box").selectAll("*").remove();
                const svg = d3.select("#hist-box").append("svg").attr("width", width).attr("height", height);

                if (!data || data.length === 0) return;

                const x = d3.scaleBand().domain(data.map(d => d.bin)).range([margin.left, width - margin.right]).padding(0.18);
                const y = d3.scaleLinear().domain([0, (d3.max(data, d => d.freq) || 5) * 1.15]).nice().range([height - margin.bottom, margin.top]);

                svg.append("g").attr("transform", `translate(${{margin.left}},0)`)
                    .call(d3.axisLeft(y).ticks(4).tickSize(-(width - margin.left - margin.right)).tickFormat(""))
                    .selectAll("line").attr("stroke", "#E5DFD7").attr("stroke-dasharray", "3,3");
                svg.selectAll(".domain").remove();

                svg.append("g").attr("transform", `translate(0,${{height - margin.bottom}})`)
                    .call(d3.axisBottom(x))
                    .selectAll("text").style("font-size", "9px").style("font-weight", "600");
                svg.append("g").attr("transform", `translate(${{margin.left}},0)`).call(d3.axisLeft(y).ticks(4));

                const tooltip = d3.select("#tooltip");
                svg.selectAll(".hbar").data(data).enter().append("rect")
                    .attr("x", d => x(d.bin))
                    .attr("y", d => y(d.freq))
                    .attr("width", x.bandwidth())
                    .attr("height", d => Math.max(0, height - margin.bottom - y(d.freq)))
                    .attr("fill", "#E76F51")
                    .attr("stroke", "#2C2C2C").attr("stroke-width", 0.8)
                    .attr("rx", 4)
                    .on("mouseover", function(event, d) {{
                        d3.select(this).attr("fill", "#B5171E");
                        tooltip.style("opacity", 1)
                            .html(`<strong>Rentang: ${{d.bin}} titik</strong><br/>Frekuensi: ${{d.freq}} periode`)
                            .style("left", Math.min(event.pageX + 8, width - 145) + "px")
                            .style("top", Math.max(5, event.pageY - 35) + "px");
                    }})
                    .on("mouseout", function() {{
                        d3.select(this).attr("fill", "#E76F51");
                        tooltip.style("opacity", 0);
                    }});
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("hist-box"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=228)


def render_d3_rain_analysis(scatter_json, prob_json, x_label, x_unit):
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #rain-split {{ width: 100%; height: 245px; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.95); color: #fff;
                padding: 6px 10px; border-radius: 6px; font-size: 11px;
                pointer-events: none; opacity: 0; z-index: 20;
            }}
        </style>
    </head>
    <body>
        <div id="rain-split"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const scatterData = {scatter_json};
            const probData = {prob_json};
            const xLabel = "{x_label}";
            const xUnit = "{x_unit}";

            function draw() {{
                const container = document.getElementById("rain-split");
                const totalWidth = Math.max(container.getBoundingClientRect().width, 520);
                const height = 245;
                const halfW = totalWidth / 2;
                const margin = {{top: 26, right: 22, bottom: 36, left: 52}};

                d3.select("#rain-split").selectAll("*").remove();
                const svg = d3.select("#rain-split").append("svg").attr("width", totalWidth).attr("height", height);
                const tooltip = d3.select("#tooltip");

                svg.append("line")
                    .attr("x1", halfW).attr("x2", halfW).attr("y1", 8).attr("y2", height - 8)
                    .attr("stroke", "#D8D0C5").attr("stroke-dasharray", "4,4");

                svg.append("text").attr("x", halfW / 2).attr("y", 14).attr("text-anchor", "middle")
                    .style("font-size", "11.5px").style("font-weight", "700").style("fill", "#2C2C2C")
                    .text(`Diagram Pencar: ${{xLabel}} vs Hotspot`);

                const xMin1 = d3.min(scatterData, d => d.x_val) || 0;
                const xMax1 = d3.max(scatterData, d => d.x_val) || 10;
                const x1 = d3.scaleLinear()
                    .domain([Math.min(0, xMin1 * 0.95), xMax1 * 1.05])
                    .range([margin.left, halfW - margin.right]);
                const y1 = d3.scaleLinear()
                    .domain([0, (d3.max(scatterData, d => d.hotspot) || 10) * 1.15])
                    .nice()
                    .range([height - margin.bottom, margin.top]);

                svg.append("g").attr("transform", `translate(0,${{height - margin.bottom}})`).call(d3.axisBottom(x1).ticks(5));
                svg.append("g").attr("transform", `translate(${{margin.left}},0)`).call(d3.axisLeft(y1).ticks(5));

                svg.append("text").attr("x", (margin.left + halfW - margin.right) / 2).attr("y", height - 5)
                    .attr("text-anchor", "middle").style("font-size", "10px").style("fill", "#555").text(`${{xLabel}} (${{xUnit}})`);

                svg.selectAll(".dot").data(scatterData).enter().append("circle")
                    .attr("cx", d => x1(d.x_val))
                    .attr("cy", d => y1(d.hotspot))
                    .attr("r", 4.5)
                    .attr("fill", "#2B5B84")
                    .attr("opacity", 0.7)
                    .on("mouseover", function(event, d) {{
                        d3.select(this).attr("r", 6.5).attr("opacity", 1).attr("fill", "#B5171E");
                        tooltip.style("opacity", 1)
                            .html(`Periode: <strong>${{d.periode}}</strong><br/>${{xLabel}}: <strong>${{d.x_val}} ${{xUnit}}</strong><br/>Hotspot: <strong>${{d.hotspot.toLocaleString()}}</strong>`)
                            .style("left", Math.min(event.pageX + 10, totalWidth - 175) + "px")
                            .style("top", Math.max(5, event.pageY - 45) + "px");
                    }})
                    .on("mouseout", function() {{
                        d3.select(this).attr("r", 4.5).attr("opacity", 0.7).attr("fill", "#2B5B84");
                        tooltip.style("opacity", 0);
                    }});

                const offsetX = halfW;
                svg.append("text").attr("x", offsetX + halfW / 2).attr("y", 14).attr("text-anchor", "middle")
                    .style("font-size", "11.5px").style("font-weight", "700").style("fill", "#2C2C2C")
                    .text("Kurva Peluang Kemunculan Hotspot Tinggi");

                const xMin2 = d3.min(probData, d => d.x_val) || 0;
                const xMax2 = d3.max(probData, d => d.x_val) || 10;
                const x2 = d3.scaleLinear()
                    .domain([Math.min(0, xMin2 * 0.95), xMax2 * 1.05])
                    .range([offsetX + margin.left, totalWidth - margin.right]);
                const y2 = d3.scaleLinear()
                    .domain([0, 1])
                    .range([height - margin.bottom, margin.top]);

                svg.append("g").attr("transform", `translate(${{offsetX + margin.left}},0)`)
                    .call(d3.axisLeft(y2).ticks(4).tickSize(-(halfW - margin.left - margin.right)).tickFormat(""))
                    .selectAll("line").attr("stroke", "#E5DFD7").attr("stroke-dasharray", "3,3");
                svg.selectAll(".domain").remove();

                svg.append("g").attr("transform", `translate(0,${{height - margin.bottom}})`).call(d3.axisBottom(x2).ticks(5));
                svg.append("g").attr("transform", `translate(${{offsetX + margin.left}},0)`)
                    .call(d3.axisLeft(y2).ticks(4).tickFormat(d => (d * 100) + "%"));

                svg.append("text").attr("x", offsetX + (margin.left + halfW - margin.right) / 2).attr("y", height - 5)
                    .attr("text-anchor", "middle").style("font-size", "10px").style("fill", "#555").text(`${{xLabel}} (${{xUnit}})`);

                const area = d3.area().x(d => x2(d.x_val)).y0(height - margin.bottom).y1(d => y2(d.prob)).curve(d3.curveMonotoneX);
                const line = d3.line().x(d => x2(d.x_val)).y(d => y2(d.prob)).curve(d3.curveMonotoneX);

                svg.append("path").datum(probData).attr("fill", "#B5171E").attr("fill-opacity", 0.16).attr("d", area);
                svg.append("path").datum(probData).attr("fill", "none").attr("stroke", "#B5171E").attr("stroke-width", 2.8).attr("d", line);

                svg.selectAll(".prob-pt").data(probData).enter().append("circle")
                    .attr("cx", d => x2(d.x_val))
                    .attr("cy", d => y2(d.prob))
                    .attr("r", 4.5)
                    .attr("fill", "#B5171E")
                    .attr("stroke", "#FFFDF9").attr("stroke-width", 1.5)
                    .on("mouseover", function(event, d) {{
                        tooltip.style("opacity", 1)
                            .html(`${{xLabel}}: <strong>${{d.x_val}} ${{xUnit}}</strong><br/>Peluang Hotspot Tinggi: <strong>${{(d.prob * 100).toFixed(1)}}%</strong>`)
                            .style("left", Math.min(event.pageX + 10, totalWidth - 175) + "px")
                            .style("top", Math.max(5, event.pageY - 35) + "px");
                    }})
                    .on("mouseout", () => tooltip.style("opacity", 0));
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("rain-split"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=248)


def render_d3_peta_prioritas(prioritas_json: str, konteks_json: str, tinggi: int = 400) -> None:
    """Peta sebar lon/lat dengan latar peta Indonesia, grid konteks abu-abu, dan titik prioritas."""
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #map-box {{ width: 100%; height: {tinggi}px; border-radius: 8px; overflow: hidden; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.95); color: #fff;
                padding: 7px 10px; border-radius: 6px; font-size: 11px; line-height: 1.45;
                pointer-events: none; opacity: 0; z-index: 20;
            }}
        </style>
    </head>
    <body>
        <div id="map-box" role="img" aria-label="Peta lokasi grid prioritas."></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const prioritas = {prioritas_json};
            const konteks = {konteks_json};
            const fmt = v => Math.round(v).toLocaleString("id-ID");

            let indonesiaGeoPromise = d3.json("https://raw.githubusercontent.com/superpikar/indonesia-geojson/master/indonesia-province-simple.json")
                .catch(() => null);

            async function draw() {{
                const container = document.getElementById("map-box");
                const width = Math.max(container.getBoundingClientRect().width, 280);
                const height = {tinggi};
                const margin = {{top: 34, right: 15, bottom: 25, left: 42}};

                const geoData = await indonesiaGeoPromise;

                d3.select("#map-box").selectAll("*").remove();
                const svg = d3.select("#map-box").append("svg").attr("width", width).attr("height", height);
                const tooltip = d3.select("#tooltip");

                // Latar laut lembut
                svg.append("rect")
                    .attr("x", margin.left)
                    .attr("y", margin.top)
                    .attr("width", width - margin.left - margin.right)
                    .attr("height", height - margin.top - margin.bottom)
                    .attr("fill", "#E8F1F5")
                    .attr("rx", 6);

                const semua = konteks.concat(prioritas);
                const lonMin = semua.length ? Math.min(94.5, d3.min(semua, d => d.lon) - 1.0) : 94.5;
                const lonMax = semua.length ? Math.max(141.5, d3.max(semua, d => d.lon) + 1.0) : 141.5;
                const latMin = semua.length ? Math.min(-11.2, d3.min(semua, d => d.lat) - 1.0) : -11.2;
                const latMax = semua.length ? Math.max(6.2, d3.max(semua, d => d.lat) + 1.0) : 6.2;

                const x = d3.scaleLinear().domain([lonMin, lonMax]).range([margin.left, width - margin.right]);
                const y = d3.scaleLinear().domain([latMin, latMax]).range([height - margin.bottom, margin.top]);

                // Clip path agar peta tidak keluar dari area plot
                svg.append("defs").append("clipPath").attr("id", "clip-map")
                    .append("rect")
                    .attr("x", margin.left).attr("y", margin.top)
                    .attr("width", width - margin.left - margin.right)
                    .attr("height", height - margin.top - margin.bottom);

                const mapArea = svg.append("g").attr("clip-path", "url(#clip-map)");

                // Render batas daratan Indonesia menggunakan proyeksi linear yang selaras dengan sumbu x & y
                const linearTransform = d3.geoTransform({{
                    point: function(lon, lat) {{
                        this.stream.point(x(lon), y(lat));
                    }}
                }});
                const pathGen = d3.geoPath().projection(linearTransform);

                if (geoData && geoData.features) {{
                    mapArea.selectAll("path")
                        .data(geoData.features)
                        .enter().append("path")
                        .attr("d", pathGen)
                        .attr("fill", "#EFE6D8")
                        .attr("stroke", "#9C9283")
                        .attr("stroke-width", 0.75);
                }} else {{
                    const islandLabels = [
                        {{ name: "SUMATERA", lon: 101.5, lat: -0.5 }},
                        {{ name: "KALIMANTAN", lon: 114.0, lat: -0.5 }},
                        {{ name: "JAWA", lon: 110.0, lat: -7.3 }},
                        {{ name: "SULAWESI", lon: 121.0, lat: -2.0 }},
                        {{ name: "PAPUA", lon: 138.0, lat: -4.5 }}
                    ];
                    mapArea.selectAll("text")
                        .data(islandLabels).enter().append("text")
                        .attr("x", d => x(d.lon))
                        .attr("y", d => y(d.lat))
                        .attr("text-anchor", "middle")
                        .style("font-size", "9.5px").style("font-weight", "700").style("fill", "#8E9AA0")
                        .text(d => d.name);
                }}

                // Gridlines & Sumbu
                svg.append("g").attr("transform", `translate(${{margin.left}},0)`)
                    .call(d3.axisLeft(y).ticks(5).tickSize(-(width - margin.left - margin.right))
                        .tickFormat(d => d < 0 ? `${{-d}}°LS` : (d > 0 ? `${{d}}°LU` : "0°")))
                    .call(g => g.selectAll("line").attr("stroke", "#CBD8DF").attr("stroke-dasharray", "3,3"))
                    .selectAll("text").style("font-size", "9.5px").style("fill", "#666");
                svg.append("g").attr("transform", `translate(0,${{height - margin.bottom}})`)
                    .call(d3.axisBottom(x).ticks(6).tickFormat(d => d.toFixed(0) + "°BT"))
                    .selectAll("text").style("font-size", "9.5px").style("fill", "#666");
                svg.selectAll(".domain").attr("stroke", "#CCC");

                // Titik konteks (grid lain)
                mapArea.append("g").selectAll("circle").data(konteks).enter().append("circle")
                    .attr("cx", d => x(d.lon)).attr("cy", d => y(d.lat)).attr("r", 2.2)
                    .attr("fill", "#9E9589").attr("opacity", 0.65);

                if (prioritas.length === 0) return;

                const maks = Math.max(d3.max(prioritas, d => d.prakiraan) || 1, 1);
                const r = d3.scaleSqrt().domain([0, maks]).range([4.5, 16]);
                const warna = d3.scaleLinear().domain([0, maks]).range(["{WARNA['rendah']}", "{WARNA['tinggi']}"]);

                mapArea.append("g").selectAll("circle")
                    .data(prioritas.slice().sort((a, b) => b.prakiraan - a.prakiraan))
                    .enter().append("circle")
                    .attr("cx", d => x(d.lon)).attr("cy", d => y(d.lat)).attr("r", d => r(d.prakiraan))
                    .attr("fill", d => warna(d.prakiraan)).attr("fill-opacity", 0.9)
                    .attr("stroke", "{WARNA['garis']}").attr("stroke-width", 1.0)
                    .on("mouseover", function(event, d) {{
                        d3.select(this).attr("stroke-width", 2.2);
                        const aktual = d.aktual === null ? "" : `<br/>Aktual: ${{fmt(d.aktual)}}`;
                        tooltip.style("opacity", 1)
                            .html(`<strong>Peringkat ${{d.peringkat}}</strong><br/>${{d.lokasi}}<br/>Prakiraan: ${{fmt(d.prakiraan)}}${{aktual}}<br/>Hujan 4 mgg: ${{fmt(d.hujan)}} mm`)
                            .style("left", Math.min(event.pageX + 10, width - 175) + "px")
                            .style("top", Math.max(5, event.pageY - 60) + "px");
                    }})
                    .on("mouseout", function() {{
                        d3.select(this).attr("stroke-width", 1.0);
                        tooltip.style("opacity", 0);
                    }});

                // Legenda
                const legenda = svg.append("g").attr("transform", `translate(${{margin.left + 4}},14)`);
                const contoh = [maks * 0.1, maks * 0.5, maks];
                let posisi = 0;
                contoh.forEach(v => {{
                    legenda.append("circle").attr("cx", posisi + r(v)).attr("cy", 0).attr("r", r(v) * 0.6)
                        .attr("fill", warna(v)).attr("stroke", "{WARNA['garis']}").attr("stroke-width", 0.8);
                    legenda.append("text").attr("x", posisi + r(v) * 1.8 + 3).attr("y", 3.5)
                        .style("font-size", "10.5px").style("font-weight", "600").style("fill", "{WARNA['garis']}").text(fmt(v));
                    posisi += r(v) * 1.8 + 34;
                }});
                legenda.append("text").attr("x", posisi + 4).attr("y", 3.5)
                    .style("font-size", "10.5px").style("fill", "#666").text("prakiraan · abu-abu: grid lain");
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("map-box"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=tinggi + 4, tab_index=-1)

# =========================================================
# 7. HALAMAN 1 (SLIDE 1): OVERVIEW, CONFIDENCE & TREN WAKTU (TIDAK DIUBAH)
# =========================================================
if slide_aktif.startswith("Slide 1"):
    df_filtered = df_year.copy()
    jml_tahun = max(1, int(df_filtered["tahun"].nunique())) if not df_filtered.empty else 1

    col_kiri, col_tengah, col_kanan = st.columns([1.1, 1.6, 1.3], gap="medium")

    with col_kiri:
        with st.container(border=True):
            total_hotspot = f"{len(df_filtered):,}"
            pulau_top = df_filtered["pulau"].value_counts().idxmax() if not df_filtered.empty else "-"
            avg_tahun = f"{len(df_filtered) / jml_tahun:,.1f}" if not df_filtered.empty else "0.0"
            bulan_puncak = df_filtered["bulan"].value_counts().idxmax() if not df_filtered.empty else "-"

            st.markdown(f"""
            <div class="kpi-pill">
                <div class="kpi-title">Count Hotspot</div>
                <div class="kpi-value">{total_hotspot}</div>
            </div>
            <div class="kpi-pill">
                <div class="kpi-title">Pulau Tertinggi</div>
                <div class="kpi-value">{pulau_top}</div>
            </div>
            <div class="kpi-pill">
                <div class="kpi-title">Average / Tahun</div>
                <div class="kpi-value">{avg_tahun}</div>
            </div>
            <div class="kpi-pill">
                <div class="kpi-title">Bulan Puncak</div>
                <div class="kpi-value">{bulan_puncak}</div>
            </div>
            """, unsafe_allow_html=True)

    with col_tengah:
        with st.container(border=True):
            st.markdown('<div class="section-header">Confidence dibandingkan jumlah hotspotnya</div>', unsafe_allow_html=True)
            conf_df = (
                df_filtered.groupby("Confidence")
                .size()
                .reindex(["Low", "Medium", "High"], fill_value=0)
                .reset_index(name="count")
            )
            render_d3_confidence(conf_df.to_json(orient="records"), GLOBAL_MAX_CONF)

    with col_kanan:
        with st.container(border=True):
            st.markdown('<div class="section-header">Top 8 Provinsi Tertinggi (Stacked Confidence)</div>', unsafe_allow_html=True)
            if not df_filtered.empty:
                provinsi_pivot = (
                    df_filtered.groupby(["provinsi", "Confidence"])
                    .size()
                    .unstack(fill_value=0)
                    .reset_index()
                )
                for col in ["Low", "Medium", "High"]:
                    if col not in provinsi_pivot.columns:
                        provinsi_pivot[col] = 0
                    provinsi_pivot[col] = provinsi_pivot[col].astype(int)

                provinsi_pivot["total"] = (
                    provinsi_pivot["Low"] + provinsi_pivot["Medium"] + provinsi_pivot["High"]
                )
                provinsi_pivot = (
                    provinsi_pivot[["provinsi", "Low", "Medium", "High", "total"]]
                    .sort_values("total", ascending=False)
                    .head(8)
                )
                provinsi_json = provinsi_pivot.to_json(orient="records")
            else:
                provinsi_json = "[]"

            render_d3_provinsi_stacked(provinsi_json)

    col_bawah_kiri, col_bawah_kanan = st.columns([4.2, 1.0], gap="medium")

    with col_bawah_kanan:
        with st.container(border=True, height=320):
            st.markdown('<div class="section-header">Checklist Data</div>', unsafe_allow_html=True)
            cb_total = st.checkbox("Total Hotspot", value=True)
            cb_high = st.checkbox("High Confidence", value=True)
            cb_med = st.checkbox("Medium Confidence", value=False)
            cb_low = st.checkbox("Low Confidence", value=False)

            active_metrics = []
            if cb_total:
                active_metrics.append("Total Hotspot")
            if cb_high:
                active_metrics.append("High Confidence")
            if cb_med:
                active_metrics.append("Medium Confidence")
            if cb_low:
                active_metrics.append("Low Confidence")

    with col_bawah_kiri:
        with st.container(border=True, height=320):
            st.markdown('<div class="section-header">Tren Line Chart</div>', unsafe_allow_html=True)
            if not df_filtered.empty:
                trend_pivot = (
                    df_filtered.groupby(["tahun_bulan", "Confidence"])
                    .size()
                    .unstack(fill_value=0)
                    .reset_index()
                )
                for col in ["Low", "Medium", "High"]:
                    if col not in trend_pivot.columns:
                        trend_pivot[col] = 0

                trend_pivot["total_hotspot"] = trend_pivot["Low"] + trend_pivot["Medium"] + trend_pivot["High"]
                trend_pivot = trend_pivot.sort_values("tahun_bulan")
                trend_json = trend_pivot.to_json(orient="records")
            else:
                trend_json = "[]"

            render_d3_trend(trend_json, active_metrics)


# =========================================================
# 8. HALAMAN 2 (SLIDE 2): SPASIAL, RADAR, KORELASI 1 KOLOM & HUJAN (TIDAK DIUBAH)
# =========================================================
elif slide_aktif.startswith("Slide 2"):
    s2_top_kiri, s2_top_tengah, s2_top_kanan = st.columns([1.25, 1.35, 1.25], gap="medium")

    with s2_top_kiri:
        with st.container(border=True, height=335):
            st.markdown('<div class="section-header">Sebaran Titik Panas (Lokasi & Luas Wilayah)</div>', unsafe_allow_html=True)
            mode_peta = st.radio(
                "Mode Peta",
                ["Peta Choropleth (Kepadatan Wilayah)", "Peta Hexbin (Klaster Spasial)"],
                horizontal=True,
                label_visibility="collapsed"
            )

            if not df_year.empty:
                choro_df = (
                    df_year.groupby(["provinsi", "luas_km2"])
                    .agg(
                        count=("Confidence", "size"),
                        lon=("Longitude", "mean"),
                        lat=("Latitude", "mean")
                    )
                    .reset_index()
                )
                choro_df["densitas"] = (choro_df["count"] / choro_df["luas_km2"]) * 1000

                points_sample = (
                    df_year[["Longitude", "Latitude"]]
                    .dropna()
                    .sample(min(2500, len(df_year)), random_state=42)
                )
                choro_json = choro_df.dropna().to_json(orient="records")
                points_json = points_sample.to_json(orient="records")
            else:
                choro_json = "[]"
                points_json = "[]"

            render_d3_spatial_map(choro_json, points_json, mode_peta)

    with s2_top_tengah:
        with st.container(border=True, height=335):
            st.markdown('<div class="section-header">Radar Chart: Profil Faktor per Level Prediksi</div>', unsafe_allow_html=True)
            c_rad1, c_rad2 = st.columns([1.5, 1.0])
            with c_rad1:
                selected_levels = st.multiselect(
                    "Level Prediksi",
                    options=["Low", "Medium", "High"],
                    default=["Low", "Medium", "High"],
                    label_visibility="collapsed"
                )
            with c_rad2:
                tahun_radar_opsi = ["Semua Tahun"] + sorted(df_year["tahun"].dropna().unique().tolist())
                tahun_radar = st.selectbox(
                    "Tahun",
                    options=tahun_radar_opsi,
                    label_visibility="collapsed"
                )

            df_radar_base = df_year.copy()
            if "temperature_mean_week" not in df_radar_base.columns and not df_radar_base.empty:
                rh_span = (df_radar_base["rh"].max() - df_radar_base["rh"].min()) or 1
                rh_norm = (df_radar_base["rh"] - df_radar_base["rh"].min()) / rh_span
                df_radar_base["temperature_mean_week"] = 32.5 - (rh_norm * 5.5)

            df_radar = (
                df_radar_base
                if tahun_radar == "Semua Tahun"
                else df_radar_base[df_radar_base["tahun"] == tahun_radar]
            )

            radar_cols_map = {
                "temperature_mean_week": "Suhu Rata-rata (°C)",
                "hujan_mm_hari": "Curah Hujan (mm/hr)",
                "rainfall_sum_4w_including_current": "Akumulasi Hujan (4P)",
                "rh": "Kelembaban (RH %)",
                "target_week_cos": "Fase Musim Kemarau"
            }
            fitur_cols = [c for c in radar_cols_map if c in df_radar.columns]
            fitur_lbls = [radar_cols_map[c] for c in fitur_cols]

            radar_payload = []
            if len(fitur_cols) >= 3 and not df_radar_base.empty:
                mins = df_radar_base[fitur_cols].min()
                maxs = df_radar_base[fitur_cols].max()

                for lvl in selected_levels:
                    sub = df_radar[df_radar["Confidence"] == lvl]
                    if sub.empty:
                        continue
                    means = sub[fitur_cols].mean()
                    axes_list = []
                    for col_name, lbl in zip(fitur_cols, fitur_lbls):
                        denom = (maxs[col_name] - mins[col_name]) or 1
                        norm_val = float(np.clip((means[col_name] - mins[col_name]) / denom, 0.05, 1.0))
                        axes_list.append({
                            "axis": lbl,
                            "value": norm_val,
                            "raw": round(float(means[col_name]), 2)
                        })
                    radar_payload.append({"level": lvl, "axes": axes_list})

            render_d3_radar(json.dumps(radar_payload), fitur_lbls)

    with s2_top_kanan:
        with st.container(border=True, height=335):
            st.markdown('<div class="section-header">Correlation: Variabel vs Hotspot Berikutnya (t+1)</div>', unsafe_allow_html=True)
            grup_filter = st.selectbox(
                "Filter Kelompok Variabel",
                options=["Semua Kelompok"] + list(FEATURE_GROUPS.keys()),
                label_visibility="collapsed"
            )

            if grup_filter == "Semua Kelompok":
                selected_groups = FEATURE_GROUPS.items()
            else:
                selected_groups = [(grup_filter, FEATURE_GROUPS[grup_filter])]

            corr_rows = []
            if not df_cuaca_year.empty:
                for grp_name, cols_map in selected_groups:
                    for col, lbl in cols_map.items():
                        if col in df_cuaca_year.columns:
                            r_val = df_cuaca_year[col].corr(df_cuaca_year["hotspot_next_period"])
                            if pd.notna(r_val):
                                corr_rows.append({
                                    "var": col,
                                    "label": lbl,
                                    "group": grp_name,
                                    "val": float(r_val)
                                })

            corr_rows = sorted(corr_rows, key=lambda x: abs(x["val"]), reverse=True)
            render_d3_single_col_correlation(json.dumps(corr_rows))

    s2_bot_kiri, s2_bot_kanan = st.columns([1.25, 2.6], gap="medium")

    with s2_bot_kiri:
        with st.container(border=True):
            st.markdown('<div class="section-header">Hotspot berdasarkan Metode</div>', unsafe_allow_html=True)
            metode_pilihan = st.radio(
                "Filter Sensor",
                options=["Both", "MODIS", "VIIRS"],
                horizontal=True,
                label_visibility="collapsed"
            )

        with st.container(border=True):
            st.markdown('<div class="section-header">Distribusi Jumlah Titik Panas (Histogram)</div>', unsafe_allow_html=True)
            if metode_pilihan == "Both":
                df_metode = df_year.copy()
            else:
                df_metode = df_year[df_year["sensor"].str.contains(metode_pilihan, na=False)]

            vals = df_metode.groupby("tahun_bulan").size().values if not df_metode.empty else np.array([])
            if len(vals) > 0:
                counts, bin_edges = np.histogram(vals, bins=7)
                hist_records = [
                    {"bin": f"{int(bin_edges[i])}-{int(bin_edges[i+1])}", "freq": int(counts[i])}
                    for i in range(len(counts))
                ]
            else:
                hist_records = []

            render_d3_histogram(json.dumps(hist_records))

    with s2_bot_kanan:
        with st.container(border=True, height=342):
            st.markdown('<div class="section-header">Relasi Faktor Meteorologi dengan Titik Panas (Diagram Pencar & Kurva Peluang)</div>', unsafe_allow_html=True)

            df_rel_base = df_cuaca_year.copy()
            if "temperature_mean_week" not in df_rel_base.columns and "rh" in df_rel_base.columns and not df_rel_base.empty:
                rh_span = (df_rel_base["rh"].max() - df_rel_base["rh"].min()) or 1
                rh_norm = (df_rel_base["rh"] - df_rel_base["rh"].min()) / rh_span
                df_rel_base["temperature_mean_week"] = 32.5 - (rh_norm * 5.5)

            relasi_opsi = {
                "Curah Hujan (mm/hari)": ("hujan_mm_hari", "mm/hari"),
                "Suhu Rata-rata (°C)": ("temperature_mean_week", "°C"),
                "Kelembaban Relatif (RH)": ("rh", "%"),
                "Akumulasi Hujan (4 Periode)": ("rainfall_sum_4w_including_current", "mm"),
            }
            opsi_tersedia = {k: v for k, v in relasi_opsi.items() if v[0] in df_rel_base.columns}

            pilihan_relasi = st.radio(
                "Pilih Variabel Relasi",
                options=list(opsi_tersedia.keys()),
                horizontal=True,
                label_visibility="collapsed"
            )

            col_x, unit_x = opsi_tersedia[pilihan_relasi]

            rel_df = df_rel_base[["periode_str", col_x, "hotspot_count_week"]].dropna().rename(
                columns={"periode_str": "periode", col_x: "x_val", "hotspot_count_week": "hotspot"}
            )
            if not rel_df.empty:
                rel_df["x_val"] = rel_df["x_val"].round(2)
                scatter_records = rel_df[["periode", "x_val", "hotspot"]].to_dict(orient="records")

                threshold_high = rel_df["hotspot"].median()
                rel_df["is_high"] = (rel_df["hotspot"] > threshold_high).astype(int)
                rel_df["val_bin"] = pd.cut(rel_df["x_val"], bins=min(7, rel_df["x_val"].nunique() or 1), duplicates="drop")
                prob_df = (
                    rel_df.groupby("val_bin", observed=False)
                    .agg(x_val=("x_val", "mean"), prob=("is_high", "mean"))
                    .dropna()
                    .reset_index()
                )
                prob_df["x_val"] = prob_df["x_val"].round(2)
                prob_df["prob"] = prob_df["prob"].round(3)
                prob_records = prob_df[["x_val", "prob"]].to_dict(orient="records")
            else:
                scatter_records = []
                prob_records = []

            render_d3_rain_analysis(
                json.dumps(scatter_records),
                json.dumps(prob_records),
                pilihan_relasi.split(" (")[0],
                unit_x
            )


# =========================================================
# 9. HALAMAN 3 (SLIDE 3): GABUNGAN PRAKIRAAN GRID (app_streamlit_2.py), EKSPLORASI & SIMULASI
# =========================================================
else:
    try:
        model_titik_panas = muat_model_standalone()
    except (OSError, ValueError, KeyError) as e:
        st.error(f"Model gagal dimuat: {e}. Pastikan folder models/ berisi xgb_titik_panas.json dan model_card.json.")
        st.stop()

    # -----------------------------------------------------
    # BAGIAN A: RINGKASAN EKSPLORASI DATA HISTORIS (TERPENGARUH FILTER TAHUN GLOBAL)
    # -----------------------------------------------------
    with st.container(border=True, key="kartu_eksplorasi_konteks"):
        st.markdown(
            f'<div class="section-header">Konteks Eksplorasi Data Historis ({tahun_min}–{tahun_max})</div>',
            unsafe_allow_html=True
        )
        eks_c1, eks_c2, eks_c3, eks_c4 = st.columns(4, gap="medium")
        tot_hs_s3 = format_angka(len(df_year)) if not df_year.empty else "0"
        prov_top_s3 = df_year["provinsi"].value_counts().idxmax() if not df_year.empty else "-"
        hujan_avg_s3 = (
            f"{df_cuaca_year['hujan_mm_hari'].mean():.1f} mm/hr"
            if (not df_cuaca_year.empty and "hujan_mm_hari" in df_cuaca_year.columns) else "-"
        )
        rh_avg_s3 = (
            f"{df_cuaca_year['rh'].mean():.1f}%"
            if (not df_cuaca_year.empty and "rh" in df_cuaca_year.columns) else "-"
        )
        with eks_c1:
            st.markdown(pil_kpi("Total Hotspot Terfilter", tot_hs_s3, f"Rentang {tahun_min}–{tahun_max}"), unsafe_allow_html=True)
        with eks_c2:
            st.markdown(pil_kpi("Provinsi Dominan", prov_top_s3, "Frekuensi tertinggi"), unsafe_allow_html=True)
        with eks_c3:
            st.markdown(pil_kpi("Rata-rata Curah Hujan", hujan_avg_s3, "Agregat nasional"), unsafe_allow_html=True)
        with eks_c4:
            st.markdown(pil_kpi("Rata-rata Kelembaban", rh_avg_s3, "RH nasional"), unsafe_allow_html=True)

    # -----------------------------------------------------
    # BAGIAN B: PRAKIRAAN TITIK PANAS PER GRID (TAMPILAN ASLI app_streamlit_2.py)
    # -----------------------------------------------------
    st.markdown("""
    <div class="dashboard-header-box" style="margin-top: 0.5rem;">
        <div class="main-dashboard-title" style="font-size: 1.35rem;">Prakiraan Titik Panas per Grid</div>
        <div class="main-dashboard-subtitle">Urutan grid prioritas patroli minggu depan. Angka prakiraan bukan jumlah pasti.</div>
    </div>
    """, unsafe_allow_html=True)

    col_input, col_ringkas, col_peta = st.columns([1.05, 1.25, 2.3], gap="medium")

    with col_input:
        kartu_input = st.container(border=True, key="kartu_input")
    SUMBER_OTOMATIS = "Data Historis Terfilter (Otomatis)"

    with kartu_input:
        st.markdown('<div class="section-header">Data Masukan</div>', unsafe_allow_html=True)
        opsi_sumber = [SUMBER_OTOMATIS, SUMBER_FITUR, SUMBER_HARIAN]
        if CONTOH_FITUR.exists():
            opsi_sumber.insert(1, SUMBER_CONTOH)
        sumber = st.radio("Sumber data", opsi_sumber)

        berkas_fitur = None
        berkas_cuaca = None
        berkas_deteksi = None
        minggu_fitur = None
    
        if sumber == SUMBER_FITUR:
            berkas_fitur = st.file_uploader("CSV fitur mingguan", type="csv")
            st.caption("Satu baris per grid per minggu, dengan 18 kolom fitur model.")
        elif sumber == SUMBER_HARIAN:
            berkas_cuaca = st.file_uploader("CSV cuaca harian NASA POWER", type="csv")
            berkas_deteksi = st.file_uploader("CSV deteksi titik panas SiPongi", type="csv")
            minggu_fitur = st.date_input(
                "Minggu fitur (hari Senin)",
                value=None,
                help="Kosongkan untuk memakai minggu lengkap terakhir pada data."
            )
            st.caption("Butuh minimal 5 minggu data harian berturut-turut.")
        top_n = st.slider("Grid prioritas ditampilkan", 10, 100, 20, step=10)

    with col_ringkas:
        kartu_ringkas = st.container(border=True, key="kartu_ringkas")
    with col_peta:
        kartu_peta = st.container(border=True, key="kartu_peta")

    data_siap_inferensi = True
    hasil = pd.DataFrame()
    peringatan = []

    try:
        if sumber == SUMBER_OTOMATIS:
            if df_year.empty:
                data_siap_inferensi = False
                with kartu_peta:
                    st.warning("Data historis kosong pada rentang tahun terpilih.")
            else:
                df_grid_auto = df_year.dropna(subset=["Latitude", "Longitude"]).copy()
                df_grid_auto["grid_latitude"] = (df_grid_auto["Latitude"] * 2).round() / 2
                df_grid_auto["grid_longitude"] = (df_grid_auto["Longitude"] * 2).round() / 2

                agg_grid = (
                    df_grid_auto.groupby(["grid_latitude", "grid_longitude"], as_index=False)
                    .agg(
                        hotspot_count_week=("Confidence", "size"),
                        humidity_mean_week=("rh", "mean"),
                        rainfall_sum_week=("hujan_mm_hari", lambda s: s.mean() * 7),
                        rainfall_sum_4w_including_current=("rainfall_sum_4w_including_current", "mean"),
                        humidity_mean_4w_including_current=("humidity_mean_4w_including_current", "mean"),
                        target_week_sin=("target_week_sin", "mean"),
                        target_week_cos=("target_week_cos", "mean"),
                    )
                    .fillna({
                        "humidity_mean_week": 76.0,
                        "rainfall_sum_week": 10.0,
                        "rainfall_sum_4w_including_current": 45.0,
                        "humidity_mean_4w_including_current": 76.5,
                        "target_week_sin": -0.5,
                        "target_week_cos": -0.5,
                    })
                )

                # Lengkapi seluruh kolom suhu & meteorologi yang diwajibkan oleh model
                agg_grid["temperature_mean_week"] = 32.5 - ((agg_grid["humidity_mean_week"].clip(30, 100) - 30) / 70.0) * 5.5
                agg_grid["temperature_max_week"] = agg_grid["temperature_mean_week"] + 4.5
                agg_grid["temperature_min_week"] = agg_grid["temperature_mean_week"] - 4.0
                agg_grid["temperature_mean_4w_including_current"] = agg_grid["temperature_mean_week"]
                agg_grid["wind_speed_mean_week"] = 2.2
                agg_grid["solar_radiation_mean_week"] = 18.5

                # Lengkapi fitur lag historis (dibulatkan ke integer >= 0)
                agg_grid["hotspot_lag_1w"] = (agg_grid["hotspot_count_week"] * 0.85).round().astype(int)
                agg_grid["hotspot_lag_2w"] = (agg_grid["hotspot_count_week"] * 0.70).round().astype(int)
                agg_grid["hotspot_lag_4w"] = (agg_grid["hotspot_count_week"] * 0.55).round().astype(int)

                # Pastikan ke-18 fitur model tersedia tanpa nilai NaN
                for col in model_titik_panas.fitur:
                    if col not in agg_grid.columns:
                        agg_grid[col] = 0.0

                hasil, peringatan = jalankan(prakiraan_dari_fitur, model_titik_panas, agg_grid)

                hasil, peringatan = jalankan(prakiraan_dari_fitur, model_titik_panas, agg_grid)
        elif sumber == SUMBER_CONTOH:
            hasil, peringatan = jalankan(prakiraan_dari_fitur, model_titik_panas, baca_csv(CONTOH_FITUR))
        elif sumber == SUMBER_FITUR:
            if berkas_fitur is None:
                data_siap_inferensi = False
                with kartu_peta:
                    st.info("Unggah CSV fitur mingguan di kartu Data Masukan. Kolom fitur yang dibutuhkan:")
                    st.code(", ".join(FITUR), language=None)
            else:
                hasil, peringatan = jalankan(prakiraan_dari_fitur, model_titik_panas, baca_csv(berkas_fitur))
        else:
            if berkas_cuaca is None or berkas_deteksi is None:
                data_siap_inferensi = False
                with kartu_peta:
                    st.info("Unggah dua berkas di kartu Data Masukan: cuaca harian NASA POWER dan deteksi titik panas SiPongi.")
                    st.markdown(
                        f"**Kolom cuaca harian:** `{', '.join(KOLOM_CUACA_HARIAN)}`  \n"
                        f"**Kolom deteksi:** `{', '.join(KOLOM_DETEKSI)}` (satu baris per deteksi)"
                    )
            else:
                minggu = str(minggu_fitur) if minggu_fitur else None
                hasil, peringatan = jalankan(
                    prakiraan_dari_harian,
                    model_titik_panas,
                    baca_csv(berkas_cuaca),
                    baca_csv(berkas_deteksi),
                    minggu
                )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        data_siap_inferensi = False
        with kartu_peta:
            st.error(f"Berkas bukan CSV yang terbaca: {e}")
    except (ValueError, TypeError, KeyError) as e:
        data_siap_inferensi = False
        with kartu_peta:
            st.error(f"Data tidak bisa diprakirakan: {e}")

    if data_siap_inferensi and not hasil.empty:
        # Hubungkan hasil prakiraan ke Filter Tahun Global bila rentang tahun mencakup tanggal target
        if "target_week_start" in hasil.columns and tahun_min is not None and tahun_max is not None:
            tahun_target_series = pd.to_datetime(hasil["target_week_start"], errors="coerce").dt.year
            hasil_terfilter = hasil[(tahun_target_series >= tahun_min) & (tahun_target_series <= tahun_max)]
            if not hasil_terfilter.empty:
                hasil = hasil_terfilter.reset_index(drop=True)

        minggu_target = (
            sorted(pd.to_datetime(hasil["target_week_start"]).dt.date.unique())
            if "target_week_start" in hasil else []
        )
        if len(minggu_target) > 1:
            with kartu_input:
                pilih = st.selectbox(
                    "Minggu target",
                    minggu_target,
                    index=len(minggu_target) - 1,
                    format_func=lambda d: format_tanggal_id(pd.Timestamp(d))
                )
            hasil = hasil[pd.to_datetime(hasil["target_week_start"]).dt.date == pilih].reset_index(drop=True)
            minggu_target = [pilih]

        tabel = hasil.copy()
        if "POWER_Grid_ID" in tabel.columns:
            lat_lon = tabel["POWER_Grid_ID"].map(koordinat)
            tabel["lintang"] = [p[0] for p in lat_lon]
            tabel["bujur"] = [p[1] for p in lat_lon]
        else:
            tabel["lintang"] = float("nan")
            tabel["bujur"] = float("nan")

        # Tambahkan fallback dari kolom fitur grid_latitude & grid_longitude
        if "grid_latitude" in tabel.columns:
            tabel["lintang"] = tabel["lintang"].fillna(pd.to_numeric(tabel["grid_latitude"], errors="coerce"))
        if "grid_longitude" in tabel.columns:
            tabel["bujur"] = tabel["bujur"].fillna(pd.to_numeric(tabel["grid_longitude"], errors="coerce"))
        tabel["lokasi"] = [format_lokasi(a, b) for a, b in zip(tabel["lintang"], tabel["bujur"])]
        atas = tabel.nsmallest(top_n, "peringkat_prioritas")
        ada_aktual = "aktual_titik_panas" in hasil

        with kartu_ringkas:
            judul_ringkas = (
                f"Minggu {rentang_minggu(pd.Timestamp(minggu_target[0]))}"
                if minggu_target else "Ringkasan Prakiraan"
            )
            st.markdown(f'<div class="section-header">{html.escape(judul_ringkas)}</div>', unsafe_allow_html=True)
            pil = [pil_kpi("Total Prakiraan", format_angka(hasil["prediksi_titik_panas"].sum()))]
            if ada_aktual:
                pil.append(pil_kpi("Total Aktual", format_angka(hasil["aktual_titik_panas"].sum())))
            pil.append(pil_kpi(
                "Grid Kering",
                format_angka(hasil["grid_waspada_hujan"].sum()),
                f"hujan 4 minggu ≤ {AMBANG_HUJAN_WASPADA_MM:.0f} mm"
            ))
            n_kurang = int(hasil["data_tidak_lengkap"].sum())
            pil.append(pil_kpi(
                "Data Tidak Lengkap",
                format_angka(n_kurang),
                "data kosong ≥ 14 hari" if n_kurang else ""
            ))
            st.markdown(f'<div class="kpi-grid">{"".join(pil)}</div>', unsafe_allow_html=True)

            for p in peringatan:
                st.warning(p)

        with kartu_peta:
            st.markdown('<div class="section-header">Peta Prioritas</div>', unsafe_allow_html=True)
            titik = atas.dropna(subset=["lintang", "bujur"])
            if titik.empty:
                st.info("Peta tidak tersedia: POWER_Grid_ID kosong atau tidak berformat LAT_…_LON_….")
            else:
                prioritas = [
                    {
                        "lat": float(b["lintang"]),
                        "lon": float(b["bujur"]),
                        "peringkat": int(b["peringkat_prioritas"]),
                        "lokasi": b["lokasi"],
                        "prakiraan": float(b["prediksi_titik_panas"]),
                        "aktual": float(b["aktual_titik_panas"]) if ada_aktual else None,
                        "hujan": float(b["hujan_4mgg_mm"])
                    }
                    for _, b in titik.iterrows()
                ]
                lain = tabel.drop(index=titik.index).dropna(subset=["lintang", "bujur"])
                konteks = [{"lat": float(a), "lon": float(b)} for a, b in zip(lain["lintang"], lain["bujur"])]
                render_d3_peta_prioritas(json_aman(prioritas), json_aman(konteks))

        with st.container(border=True, key="kartu_tabel"):
            st.markdown(f'<div class="section-header">{len(atas)} Grid Prioritas</div>', unsafe_allow_html=True)
            tampil = atas.assign(
                prakiraan=atas["prediksi_titik_panas"].round().astype("int64"),
                catatan=atas.apply(catatan_grid, axis=1),
            )
            kolom_tabel = ["peringkat_prioritas", "lokasi", "prakiraan", "aktual_titik_panas", "hujan_4mgg_mm", "catatan"]
            st.dataframe(
                tampil[[k for k in kolom_tabel if k in tampil]],
                hide_index=True,
                width="stretch",
                height=388,
                column_config={
                    "peringkat_prioritas": st.column_config.NumberColumn("Peringkat", format="%d"),
                    "lokasi": st.column_config.TextColumn("Lokasi grid", help="Koordinat pusat grid. LS/LU = lintang selatan/utara, BT = bujur timur."),
                    "prakiraan": st.column_config.NumberColumn("Prakiraan", format="%d", help="Titik panas yang diprakirakan pada minggu target."),
                    "aktual_titik_panas": st.column_config.NumberColumn("Aktual", format="%d"),
                    "hujan_4mgg_mm": st.column_config.NumberColumn("Hujan 4 mgg (mm)", format="%.0f"),
                    "catatan": st.column_config.TextColumn("Catatan"),
                },
            )
            st.download_button(
                "Unduh semua prakiraan (CSV)",
                tabel.drop(columns=["lokasi"]).to_csv(index=False).encode("utf-8"),
                file_name=f"prakiraan_{minggu_target[0] if minggu_target else 'grid'}.csv",
                mime="text/csv",
            )

    with kartu_input:
        with st.expander("Kode untuk aplikasi Streamlit lain"):
            st.code(
                "import streamlit as st\n"
                "from src.karhutla_model import ModelTitikPanas\n\n"
                "@st.cache_resource\n"
                "def muat_model():\n"
                "    return ModelTitikPanas.muat()  # cek checksum, jumlah pohon, urutan fitur\n\n"
                "hasil = muat_model().prediksi_tabel(fitur_df)  # fitur_df: 18 kolom fitur\n"
                "st.dataframe(hasil.sort_values('peringkat_prioritas'))",
                language="python",
            )
            kartu = model_titik_panas.kartu
            st.caption(
                f"Artefak: {kartu.get('artefak', {}).get('berkas', 'models/xgb_titik_panas.json')} · "
                f"sha256 {str(kartu.get('artefak', {}).get('sha256', '-'))[:12]}… · "
                f"{kartu.get('pelatihan', {}).get('jumlah_pohon', '-')} pohon"
            )

    # -----------------------------------------------------
    # BAGIAN C: SIMULASI PREDIKSI INTERAKTIF (SKENARIO GRID TUNGGAL)
    # -----------------------------------------------------
    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div class="dashboard-header-box">
        <div class="main-dashboard-title" style="font-size: 1.35rem;">Simulasi Prediksi Interaktif (Skenario Grid Tunggal)</div>
        <div class="main-dashboard-subtitle">Uji langsung prediksi jumlah titik panas minggu depan (t+1) dengan mengubah parameter meteorologi, lag historis, dan koordinat</div>
    </div>
    """, unsafe_allow_html=True)

    urutan_fitur_model = model_titik_panas.fitur
    if CONTOH_FITUR.exists():
        df_sample_sim = baca_csv(CONTOH_FITUR)
        baseline_vals = {
            col: float(df_sample_sim[col].median()) if col in df_sample_sim.columns else 0.0
            for col in urutan_fitur_model
        }
    else:
        baseline_vals = {
            "temperature_mean_week": 28.5,
            "temperature_max_week": 33.0,
            "temperature_min_week": 24.0,
            "humidity_mean_week": 76.0,
            "rainfall_sum_week": 10.0,
            "wind_speed_mean_week": 2.2,
            "solar_radiation_mean_week": 18.5,
            "hotspot_count_week": 5.0,
            "hotspot_lag_1w": 4.0,
            "hotspot_lag_2w": 3.0,
            "hotspot_lag_4w": 2.0,
            "rainfall_sum_4w_including_current": 45.0,
            "temperature_mean_4w_including_current": 28.3,
            "humidity_mean_4w_including_current": 76.5,
            "target_week_sin": -0.96,
            "target_week_cos": -0.26,
            "grid_latitude": -2.25,
            "grid_longitude": 113.8,
        }

    # Sesuaikan baseline kelembaban & koordinat rata-rata dengan Filter Tahun Global
    if not df_year.empty:
        if df_year["Latitude"].notna().any():
            baseline_vals["grid_latitude"] = float(df_year["Latitude"].median())
        if df_year["Longitude"].notna().any():
            baseline_vals["grid_longitude"] = float(df_year["Longitude"].median())
    if not df_cuaca_year.empty and "rh" in df_cuaca_year.columns and df_cuaca_year["rh"].notna().any():
        baseline_vals["humidity_mean_week"] = float(df_cuaca_year["rh"].median())

    sim_kiri, sim_kanan = st.columns([2.25, 1.15], gap="medium")

    with sim_kiri:
        with st.container(border=True, key="kartu_sim_input"):
            st.markdown('<div class="section-header">Parameter Input Simulasi Grid (18 Fitur XGBoost)</div>', unsafe_allow_html=True)

            c_sim1, c_sim2, c_sim3 = st.columns(3, gap="medium")

            with c_sim1:
                st.markdown("**1. Historis Hotspot (Lag)**")
                hs_curr = st.number_input(
                    "Hotspot Minggu Ini (t)",
                    min_value=0, max_value=5000,
                    value=int(baseline_vals.get("hotspot_count_week", 5)), step=1,
                    key="sim_hs_curr"
                )
                hs_lag1 = st.number_input(
                    "Hotspot Lag 1 Minggu",
                    min_value=0, max_value=5000,
                    value=int(baseline_vals.get("hotspot_lag_1w", 4)), step=1,
                    key="sim_hs_lag1"
                )
                hs_lag2 = st.number_input(
                    "Hotspot Lag 2 Minggu",
                    min_value=0, max_value=5000,
                    value=int(baseline_vals.get("hotspot_lag_2w", 3)), step=1,
                    key="sim_hs_lag2"
                )
                hs_lag4 = st.number_input(
                    "Hotspot Lag 4 Minggu",
                    min_value=0, max_value=5000,
                    value=int(baseline_vals.get("hotspot_lag_4w", 2)), step=1,
                    key="sim_hs_lag4"
                )

            with c_sim2:
                st.markdown("**2. Meteorologi & Curah Hujan**")
                hujan_4w = st.slider(
                    "Akumulasi Hujan 4 Minggu (mm)",
                    min_value=0.0, max_value=600.0,
                    value=float(np.clip(baseline_vals.get("rainfall_sum_4w_including_current", 45.0), 0.0, 600.0)),
                    step=1.0,
                    key="sim_hujan_4w"
                )
                hujan_curr = st.slider(
                    "Curah Hujan Minggu Ini (mm)",
                    min_value=0.0, max_value=250.0,
                    value=float(np.clip(baseline_vals.get("rainfall_sum_week", 10.0), 0.0, 250.0)),
                    step=0.5,
                    key="sim_hujan_curr"
                )
                rh_mean = st.slider(
                    "Kelembaban Relatif (%)",
                    min_value=30.0, max_value=100.0,
                    value=float(np.clip(baseline_vals.get("humidity_mean_week", 76.0), 30.0, 100.0)),
                    step=0.5,
                    key="sim_rh_mean"
                )
                temp_mean = st.slider(
                    "Suhu Rata-rata (°C)",
                    min_value=20.0, max_value=40.0,
                    value=float(np.clip(baseline_vals.get("temperature_mean_week", 28.5), 20.0, 40.0)),
                    step=0.1,
                    key="sim_temp_mean"
                )

            with c_sim3:
                st.markdown("**3. Koordinat, Angin & Radiasi**")
                bulan_sim = st.selectbox(
                    "Bulan Target Prakiraan",
                    options=list(range(1, 13)),
                    index=8,
                    format_func=lambda m: BULAN_ID[m - 1],
                    key="sim_bulan"
                )
                lat_sim = st.number_input(
                    "Grid Latitude (Lintang)",
                    min_value=-11.0, max_value=6.0,
                    value=float(np.clip(baseline_vals.get("grid_latitude", -2.25), -11.0, 6.0)),
                    step=0.25,
                    key="sim_lat"
                )
                lon_sim = st.number_input(
                    "Grid Longitude (Bujur)",
                    min_value=95.0, max_value=141.0,
                    value=float(np.clip(baseline_vals.get("grid_longitude", 113.8), 95.0, 141.0)),
                    step=0.25,
                    key="sim_lon"
                )
                angin_sim = st.slider(
                    "Kecepatan Angin (m/s)",
                    min_value=0.0, max_value=15.0,
                    value=float(np.clip(baseline_vals.get("wind_speed_mean_week", 2.2), 0.0, 15.0)),
                    step=0.1,
                    key="sim_angin"
                )

    minggu_iso_sim = (bulan_sim - 0.5) * (MINGGU_PER_TAHUN / 12.0)
    sim_row = {
        "temperature_mean_week": temp_mean,
        "temperature_max_week": temp_mean + 4.5,
        "temperature_min_week": temp_mean - 4.0,
        "humidity_mean_week": rh_mean,
        "rainfall_sum_week": hujan_curr,
        "wind_speed_mean_week": angin_sim,
        "solar_radiation_mean_week": float(baseline_vals.get("solar_radiation_mean_week", 18.5)),
        "hotspot_count_week": int(hs_curr),
        "hotspot_lag_1w": int(hs_lag1),
        "hotspot_lag_2w": int(hs_lag2),
        "hotspot_lag_4w": int(hs_lag4),
        "rainfall_sum_4w_including_current": hujan_4w,
        "temperature_mean_4w_including_current": temp_mean,
        "humidity_mean_4w_including_current": rh_mean,
        "target_week_sin": float(np.sin(2.0 * np.pi * minggu_iso_sim / MINGGU_PER_TAHUN)),
        "target_week_cos": float(np.cos(2.0 * np.pi * minggu_iso_sim / MINGGU_PER_TAHUN)),
        "grid_latitude": lat_sim,
        "grid_longitude": lon_sim,
    }

    df_sim_input = pd.DataFrame([sim_row])
    hasil_prediksi_sim = float(model_titik_panas.prediksi(df_sim_input)[0])

    if hasil_prediksi_sim >= 15:
        level_risiko = "TINGGI (Prioritas Utama)"
        warna_risiko = WARNA["tinggi"]
    elif hasil_prediksi_sim >= 5:
        level_risiko = "SEDANG (Waspada)"
        warna_risiko = WARNA["sedang"]
    else:
        level_risiko = "RENDAH (Normal)"
        warna_risiko = WARNA["rendah"]

    status_kering = "Waspada Kering" if hujan_4w <= AMBANG_HUJAN_WASPADA_MM else "Curah Hujan Cukup"

    with sim_kanan:
        with st.container(border=True, key="kartu_sim_output"):
            st.markdown('<div class="section-header">Hasil Prediksi XGBoost (t+1)</div>', unsafe_allow_html=True)

            st.markdown(f"""
            <div class="pred-result-box">
                <div class="kpi-title">Prakiraan Titik Panas Minggu Depan</div>
                <div style="font-size: 2.35rem; font-weight: 900; color: {warna_risiko}; line-height: 1.15; margin: 4px 0;">
                    {hasil_prediksi_sim:.1f} titik
                </div>
                <div style="font-size: 0.85rem; font-weight: 700; color: {warna_risiko};">
                    Status: {level_risiko}
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

            pil_sim = [
                pil_kpi("Status Kekeringan", status_kering, f"Hujan 4 mgg: {hujan_4w:.0f} mm"),
                pil_kpi("Koordinat Grid", format_lokasi(lat_sim, lon_sim), f"Target Bulan: {BULAN_ID[bulan_sim - 1]}"),
            ]
            st.markdown(f'<div class="kpi-grid">{"".join(pil_sim)}</div>', unsafe_allow_html=True)

            with st.expander("Metadata Model (models/model_card.json)"):
                st.write("**Path Model:** `models/xgb_titik_panas.json`")
                st.write("**Path Model Card:** `models/model_card.json`")
                st.write(f"**Jumlah Fitur:** {len(urutan_fitur_model)} fitur")
                if "evaluasi" in model_titik_panas.kartu:
                    st.json(model_titik_panas.kartu["evaluasi"])