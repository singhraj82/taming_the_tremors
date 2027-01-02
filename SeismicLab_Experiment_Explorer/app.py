"""SeismicLab — main application entry point.

Each feature tab lives in its own module under the tabs/ package.
This file loads data, builds shared filters, and dispatches to each tab.
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import numpy as np
from scipy import stats as scipy_stats
from itertools import combinations
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import cross_val_score

import shared_state

st.set_page_config(page_title="SeismicLab | Experiment Explorer", page_icon="〰️", layout="wide")

ROOT = Path(__file__).parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"


@st.cache_data
def load_summaries():
    trial_files = sorted(PROC_DIR.glob("*per_trial_stats.csv"))
    phase_files = sorted(PROC_DIR.glob("*per_phase_stats.csv"))
    trial_data = pd.concat([pd.read_csv(f) for f in trial_files], ignore_index=True)
    phase_data = pd.concat([pd.read_csv(f) for f in phase_files], ignore_index=True)

    # Raw file metadata is authoritative for experiment settings.
    metadata_rows = []
    for file_path in sorted(RAW_DIR.glob("*.csv")):
        try:
            first_row = pd.read_csv(file_path, nrows=1)
            if not first_row.empty:
                row = first_row.iloc[0]
                metadata_rows.append({
                    "Source_File": file_path.name,
                    "Building_Height_stories": int(row["Building_Height_stories"]),
                    "Earthquake_Intensity": int(row["Earthquake_Intensity"]),
                    "BIS_Status": str(row["BIS_Status"]),
                    "TMD_Status": str(row["TMD_Status"]),
                    "TMD_Length_cm": row["TMD_Length_cm"],
                    "TMD_Mass_g": row["TMD_Mass_g"],
                    "Trial": int(row["Trial"]),
                })
        except Exception:
            continue

    metadata_frame = pd.DataFrame(metadata_rows)
    trial_data = trial_data.merge(metadata_frame, on="Source_File", how="left")
    phase_data = phase_data.merge(metadata_frame, on="Source_File", how="left")
    return trial_data, phase_data, metadata_frame


@st.cache_data
def load_raw(filename):
    raw_path = RAW_DIR / filename
    data = pd.read_csv(raw_path)
    data["Elapsed_Time_s"] = pd.to_numeric(data["Elapsed_Time_s"], errors="coerce")
    return data


trial, phase, metadata = load_summaries()

st.title("〰️ SeismicLab — Experiment Explorer")
st.caption(
    "Explore measured earthquake-model experiments, compare protection configurations, "
    "and analyze BASE/TOP vibration signals."
)

# Shared sidebar filters used by the Experiment Explorer tab.
with st.sidebar:
    st.header("Experiment filters")
    heights = sorted(metadata["Building_Height_stories"].dropna().unique().tolist())
    height = st.selectbox("Building height", heights, format_func=lambda value: f"{value} storeys")
    intensities = sorted(
        metadata.loc[metadata.Building_Height_stories == height, "Earthquake_Intensity"]
        .dropna().unique().tolist()
    )
    intensity = st.selectbox("Earthquake intensity", intensities)
    bis_values = sorted(
        metadata.loc[
            (metadata.Building_Height_stories == height)
            & (metadata.Earthquake_Intensity == intensity), "BIS_Status"
        ].dropna().unique().tolist()
    )
    bis = st.selectbox(
        "Base isolation (BIS)", bis_values,
        format_func=lambda value: "With BIS" if value == "with_BIS" else "Without BIS"
    )
    tmd_values = sorted(
        metadata.loc[
            (metadata.Building_Height_stories == height)
            & (metadata.Earthquake_Intensity == intensity)
            & (metadata.BIS_Status == bis), "TMD_Status"
        ].dropna().unique().tolist()
    )
    tmd = st.selectbox(
        "TMD configuration", tmd_values,
        format_func=lambda value: "TMD off" if value == "off"
        else value.replace("fixed_length_", "Fixed length ").replace("p", ".")
    )
    st.divider()
    st.caption("Values shown are derived from the uploaded experimental CSV files.")

# Publish common dependencies and data for the individual tab modules.
heights = sorted(metadata["Building_Height_stories"].dropna().unique().tolist())

for name, value in {
    "st": st, "pd": pd, "px": px, "go": go, "make_subplots": make_subplots,
    "Path": Path, "np": np, "scipy_stats": scipy_stats, "combinations": combinations,
    "ColumnTransformer": ColumnTransformer, "ExtraTreesRegressor": ExtraTreesRegressor,
    "Pipeline": Pipeline, "OneHotEncoder": OneHotEncoder, "cross_val_score": cross_val_score,
    "trial": trial, "phase": phase, "metadata": metadata, "heights": heights,
    "height": height, "intensity": intensity, "bis": bis, "tmd": tmd,
    "load_raw": load_raw,
}.items():
    setattr(shared_state, name, value)

from tabs.experiment_explorer import render_tab as render_experiment_explorer
from tabs.protection_comparison import render_tab as render_protection_comparison
from tabs.vibration_analysis import render_tab as render_vibration_analysis
from tabs.statistical_analysis import render_tab as render_statistical_analysis
from tabs.tmd_optimizer import render_tab as render_tmd_optimizer
from tabs.building_digital_twin import render_tab as render_building_digital_twin
from tabs.predictive_model import render_tab as render_predictive_model
from tabs.frequency_analysis import render_tab as render_frequency_analysis

tab_twin, tab_frequency, tab_predict, tab_explorer, tab_compare, tab_vibration, tab_statistics, tab_optimizer = st.tabs([
    "Building Digital Twin", "Frequency & Resonance", "Predictive Model", "Experiment Explorer",
    "Protection Comparison", "Vibration Analysis", "Statistical Analysis", "TMD Optimizer"
])

render_building_digital_twin(tab_twin)
render_frequency_analysis(tab_frequency)
render_predictive_model(tab_predict)
render_experiment_explorer(tab_explorer)
render_protection_comparison(tab_compare)
render_vibration_analysis(tab_vibration)
render_statistical_analysis(tab_statistics)
render_tmd_optimizer(tab_optimizer)
