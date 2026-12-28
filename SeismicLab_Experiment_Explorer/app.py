import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import numpy as np

st.set_page_config(page_title="SeismicLab | Experiment Explorer", page_icon="〰️", layout="wide")

ROOT = Path(__file__).parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"

@st.cache_data
def load_summaries():
    trial_files = sorted(PROC_DIR.glob("*per_trial_stats.csv"))
    phase_files = sorted(PROC_DIR.glob("*per_phase_stats.csv"))
    trial = pd.concat([pd.read_csv(f) for f in trial_files], ignore_index=True)
    phase = pd.concat([pd.read_csv(f) for f in phase_files], ignore_index=True)
    # Raw file metadata is the authoritative source for experimental settings.
    metadata = []
    for f in sorted(RAW_DIR.glob("*.csv")):
        try:
            d = pd.read_csv(f, nrows=1)
            if len(d):
                r = d.iloc[0]
                metadata.append({
                    "Source_File": f.name,
                    "Building_Height_stories": int(r["Building_Height_stories"]),
                    "Earthquake_Intensity": int(r["Earthquake_Intensity"]),
                    "BIS_Status": str(r["BIS_Status"]),
                    "TMD_Status": str(r["TMD_Status"]),
                    "TMD_Length_cm": r["TMD_Length_cm"],
                    "TMD_Mass_g": r["TMD_Mass_g"],
                    "Trial": int(r["Trial"]),
                })
        except Exception:
            pass
    meta = pd.DataFrame(metadata)
    trial = trial.merge(meta, on="Source_File", how="left")
    phase = phase.merge(meta, on="Source_File", how="left")
    return trial, phase, meta

@st.cache_data
def load_raw(filename):
    p = RAW_DIR / filename
    d = pd.read_csv(p)
    d["Elapsed_Time_s"] = pd.to_numeric(d["Elapsed_Time_s"], errors="coerce")
    return d

trial, phase, metadata = load_summaries()


st.title("〰️ SeismicLab — Experiment Explorer")
st.caption("Explore measured earthquake-model experiments, compare protection configurations, and analyze BASE/TOP vibration signals.")

# Shared filters for the original Explorer tab
with st.sidebar:
    st.header("Experiment filters")
    heights = sorted(metadata["Building_Height_stories"].dropna().unique().tolist())
    height = st.selectbox("Building height", heights, format_func=lambda x: f"{x} storeys")
    intensities = sorted(metadata.loc[metadata.Building_Height_stories == height, "Earthquake_Intensity"].dropna().unique().tolist())
    intensity = st.selectbox("Earthquake intensity", intensities)
    bis_values = sorted(metadata.loc[(metadata.Building_Height_stories == height) & (metadata.Earthquake_Intensity == intensity), "BIS_Status"].dropna().unique().tolist())
    bis = st.selectbox("Base isolation (BIS)", bis_values, format_func=lambda x: "With BIS" if x == "with_BIS" else "Without BIS")
    tmd_values = sorted(metadata.loc[(metadata.Building_Height_stories == height) & (metadata.Earthquake_Intensity == intensity) & (metadata.BIS_Status == bis), "TMD_Status"].dropna().unique().tolist())
    tmd = st.selectbox("TMD configuration", tmd_values, format_func=lambda x: "TMD off" if x == "off" else x.replace("fixed_length_", "Fixed length ").replace("p", "."))
    st.divider()
    st.caption("Values shown are derived from the uploaded experimental CSV files.")

tab_explorer, tab_compare, tab_vibration = st.tabs(
    ["Experiment Explorer", "Protection Comparison", "Vibration Analysis"]
)

with tab_explorer:
    filtered_meta = metadata[
        (metadata.Building_Height_stories == height) &
        (metadata.Earthquake_Intensity == intensity) &
        (metadata.BIS_Status == bis) &
        (metadata.TMD_Status == tmd)
    ]
    filtered_trial = trial[trial.Source_File.isin(filtered_meta.Source_File)].copy()
    filtered_phase = phase[phase.Source_File.isin(filtered_meta.Source_File)].copy()

    if filtered_trial.empty:
        st.warning("No processed summary rows match these filters.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Building", f"{height} storeys")
        c2.metric("Intensity", str(intensity))
        c3.metric("Trials", str(filtered_meta["Trial"].nunique()))
        c4.metric("Sensor locations", "BASE + TOP")

        st.subheader("Trial summary")
        st.write("Each row represents a sensor location and a trial-level summary. RMS values are centered acceleration in g.")
        show_cols = ["Trial", "Sensor", "Sample_Count", "Resultant_Dynamic_RMS_g", "Peak_Resultant_Dynamic_g"]
        st.dataframe(
            filtered_trial[show_cols].sort_values(["Trial", "Sensor"]),
            use_container_width=True, hide_index=True,
            column_config={
                "Resultant_Dynamic_RMS_g": st.column_config.NumberColumn("Resultant RMS (g)", format="%.6f"),
                "Peak_Resultant_Dynamic_g": st.column_config.NumberColumn("Peak dynamic (g)", format="%.6f"),
            }
        )

        st.subheader("BASE vs TOP response")
        metric = st.radio("Metric", ["Resultant_Dynamic_RMS_g", "Peak_Resultant_Dynamic_g"], horizontal=True,
                          format_func=lambda x: "Resultant dynamic RMS (g)" if x == "Resultant_Dynamic_RMS_g" else "Peak resultant dynamic acceleration (g)",
                          key="explorer_metric")
        chart_data = filtered_trial.groupby("Sensor", dropna=False)[metric].agg(Mean="mean", Std="std").reset_index()
        fig = px.bar(chart_data, x="Sensor", y="Mean", error_y="Std", text_auto=".5f",
                     title="Average response across available trials",
                     labels={"Mean": metric.replace("_", " "), "Sensor": "Sensor location"})
        fig.update_layout(height=390, margin=dict(l=15, r=15, t=55, b=15))
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Phase comparison")
        phase_metric = "Resultant_Dynamic_RMS_g"
        phase_summary = filtered_phase.groupby(["Phase", "Sensor"], as_index=False)[phase_metric].mean()
        phase_order = ["BEFORE", "DURING_SCHEDULED", "AFTER", "ALL"]
        phase_summary["Phase"] = pd.Categorical(phase_summary["Phase"], categories=phase_order, ordered=True)
        phase_summary = phase_summary.sort_values("Phase")
        fig2 = px.bar(phase_summary, x="Phase", y=phase_metric, color="Sensor", barmode="group",
                      title="Resultant dynamic RMS by scheduled phase and sensor",
                      labels={phase_metric: "Resultant dynamic RMS (g)"})
        fig2.update_layout(height=390, margin=dict(l=15, r=15, t=55, b=15))
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("Phase labels are scheduled experiment windows, not independently detected motion periods.")

        st.subheader("Inspect an individual experiment")
        files = sorted(filtered_meta["Source_File"].unique().tolist())
        selected_file = st.selectbox("Raw experiment file", files, format_func=lambda f: f.replace(".csv", ""), key="explorer_file")
        raw = load_raw(selected_file)
        axes = st.multiselect("Acceleration channels", ["Base_X_g", "Base_Y_g", "Base_Z_g", "Top_X_g", "Top_Y_g", "Top_Z_g"],
                              default=["Base_X_g", "Top_X_g"], key="explorer_axes")
        if axes:
            long = raw[["Elapsed_Time_s"] + axes].melt("Elapsed_Time_s", var_name="Channel", value_name="Acceleration_g")
            f = px.line(long, x="Elapsed_Time_s", y="Acceleration_g", color="Channel",
                        title="Acceleration time history",
                        labels={"Elapsed_Time_s": "Elapsed time (s)", "Acceleration_g": "Acceleration (g)"})
            f.update_layout(height=430)
            st.plotly_chart(f, use_container_width=True)
        st.download_button("Download selected raw trial CSV", data=raw.to_csv(index=False).encode("utf-8"),
                           file_name=selected_file, mime="text/csv", key="download_explorer")

with tab_compare:
    st.header("Four-configuration protection comparison")
    st.write(
        "Compare the four protection strategies under the same building height and "
        "earthquake intensity. The TMD-equipped groups use the same selected fixed TMD length."
    )

    c1, c2, c3 = st.columns(3)
    cmp_height = c1.selectbox(
        "Building height", heights, index=heights.index(height),
        format_func=lambda x: f"{x} storeys", key="cmp_height"
    )
    cmp_intensities = sorted(
        metadata.loc[metadata.Building_Height_stories == cmp_height,
                     "Earthquake_Intensity"].dropna().unique().tolist()
    )
    cmp_intensity = c2.selectbox(
        "Earthquake intensity", cmp_intensities, key="cmp_intensity"
    )

    fixed_tmd_options = sorted(
        metadata.loc[
            (metadata.Building_Height_stories == cmp_height) &
            (metadata.Earthquake_Intensity == cmp_intensity) &
            (metadata.TMD_Status != "off"),
            "TMD_Status"
        ].dropna().unique().tolist()
    )
    if fixed_tmd_options:
        selected_fixed_tmd = c3.selectbox(
            "Fixed TMD length for TMD groups",
            fixed_tmd_options,
            format_func=lambda x: x.replace("fixed_length_", "").replace("p", ".") + " cm",
            key="cmp_fixed_tmd"
        )
    else:
        selected_fixed_tmd = None
        c3.warning("No fixed-length TMD experiments are available for this selection.")

    cmp_metric = st.radio(
        "Comparison metric",
        ["Resultant_Dynamic_RMS_g", "Peak_Resultant_Dynamic_g"],
        horizontal=True,
        format_func=lambda x: "Resultant dynamic RMS (g)"
        if x == "Resultant_Dynamic_RMS_g"
        else "Peak resultant dynamic acceleration (g)",
        key="cmp_metric"
    )
    cmp_sensor = st.radio(
        "Sensor location", ["TOP", "BASE"], horizontal=True, key="cmp_sensor"
    )

    # Each strategy is defined by the two recorded experimental factors:
    # BIS on/off and TMD off/fixed length.
    strategy_definitions = [
        ("No BIS / No TMD", "without_BIS", "off"),
        ("BIS only", "with_BIS", "off"),
        ("TMD only", "without_BIS", selected_fixed_tmd),
        ("BIS + TMD", "with_BIS", selected_fixed_tmd),
    ]

    if selected_fixed_tmd is None:
        st.info("Choose a building/intensity combination with fixed-length TMD experiments to compare all four strategies.")
    else:
        selected_meta = metadata[
            (metadata.Building_Height_stories == cmp_height) &
            (metadata.Earthquake_Intensity == cmp_intensity)
        ].copy()

        strategy_frames = []
        for strategy, bis_status, tmd_status in strategy_definitions:
            group_meta = selected_meta[
                (selected_meta.BIS_Status == bis_status) &
                (selected_meta.TMD_Status == tmd_status)
            ]
            group_rows = trial[
                trial.Source_File.isin(group_meta.Source_File) &
                (trial.Sensor == cmp_sensor) &
                (trial.Phase == "ALL")
            ].copy()
            if not group_rows.empty:
                group_rows["Protection_Strategy"] = strategy
                strategy_frames.append(group_rows)

        if strategy_frames:
            comparison_rows = pd.concat(strategy_frames, ignore_index=True)
            stats = (
                comparison_rows.groupby("Protection_Strategy")[cmp_metric]
                .agg(Mean="mean", Std="std", Trials="count")
                .reindex([x[0] for x in strategy_definitions])
                .reset_index()
            )
            stats["Trials"] = stats["Trials"].fillna(0).astype(int)

            # Display every strategy, including unavailable configurations.
            st.subheader("Measured response by protection strategy")
            st.dataframe(
                stats,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Mean": st.column_config.NumberColumn("Mean acceleration (g)", format="%.6f"),
                    "Std": st.column_config.NumberColumn("Standard deviation (g)", format="%.6f"),
                    "Trials": st.column_config.NumberColumn("Number of trials", format="%d"),
                }
            )

            chart_stats = stats.dropna(subset=["Mean"])
            if not chart_stats.empty:
                fig_cmp = px.bar(
                    chart_stats,
                    x="Protection_Strategy",
                    y="Mean",
                    error_y="Std",
                    text_auto=".5f",
                    category_orders={
                        "Protection_Strategy": [x[0] for x in strategy_definitions]
                    },
                    title=(
                        f"{cmp_sensor} response across four protection strategies "
                        f"({cmp_height}-storey, intensity {cmp_intensity})"
                    ),
                    labels={
                        "Mean": "Acceleration (g)",
                        "Protection_Strategy": "Protection strategy",
                    },
                )
                fig_cmp.update_layout(height=460, xaxis_tickangle=-15)
                st.plotly_chart(fig_cmp, use_container_width=True)

                baseline = stats.loc[
                    stats.Protection_Strategy == "No BIS / No TMD", "Mean"
                ].dropna()
                if len(baseline) and float(baseline.iloc[0]) != 0:
                    baseline_value = float(baseline.iloc[0])
                    st.subheader("Response change relative to No BIS / No TMD")
                    reduction_rows = []
                    for _, row in stats.iterrows():
                        if pd.notna(row["Mean"]):
                            change = (
                                (baseline_value - float(row["Mean"]))
                                / baseline_value * 100.0
                            )
                            reduction_rows.append({
                                "Protection strategy": row["Protection_Strategy"],
                                "Response reduction (%)": change,
                                "Trials": int(row["Trials"]),
                            })
                    reduction_df = pd.DataFrame(reduction_rows)
                    st.dataframe(
                        reduction_df,
                        hide_index=True,
                        use_container_width=True,
                        column_config={
                            "Response reduction (%)": st.column_config.NumberColumn(
                                "Response reduction vs baseline (%)", format="%.1f%%"
                            )
                        },
                    )
                    st.caption(
                        "Positive values indicate lower measured acceleration than the "
                        "No BIS / No TMD baseline. Negative values indicate higher response."
                    )
            else:
                st.warning("No measured summary values are available for these configurations.")
        else:
            st.warning("No trial summaries match the selected building and intensity.")

        missing = stats.loc[stats["Trials"] == 0, "Protection_Strategy"].tolist()
        if missing:
            st.warning(
                "No matching measured trials were found for: "
                + ", ".join(missing)
                + ". These configurations are left blank rather than estimated."
            )

        st.caption(
            "Comparison uses trial-level ALL summaries for the selected sensor. "
            "The TMD-only and BIS + TMD groups use the same fixed TMD length. "
            "These are physical-model measurements, not full-scale building predictions."
        )

with tab_vibration:
    st.header("Vibration analysis lab")
    st.write("Inspect a raw trial, compare BASE/TOP acceleration traces, and examine the frequency content using an FFT.")
    all_files = sorted(metadata["Source_File"].unique().tolist())
    default_idx = all_files.index(selected_file) if "selected_file" in locals() and selected_file in all_files else 0
    vib_file = st.selectbox("Raw experiment", all_files, index=default_idx, format_func=lambda f: f.replace(".csv", ""), key="vib_file")
    vib_raw = load_raw(vib_file)
    vib_phase_options = ["ALL"] + sorted(vib_raw["Phase_Scheduled"].dropna().unique().tolist())
    vib_phase = st.selectbox("Scheduled phase", vib_phase_options, index=0, key="vib_phase")
    vib_data = vib_raw if vib_phase == "ALL" else vib_raw[vib_raw["Phase_Scheduled"] == vib_phase]
    vib_channels = ["Base_X_g", "Base_Y_g", "Base_Z_g", "Top_X_g", "Top_Y_g", "Top_Z_g"]
    vib_channel = st.selectbox("Channel for frequency analysis", vib_channels, index=0, key="vib_channel")
    trace_channels = st.multiselect("Channels to show in time history", vib_channels,
                                    default=["Base_X_g", "Top_X_g"], key="vib_trace_channels")
    if len(vib_data) < 8:
        st.warning("The selected phase has too few samples for a useful frequency analysis.")
    else:
        if trace_channels:
            trace = vib_data[["Elapsed_Time_s"] + trace_channels].melt(
                "Elapsed_Time_s", var_name="Channel", value_name="Acceleration_g")
            trace_fig = px.line(trace, x="Elapsed_Time_s", y="Acceleration_g", color="Channel",
                                title=f"Acceleration time history — {vib_phase}",
                                labels={"Elapsed_Time_s": "Elapsed time (s)", "Acceleration_g": "Acceleration (g)"})
            trace_fig.update_layout(height=420)
            st.plotly_chart(trace_fig, use_container_width=True)

        signal = pd.to_numeric(vib_data[vib_channel], errors="coerce").dropna().to_numpy()
        time_values = pd.to_numeric(vib_data.loc[vib_data[vib_channel].notna(), "Elapsed_Time_s"], errors="coerce").to_numpy()
        if len(signal) >= 8 and len(time_values) == len(signal):
            # Remove the mean so the gravity offset does not dominate the spectrum.
            centered = signal - np.mean(signal)
            dt = float(np.median(np.diff(time_values)))
            if dt > 0:
                sample_rate = 1.0 / dt
                spectrum = np.fft.rfft(centered)
                frequencies = np.fft.rfftfreq(len(centered), d=dt)
                amplitudes = (2.0 / len(centered)) * np.abs(spectrum)
                if len(amplitudes):
                    amplitudes[0] = 0
                peak_idx = int(np.argmax(amplitudes))
                dominant_frequency = float(frequencies[peak_idx])
                rms = float(np.sqrt(np.mean(centered ** 2)))
                peak_dynamic = float(np.max(np.abs(centered)))
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Samples", f"{len(centered):,}")
                m2.metric("Sampling rate", f"{sample_rate:.1f} Hz")
                m3.metric("RMS (centered)", f"{rms:.5f} g")
                m4.metric("Dominant frequency", f"{dominant_frequency:.3f} Hz")
                st.caption(f"Channel: {vib_channel}. Peak absolute centered acceleration: {peak_dynamic:.5f} g. Frequency resolution is approximately {sample_rate / len(centered):.3f} Hz.")
                spectrum_df = pd.DataFrame({"Frequency_Hz": frequencies, "Amplitude_g": amplitudes})
                spectrum_fig = px.line(spectrum_df, x="Frequency_Hz", y="Amplitude_g",
                                       title=f"FFT amplitude spectrum — {vib_channel}",
                                       labels={"Frequency_Hz": "Frequency (Hz)", "Amplitude_g": "Amplitude (g)"})
                spectrum_fig.update_layout(height=420)
                st.plotly_chart(spectrum_fig, use_container_width=True)
                st.info("FFT estimates the dominant frequency in this selected recorded segment. The result depends on segment length, sampling regularity, and the experimental setup; it is not automatically the building's universal natural frequency.")
            else:
                st.warning("The timestamps do not provide a positive sampling interval.")
        else:
            st.warning("Not enough valid samples and timestamps for FFT analysis.")

with st.expander("Data definitions and interpretation"):
    st.markdown("""
    - **Resultant dynamic RMS:** trial summary of centered X/Y/Z acceleration, in g.
    - **Peak resultant dynamic acceleration:** maximum resultant dynamic acceleration recorded in the processed summary, in g.
    - **BASE / TOP:** sensor locations in the experimental building.
    - **TMD off / fixed length:** recorded experimental configuration, not an ML-controlled adaptive setting.
    - **Scheduled phases:** BEFORE / DURING_SCHEDULED / AFTER are planned recording windows, not independently detected motion periods.
    - **FFT dominant frequency:** strongest non-zero frequency component in the selected centered acceleration signal.
    - These are laboratory model results and should not be interpreted as validated full-scale building performance.
    """)
