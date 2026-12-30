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

tab_explorer, tab_compare, tab_vibration, tab_statistics, tab_optimizer, tab_twin, tab_predict = st.tabs(
    ["Experiment Explorer", "Protection Comparison", "Vibration Analysis", "Statistical Analysis", "TMD Optimizer", "Building Digital Twin", "Predictive Model"]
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



with tab_statistics:
    st.header("Statistical Analysis")
    st.write(
        "Evaluate trial-to-trial variability and compare the four protection strategies "
        "using measured experiment summaries. All comparisons are restricted to the same "
        "building height, earthquake intensity, sensor, phase, and TMD length."
    )

    s1, s2, s3 = st.columns(3)
    stat_height = s1.selectbox(
        "Building height", heights, index=heights.index(height),
        format_func=lambda x: f"{x} storeys", key="stat_height"
    )
    stat_intensities = sorted(
        metadata.loc[metadata.Building_Height_stories == stat_height,
                     "Earthquake_Intensity"].dropna().unique().tolist()
    )
    stat_intensity = s2.selectbox(
        "Earthquake intensity", stat_intensities, key="stat_intensity"
    )
    stat_tmds = sorted(
        metadata.loc[
            (metadata.Building_Height_stories == stat_height) &
            (metadata.Earthquake_Intensity == stat_intensity) &
            (metadata.TMD_Status != "off"),
            "TMD_Status"
        ].dropna().unique().tolist()
    )
    stat_tmd = s3.selectbox(
        "Fixed TMD length", stat_tmds,
        format_func=lambda x: x.replace("fixed_length_", "").replace("p", ".") + " cm",
        key="stat_tmd"
    ) if stat_tmds else None

    s4, s5, s6 = st.columns(3)
    stat_sensor = s4.selectbox("Sensor location", ["TOP", "BASE"], index=0, key="stat_sensor")
    stat_phase = s5.selectbox(
        "Analysis phase", ["DURING_SCHEDULED", "ALL"],
        format_func=lambda x: "During scheduled shaking" if x == "DURING_SCHEDULED" else "Entire recording",
        key="stat_phase"
    )
    stat_metric = s6.selectbox(
        "Response metric",
        ["Resultant_Dynamic_RMS_g", "Peak_Resultant_Dynamic_g"],
        format_func=lambda x: "Resultant dynamic RMS (g)" if x == "Resultant_Dynamic_RMS_g"
        else "Peak resultant dynamic acceleration (g)",
        key="stat_metric"
    )

    strategy_definitions = [
        ("No BIS / No TMD", "without_BIS", "off"),
        ("BIS only", "with_BIS", "off"),
        ("TMD only", "without_BIS", stat_tmd),
        ("BIS + TMD", "with_BIS", stat_tmd),
    ]

    if stat_tmd is None:
        st.warning("No fixed-length TMD experiments are available for this building/intensity selection.")
    else:
        stat_meta = metadata[
            (metadata.Building_Height_stories == stat_height) &
            (metadata.Earthquake_Intensity == stat_intensity)
        ]
        stat_parts = []
        for strategy, bis_status, tmd_status in strategy_definitions:
            m = stat_meta[
                (stat_meta.BIS_Status == bis_status) &
                (stat_meta.TMD_Status == tmd_status)
            ]
            rows = trial[
                trial.Source_File.isin(m.Source_File) &
                (trial.Sensor == stat_sensor) &
                (trial.Phase == stat_phase)
            ][["Source_File", "Resultant_Dynamic_RMS_g", "Peak_Resultant_Dynamic_g"]].copy()
            if not rows.empty:
                rows["Protection_Strategy"] = strategy
                stat_parts.append(rows)

        if not stat_parts:
            st.warning("No trial summaries match these settings.")
        else:
            stat_data = pd.concat(stat_parts, ignore_index=True)
            stat_data[stat_metric] = pd.to_numeric(stat_data[stat_metric], errors="coerce")
            stat_data = stat_data.dropna(subset=[stat_metric])

            order = [x[0] for x in strategy_definitions]
            stat_data["Protection_Strategy"] = pd.Categorical(
                stat_data["Protection_Strategy"], categories=order, ordered=True
            )

            # Descriptive statistics and t-based confidence intervals for each group.
            summary_rows = []
            for strategy in order:
                values = stat_data.loc[
                    stat_data.Protection_Strategy == strategy, stat_metric
                ].to_numpy(dtype=float)
                n = len(values)
                mean = float(np.mean(values)) if n else np.nan
                sd = float(np.std(values, ddof=1)) if n > 1 else np.nan
                median = float(np.median(values)) if n else np.nan
                if n > 1:
                    margin = float(scipy_stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
                    ci_low, ci_high = mean - margin, mean + margin
                else:
                    ci_low, ci_high = np.nan, np.nan
                summary_rows.append({
                    "Protection strategy": strategy,
                    "Trials (n)": n,
                    "Mean (g)": mean,
                    "SD (g)": sd,
                    "Median (g)": median,
                    "95% CI low": ci_low,
                    "95% CI high": ci_high,
                })

            summary_df = pd.DataFrame(summary_rows)
            st.subheader("1. Trial-level descriptive statistics")
            st.dataframe(
                summary_df, hide_index=True, use_container_width=True,
                column_config={
                    "Mean (g)": st.column_config.NumberColumn(format="%.5f"),
                    "SD (g)": st.column_config.NumberColumn(format="%.5f"),
                    "Median (g)": st.column_config.NumberColumn(format="%.5f"),
                    "95% CI low": st.column_config.NumberColumn(format="%.5f"),
                    "95% CI high": st.column_config.NumberColumn(format="%.5f"),
                }
            )

            st.subheader("2. Distribution and trial consistency")
            available = stat_data.dropna(subset=[stat_metric]).copy()
            fig_box = px.box(
                available, x="Protection_Strategy", y=stat_metric,
                points="all", category_orders={"Protection_Strategy": order},
                title="Trial-to-trial response distribution",
                labels={
                    "Protection_Strategy": "Protection strategy",
                    stat_metric: "Acceleration (g)"
                },
            )
            fig_box.update_layout(height=450, xaxis_tickangle=-15)
            st.plotly_chart(fig_box, use_container_width=True)
            st.caption(
                "Each point is one recorded trial summary. Box plots summarize the distribution; "
                "with small trial counts, interpret quartiles and outliers cautiously."
            )

            st.subheader("3. Overall group difference")
            groups = [
                available.loc[available.Protection_Strategy == strategy, stat_metric].to_numpy(dtype=float)
                for strategy in order
            ]
            nonempty_groups = [g for g in groups if len(g) > 0]
            if len(nonempty_groups) >= 2 and all(len(g) >= 2 for g in nonempty_groups):
                kw = scipy_stats.kruskal(*nonempty_groups)
                st.metric("Kruskal–Wallis p-value", f"{kw.pvalue:.5g}")
                st.write(
                    f"H = {kw.statistic:.3f}. This test evaluates whether the observed "
                    "group distributions differ overall; it does not identify which pair differs."
                )
            else:
                st.info("At least two groups with two or more trials each are needed for the overall Kruskal–Wallis test.")

            st.subheader("4. Pairwise comparisons")
            pair_rows = []
            valid_groups = {
                strategy: available.loc[
                    available.Protection_Strategy == strategy, stat_metric
                ].to_numpy(dtype=float)
                for strategy in order
            }
            raw_p = []
            pair_keys = []
            for a, b in combinations(order, 2):
                va, vb = valid_groups[a], valid_groups[b]
                if len(va) >= 2 and len(vb) >= 2:
                    test = scipy_stats.mannwhitneyu(va, vb, alternative="two-sided", method="auto")
                    pair_keys.append((a, b))
                    raw_p.append(float(test.pvalue))

            # Holm family-wise correction across the available pairwise tests.
            adjusted = [None] * len(raw_p)
            if raw_p:
                sorted_idx = np.argsort(raw_p)
                running_max = 0.0
                m = len(raw_p)
                for rank, idx in enumerate(sorted_idx):
                    candidate = min(1.0, (m - rank) * raw_p[idx])
                    running_max = max(running_max, candidate)
                    adjusted[idx] = running_max

            for idx, (a, b) in enumerate(pair_keys):
                va, vb = valid_groups[a], valid_groups[b]
                pair_rows.append({
                    "Comparison": f"{a} vs {b}",
                    "n A": len(va),
                    "n B": len(vb),
                    "Median A (g)": float(np.median(va)),
                    "Median B (g)": float(np.median(vb)),
                    "Raw p-value": raw_p[idx],
                    "Holm-adjusted p": adjusted[idx],
                })
            if pair_rows:
                pair_df = pd.DataFrame(pair_rows)
                st.dataframe(
                    pair_df, hide_index=True, use_container_width=True,
                    column_config={
                        "Median A (g)": st.column_config.NumberColumn(format="%.5f"),
                        "Median B (g)": st.column_config.NumberColumn(format="%.5f"),
                        "Raw p-value": st.column_config.NumberColumn(format="%.5g"),
                        "Holm-adjusted p": st.column_config.NumberColumn(format="%.5g"),
                    }
                )
                st.caption(
                    "Pairwise tests use two-sided Mann–Whitney U tests. Holm adjustment controls "
                    "family-wise error across the displayed pairwise comparisons. A p-value is not "
                    "a measure of practical importance."
                )
            else:
                st.info("Pairwise tests require at least two trials in each group being compared.")

            st.subheader("5. Download statistical results")
            csv_summary = summary_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download descriptive statistics (CSV)",
                data=csv_summary,
                file_name="seismiclab_statistical_summary.csv",
                mime="text/csv",
                key="download_stat_summary",
            )
            if pair_rows:
                st.download_button(
                    "Download pairwise test results (CSV)",
                    data=pair_df.to_csv(index=False).encode("utf-8"),
                    file_name="seismiclab_pairwise_tests.csv",
                    mime="text/csv",
                    key="download_stat_tests",
                )

            st.info(
                "**Interpretation caution:** the experiment groups have relatively few recorded trials. "
                "Confidence intervals and nonparametric tests are exploratory, and p-values may be "
                "unstable with small samples. Treat each CSV recording as a trial only where it is a "
                "genuinely separate run. This analysis does not establish full-scale engineering performance."
            )



with tab_optimizer:
    st.header("TMD Configuration Optimizer")
    st.write(
        "Rank the tested fixed TMD lengths using measured TOP-floor response. "
        "This is an empirical search over configurations in the dataset, not an ML prediction "
        "or an untested adaptive-control recommendation."
    )

    o1, o2, o3 = st.columns(3)
    opt_height = o1.selectbox(
        "Building height", heights, key="opt_height",
        format_func=lambda x: f"{x} storeys"
    )
    opt_intensities = sorted(
        metadata.loc[metadata.Building_Height_stories == opt_height,
                     "Earthquake_Intensity"].dropna().unique().tolist()
    )
    opt_intensity = o2.selectbox("Earthquake intensity", opt_intensities, key="opt_intensity")
    opt_bis_values = sorted(
        metadata.loc[
            (metadata.Building_Height_stories == opt_height) &
            (metadata.Earthquake_Intensity == opt_intensity),
            "BIS_Status"
        ].dropna().unique().tolist()
    )
    opt_bis = o3.selectbox(
        "Base isolation", opt_bis_values, key="opt_bis",
        format_func=lambda x: "With BIS" if x == "with_BIS" else "Without BIS"
    )

    opt_phase = st.selectbox(
        "Phase used for optimization",
        ["DURING_SCHEDULED", "ALL"],
        format_func=lambda x: "During scheduled shaking" if x == "DURING_SCHEDULED" else "Entire recording",
        key="opt_phase"
    )
    opt_metric = st.radio(
        "Optimization objective",
        ["Resultant_Dynamic_RMS_g", "Peak_Resultant_Dynamic_g"],
        horizontal=True,
        format_func=lambda x: "Minimize TOP resultant dynamic RMS (g)"
        if x == "Resultant_Dynamic_RMS_g"
        else "Minimize TOP peak resultant dynamic acceleration (g)",
        key="opt_metric"
    )

    opt_meta = metadata[
        (metadata.Building_Height_stories == opt_height) &
        (metadata.Earthquake_Intensity == opt_intensity) &
        (metadata.BIS_Status == opt_bis)
    ].copy()
    opt_rows = trial[
        trial.Source_File.isin(opt_meta.Source_File) &
        (trial.Sensor == "TOP") &
        (trial.Phase == opt_phase)
    ][["Source_File", opt_metric]].copy()
    opt_rows[opt_metric] = pd.to_numeric(opt_rows[opt_metric], errors="coerce")
    opt_rows = opt_rows.dropna(subset=[opt_metric]).merge(
        opt_meta[["Source_File", "TMD_Status", "TMD_Length_cm", "Trial"]],
        on="Source_File", how="left"
    )

    if opt_rows.empty:
        st.warning("No matching TOP sensor trial summaries are available.")
    else:
        opt_rows["Configuration"] = np.where(
            opt_rows["TMD_Status"] == "off",
            "TMD OFF",
            opt_rows["TMD_Length_cm"].astype(str) + " cm"
        )
        opt_summary = (
            opt_rows.groupby(["TMD_Status", "TMD_Length_cm", "Configuration"], dropna=False)[opt_metric]
            .agg(Mean="mean", SD="std", Trials="count", Median="median")
            .reset_index()
        )
        opt_summary["SE"] = opt_summary["SD"] / np.sqrt(opt_summary["Trials"].clip(lower=1))
        opt_summary["CI95"] = np.where(
            opt_summary["Trials"] > 1,
            1.96 * opt_summary["SE"],
            np.nan
        )
        opt_summary["CI_low"] = opt_summary["Mean"] - opt_summary["CI95"]
        opt_summary["CI_high"] = opt_summary["Mean"] + opt_summary["CI95"]

        # Put measured TMD OFF first, then sort tested lengths numerically.
        off_rows = opt_summary[opt_summary["TMD_Status"] == "off"].copy()
        length_rows = opt_summary[opt_summary["TMD_Status"] != "off"].copy()
        length_rows["Length_numeric"] = pd.to_numeric(length_rows["TMD_Length_cm"], errors="coerce")
        length_rows = length_rows.sort_values("Length_numeric")
        opt_summary = pd.concat([off_rows, length_rows], ignore_index=True)

        st.subheader("Measured response across tested TMD settings")
        fig_opt = px.scatter(
            opt_summary,
            x="TMD_Length_cm",
            y="Mean",
            error_y="CI95",
            text="Trials",
            title="Mean TOP response by tested TMD length (95% approximate CI)",
            labels={
                "TMD_Length_cm": "TMD length (cm)",
                "Mean": "Mean TOP acceleration (g)",
            },
            hover_data=["Configuration", "Trials", "SD", "Median"],
        )
        # Show TMD OFF as a separate horizontal reference.
        if not off_rows.empty:
            fig_opt.add_hline(
                y=float(off_rows.iloc[0]["Mean"]),
                line_dash="dash",
                annotation_text="TMD OFF baseline",
                annotation_position="top left",
            )
        fig_opt.update_layout(height=450)
        st.plotly_chart(fig_opt, use_container_width=True)

        st.subheader("Ranked tested configurations")
        ranked = length_rows.sort_values("Mean").copy()
        ranked.insert(0, "Rank", range(1, len(ranked) + 1))
        display_ranked = ranked[[
            "Rank", "Configuration", "Trials", "Mean", "SD", "Median", "CI_low", "CI_high"
        ]].rename(columns={
            "Configuration": "TMD setting",
            "Trials": "Trials (n)",
            "Mean": "Mean TOP response (g)",
            "SD": "SD (g)",
            "Median": "Median (g)",
            "CI_low": "95% CI low",
            "CI_high": "95% CI high",
        })
        st.dataframe(
            display_ranked, hide_index=True, use_container_width=True,
            column_config={
                "Mean TOP response (g)": st.column_config.NumberColumn(format="%.5f"),
                "SD (g)": st.column_config.NumberColumn(format="%.5f"),
                "Median (g)": st.column_config.NumberColumn(format="%.5f"),
                "95% CI low": st.column_config.NumberColumn(format="%.5f"),
                "95% CI high": st.column_config.NumberColumn(format="%.5f"),
            }
        )

        if not ranked.empty:
            best = ranked.iloc[0]
            st.success(
                f"Lowest measured mean response: {best['Configuration']} "
                f"({best['Mean']:.5f} g across {int(best['Trials'])} trial(s))."
            )
            if not off_rows.empty and float(off_rows.iloc[0]["Mean"]) != 0:
                baseline = float(off_rows.iloc[0]["Mean"])
                reduction = (baseline - float(best["Mean"])) / baseline * 100
                st.metric("Measured response change vs TMD OFF", f"{reduction:+.1f}%")
                st.caption(
                    "Positive reduction means lower mean TOP response than TMD OFF; "
                    "negative means higher response."
                )

        st.download_button(
            "Download TMD optimization results (CSV)",
            data=opt_summary.to_csv(index=False).encode("utf-8"),
            file_name="seismiclab_tmd_configuration_ranking.csv",
            mime="text/csv",
            key="download_tmd_optimizer",
        )
        st.info(
            "The 'best' setting is only the lowest mean among the tested lengths for the "
            "selected height, intensity, BIS state, phase, and metric. Trial counts may be small; "
            "overlapping confidence intervals and run-to-run variability matter. Do not treat "
            "this ranking as a validated controller setting or extrapolate beyond tested lengths."
        )


with tab_twin:
    st.subheader("Side-by-Side Building Response Comparison")
    st.write(
        "Select two recorded experiments and compare their building-response replays "
        "and measured sensor signals using the same phase, axis, sensor location, and time window."
    )

    twin_meta = metadata.copy()
    twin_meta["Experiment"] = twin_meta.apply(
        lambda r: (
            f"{int(r['Building_Height_stories'])}-storey | Intensity {int(r['Earthquake_Intensity'])} | "
            f"{'BIS' if r['BIS_Status'] == 'with_BIS' else 'No BIS'} | "
            f"{'TMD OFF' if r['TMD_Status'] == 'off' else str(r['TMD_Status']).replace('fixed_length_', '')} | "
            f"Trial {int(r['Trial'])} | {r['Source_File']}"
        ), axis=1
    )
    twin_meta = twin_meta.sort_values(
        ["Building_Height_stories", "Earthquake_Intensity", "BIS_Status", "TMD_Status", "Trial", "Source_File"]
    )
    source_options = twin_meta["Source_File"].tolist()
    source_labels = dict(zip(twin_meta["Source_File"], twin_meta["Experiment"]))

    pick_a, pick_b = st.columns(2)
    with pick_a:
        st.markdown("#### Experiment A")
        source_a = st.selectbox(
            "Recording A", source_options, index=0,
            format_func=lambda f: source_labels[f], key="twin_source_a"
        )
    with pick_b:
        st.markdown("#### Experiment B")
        default_b = min(1, len(source_options) - 1)
        source_b = st.selectbox(
            "Recording B", source_options, index=default_b,
            format_func=lambda f: source_labels[f], key="twin_source_b"
        )

    raw_a = load_raw(source_a).copy()
    raw_b = load_raw(source_b).copy()
    shared = pd.concat([raw_a, raw_b], ignore_index=True)
    phase_options = ["ALL"] + sorted(shared["Phase_Scheduled"].dropna().astype(str).unique().tolist())
    controls = st.columns(4)
    with controls[0]:
        twin_phase = st.selectbox("Compare phase", phase_options, index=0, key="twin_compare_phase")
    with controls[1]:
        axis = st.selectbox("Acceleration axis", ["X", "Y", "Z"], index=0, key="twin_compare_axis")
    with controls[2]:
        sensor_choice = st.radio("Sensor location", ["TOP", "BASE"], horizontal=True, key="twin_compare_sensor")
    max_available = min(
        float(pd.to_numeric(raw_a["Elapsed_Time_s"], errors="coerce").max()),
        float(pd.to_numeric(raw_b["Elapsed_Time_s"], errors="coerce").max())
    )
    with controls[3]:
        duration = st.slider(
            "Shared replay duration (s)", min_value=0.5,
            max_value=max(0.5, round(max_available, 1)),
            value=min(max(0.5, round(max_available, 1)), 8.0),
            step=0.5, key="twin_compare_duration"
        )
    replay_speed = st.select_slider(
        "Playback speed", options=[0.5, 1.0, 1.5, 2.0], value=1.0,
        format_func=lambda x: f"{x:g}×", key="twin_compare_speed"
    )

    def prepare_twin_recording(data):
        d = data.copy()
        if twin_phase != "ALL":
            d = d[d["Phase_Scheduled"].astype(str) == twin_phase].copy()
        d["Elapsed_Time_s"] = pd.to_numeric(d["Elapsed_Time_s"], errors="coerce")
        d = d[d["Elapsed_Time_s"] <= duration].sort_values("Elapsed_Time_s")
        return d.dropna(subset=["Elapsed_Time_s"])

    def make_replay_figure(data, label):
        signal_col = f"{sensor_choice.title()}_{axis}_g"
        d = prepare_twin_recording(data)
        if d.empty or signal_col not in d:
            return None, d
        replay = d.iloc[::max(1, int(np.ceil(len(d) / 100)))].copy()
        if len(replay) > 100:
            replay = replay.iloc[:100]
        signal = pd.to_numeric(replay[signal_col], errors="coerce").fillna(0).to_numpy()
        dynamic = signal - float(np.median(signal))
        peak = float(np.max(np.abs(dynamic))) if len(dynamic) else 0.0
        normalized = dynamic / peak if peak > 1e-12 else np.zeros_like(dynamic)
        n_storeys = int(d["Building_Height_stories"].iloc[0])
        tmd_on = str(d["TMD_Status"].iloc[0]).lower() != "off"
        floor_levels = np.arange(n_storeys + 1, dtype=float)
        times = replay["Elapsed_Time_s"].to_numpy()
        sway_scale = 0.85
        first_x = sway_scale * normalized[0] * (floor_levels / max(1, n_storeys)) ** 1.5
        fig = go.Figure(data=[
            go.Scatter(x=first_x, y=floor_levels, mode="lines+markers",
                       line=dict(width=7), marker=dict(size=9), name="Frame"),
            go.Scatter(x=[first_x[-1]], y=[floor_levels[-1]], mode="markers+text",
                       marker=dict(size=14), text=["TOP sensor"], textposition="top center",
                       name="TOP sensor"),
            go.Scatter(x=[first_x[-1] + 0.32] if tmd_on else [],
                       y=[floor_levels[-1] - 0.3] if tmd_on else [],
                       mode="markers+text", marker=dict(size=12, symbol="diamond"),
                       text=["TMD"] if tmd_on else [], textposition="middle right", name="TMD"),
        ])
        frames = []
        for k, response in enumerate(normalized):
            x = sway_scale * response * (floor_levels / max(1, n_storeys)) ** 1.5
            frames.append(go.Frame(
                name=str(k),
                data=[
                    go.Scatter(x=x, y=floor_levels),
                    go.Scatter(x=[x[-1]], y=[floor_levels[-1]]),
                    go.Scatter(x=[x[-1] + 0.32] if tmd_on else [],
                               y=[floor_levels[-1] - 0.3] if tmd_on else []),
                ],
                traces=[0, 1, 2],
                layout=go.Layout(title_text=f"{label} — t={times[k]:.2f} s | {signal[k]:.4f} g")
            ))
        fig.frames = frames
        fig.update_layout(
            title=f"{label} — t={times[0]:.2f} s",
            height=440,
            xaxis=dict(title="Illustrative lateral sway (schematic units)", range=[-1.5, 1.5]),
            yaxis=dict(title="Storey level", tickmode="array", tickvals=floor_levels,
                       ticktext=["BASE"] + [f"Floor {i}" for i in range(1, n_storeys + 1)],
                       range=[-0.5, n_storeys + 0.8]),
            showlegend=False, margin=dict(l=10, r=10, t=65, b=25),
            updatemenus=[dict(
                type="buttons", showactive=False, x=0.02, y=1.15,
                buttons=[
                    dict(label="▶ Play", method="animate",
                         args=[None, {"frame": {"duration": int(100 / replay_speed), "redraw": True},
                                      "fromcurrent": True, "transition": {"duration": 0}}]),
                    dict(label="Ⅱ Pause", method="animate",
                         args=[[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False},
                                        "transition": {"duration": 0}}]),
                ])],
            sliders=[dict(
                active=0, x=0.12, y=1.15, len=0.84,
                currentvalue={"prefix": "Frame "},
                steps=[dict(method="animate", label=str(k),
                            args=[[str(k)], {"mode": "immediate",
                                             "frame": {"duration": 0, "redraw": True},
                                             "transition": {"duration": 0}}])
                       for k in range(len(frames))]
            )]
        )
        return fig, d

    fig_a, data_a = make_replay_figure(raw_a, "Experiment A")
    fig_b, data_b = make_replay_figure(raw_b, "Experiment B")
    if fig_a is None or fig_b is None:
        st.warning("One or both selected recordings have no samples in the selected phase/time window.")
    else:
        # Build one Plotly animation with both buildings in the same frame sequence.
        # A single slider/playhead guarantees both experiments use the exact same elapsed time.
        signal_col = f"{sensor_choice.title()}_{axis}_g"
        a_sig = data_a[["Elapsed_Time_s", signal_col]].dropna().sort_values("Elapsed_Time_s")
        b_sig = data_b[["Elapsed_Time_s", signal_col]].dropna().sort_values("Elapsed_Time_s")
        start_time = max(float(a_sig["Elapsed_Time_s"].min()), float(b_sig["Elapsed_Time_s"].min()))
        end_time = min(float(a_sig["Elapsed_Time_s"].max()), float(b_sig["Elapsed_Time_s"].max()))
        if end_time <= start_time:
            st.warning("The two recordings do not have an overlapping elapsed-time interval.")
        else:
            frame_times = np.linspace(start_time, end_time, 60)
            def interpolate_signal(frame_data):
                return np.interp(
                    frame_times,
                    frame_data["Elapsed_Time_s"].to_numpy(dtype=float),
                    pd.to_numeric(frame_data[signal_col], errors="coerce").to_numpy(dtype=float)
                )
            values_a = interpolate_signal(a_sig)
            values_b = interpolate_signal(b_sig)
            dyn_a = values_a - float(np.median(values_a))
            dyn_b = values_b - float(np.median(values_b))
            peak_a_norm = max(float(np.max(np.abs(dyn_a))), 1e-12)
            peak_b_norm = max(float(np.max(np.abs(dyn_b))), 1e-12)
            norm_a, norm_b = dyn_a / peak_a_norm, dyn_b / peak_b_norm
            floors_a = np.arange(int(data_a["Building_Height_stories"].iloc[0]) + 1, dtype=float)
            floors_b = np.arange(int(data_b["Building_Height_stories"].iloc[0]) + 1, dtype=float)
            tmd_a = str(data_a["TMD_Status"].iloc[0]).lower() != "off"
            tmd_b = str(data_b["TMD_Status"].iloc[0]).lower() != "off"

            def offsets(response, floors):
                return 0.85 * response * (floors / max(1, floors[-1])) ** 1.5
            x_a0, x_b0 = offsets(norm_a[0], floors_a), offsets(norm_b[0], floors_b)
            sync_fig = make_subplots(
                rows=1, cols=2, subplot_titles=("Experiment A", "Experiment B"),
                horizontal_spacing=0.12
            )
            sync_fig.add_trace(go.Scatter(x=x_a0, y=floors_a, mode="lines+markers",
                                          line=dict(width=7), marker=dict(size=9), name="A frame"), row=1, col=1)
            sync_fig.add_trace(go.Scatter(x=[x_a0[-1]], y=[floors_a[-1]], mode="markers+text",
                                          marker=dict(size=14), text=["TOP"], textposition="top center",
                                          name="A TOP"), row=1, col=1)
            sync_fig.add_trace(go.Scatter(x=[x_a0[-1]+0.3] if tmd_a else [],
                                          y=[floors_a[-1]-0.3] if tmd_a else [],
                                          mode="markers", marker=dict(size=12, symbol="diamond"),
                                          name="A TMD"), row=1, col=1)
            sync_fig.add_trace(go.Scatter(x=x_b0, y=floors_b, mode="lines+markers",
                                          line=dict(width=7), marker=dict(size=9), name="B frame"), row=1, col=2)
            sync_fig.add_trace(go.Scatter(x=[x_b0[-1]], y=[floors_b[-1]], mode="markers+text",
                                          marker=dict(size=14), text=["TOP"], textposition="top center",
                                          name="B TOP"), row=1, col=2)
            sync_fig.add_trace(go.Scatter(x=[x_b0[-1]+0.3] if tmd_b else [],
                                          y=[floors_b[-1]-0.3] if tmd_b else [],
                                          mode="markers", marker=dict(size=12, symbol="diamond"),
                                          name="B TMD"), row=1, col=2)
            sync_frames = []
            for k, elapsed in enumerate(frame_times):
                xa, xb = offsets(norm_a[k], floors_a), offsets(norm_b[k], floors_b)
                sync_frames.append(go.Frame(
                    name=str(k),
                    data=[
                        go.Scatter(x=xa, y=floors_a),
                        go.Scatter(x=[xa[-1]], y=[floors_a[-1]]),
                        go.Scatter(x=[xa[-1]+0.3] if tmd_a else [], y=[floors_a[-1]-0.3] if tmd_a else []),
                        go.Scatter(x=xb, y=floors_b),
                        go.Scatter(x=[xb[-1]], y=[floors_b[-1]]),
                        go.Scatter(x=[xb[-1]+0.3] if tmd_b else [], y=[floors_b[-1]-0.3] if tmd_b else []),
                    ],
                    traces=[0,1,2,3,4,5],
                    layout=go.Layout(annotations=[dict(text=f"Elapsed time: {elapsed:.3f} s", x=0.5, y=1.08, xref="paper", yref="paper", showarrow=False, font=dict(size=13))])
                ))
            sync_fig.frames = sync_frames
            sync_fig.update_xaxes(title_text="Illustrative lateral sway", range=[-1.5,1.5])
            sync_fig.update_yaxes(title_text="Storey level", range=[-0.5,max(len(floors_a),len(floors_b))-0.2])
            sync_fig.update_layout(
                height=650,
                margin=dict(l=35, r=25, t=165, b=55),
                showlegend=False,
                updatemenus=[dict(
                    type="buttons", showactive=False,
                    x=0.02, y=1.30, xanchor="left", yanchor="top",
                    direction="left", pad=dict(r=8, t=0, b=0),
                    buttons=[
                        dict(label="▶ Play both", method="animate",
                             args=[None, {"frame": {"duration": int(100/replay_speed), "redraw": True},
                                          "fromcurrent": True, "transition": {"duration": 0}}]),
                        dict(label="Ⅱ Pause both", method="animate",
                             args=[[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False},
                                            "transition": {"duration": 0}}])
                    ])],
                sliders=[dict(
                    active=0, x=0.02, y=1.12, len=0.96,
                    xanchor="left", yanchor="top",
                    currentvalue={"prefix": "Shared elapsed time: ", "font": {"size": 12}},
                    steps=[dict(
                        method="animate",
                        label=f"{t:.1f}s" if k % 10 == 0 or k == len(frame_times)-1 else "",
                        args=[[str(k)], {"mode": "immediate",
                                         "frame": {"duration": 0, "redraw": True},
                                         "transition": {"duration": 0}}]
                    ) for k, t in enumerate(frame_times)]
                )]
            )
            st.markdown("#### Synchronized building replay")
            st.caption("Use Play both / Pause both, or move the shared timeline slider. Both buildings advance together.")
            st.plotly_chart(sync_fig, use_container_width=True, key="twin_synchronized_replay", config={"responsive": True})

        trace_a, trace_b = st.columns(2)
        with trace_a:
            st.markdown("#### Experiment A — Measured signal")
            f_a = px.line(data_a, x="Elapsed_Time_s", y=signal_col,
                          labels={"Elapsed_Time_s": "Elapsed time (s)", signal_col: "Acceleration (g)"})
            f_a.update_layout(height=300, margin=dict(l=10, r=10, t=25, b=20))
            st.plotly_chart(f_a, use_container_width=True, key="twin_signal_a")
        with trace_b:
            st.markdown("#### Experiment B — Measured signal")
            f_b = px.line(data_b, x="Elapsed_Time_s", y=signal_col,
                          labels={"Elapsed_Time_s": "Elapsed time (s)", signal_col: "Acceleration (g)"})
            f_b.update_layout(height=300, margin=dict(l=10, r=10, t=25, b=20))
            st.plotly_chart(f_b, use_container_width=True, key="twin_signal_b")

        def twin_stats(d):
            values = pd.to_numeric(d[signal_col], errors="coerce").dropna()
            centered = values - values.median()
            return len(values), float(centered.abs().max()), float(np.sqrt(np.mean(centered ** 2)))

        n_a, peak_a, rms_a = twin_stats(data_a)
        n_b, peak_b, rms_b = twin_stats(data_b)
        st.subheader("Side-by-side signal summary")
        summary = pd.DataFrame([
            {"Measure": "Samples", "Experiment A": n_a, "Experiment B": n_b},
            {"Measure": "Peak absolute dynamic acceleration (g)", "Experiment A": peak_a, "Experiment B": peak_b},
            {"Measure": "Centered RMS acceleration (g)", "Experiment A": rms_a, "Experiment B": rms_b},
        ])
        st.dataframe(summary, use_container_width=True, hide_index=True)
        if rms_a > 0:
            st.metric("Experiment B RMS change vs A", f"{(rms_b-rms_a)/rms_a*100:+.1f}%")
        st.caption(
            "The sway in each replay is independently normalized and exaggerated for visual comparison. "
            "It is not measured displacement, inter-storey drift, or a structural simulation. "
            "The two measured signal charts use the same axis, sensor location, phase, and time window."
        )
        downloads = st.columns(2)
        with downloads[0]:
            st.download_button(
                "Download Experiment A samples", data_a.to_csv(index=False).encode("utf-8"),
                file_name=f"seismiclab_A_{Path(source_a).stem}.csv", mime="text/csv",
                key="download_twin_A"
            )
        with downloads[1]:
            st.download_button(
                "Download Experiment B samples", data_b.to_csv(index=False).encode("utf-8"),
                file_name=f"seismiclab_B_{Path(source_b).stem}.csv", mime="text/csv",
                key="download_twin_B"
            )


with tab_predict:
    st.subheader("Experimental Response Predictor")
    st.write(
        "Estimate the expected TOP sensor response for a proposed building and protection configuration. "
        "The model is trained from the recorded trial-level experimental summaries included with this project."
    )
    st.info(
        "These are data-driven estimates within the tested experiment range—not engineering predictions "
        "for full-scale buildings and not outputs from the ESP32/servo controller."
    )

    target_label = st.selectbox(
        "Predicted response",
        ["Resultant dynamic RMS acceleration (g)", "Peak resultant dynamic acceleration (g)"],
        key="predict_target"
    )
    target_col = (
        "Resultant_Dynamic_RMS_g"
        if target_label.startswith("Resultant dynamic RMS")
        else "Peak_Resultant_Dynamic_g"
    )
    phase_for_model = st.selectbox(
        "Training phase",
        ["ALL", "DURING_SCHEDULED"],
        key="predict_phase"
    )

    model_data = trial.copy()
    model_data = model_data[
        (model_data["Sensor"].astype(str).str.upper() == "TOP") &
        (model_data["Phase"].astype(str) == phase_for_model)
    ].copy()
    feature_cols = [
        "Building_Height_stories", "Earthquake_Intensity",
        "BIS_Status", "TMD_Status", "TMD_Length_cm"
    ]
    for col in ["Building_Height_stories", "Earthquake_Intensity", "TMD_Length_cm", target_col]:
        if col in model_data:
            model_data[col] = pd.to_numeric(model_data[col], errors="coerce")
    model_data["TMD_Length_cm"] = model_data["TMD_Length_cm"].fillna(0)
    model_data = model_data.dropna(subset=feature_cols + [target_col])
    model_data = model_data[np.isfinite(model_data[target_col])]

    if len(model_data) < 12 or model_data["TMD_Status"].nunique() < 1:
        st.warning(
            f"Not enough usable TOP trial summaries to train this model for phase {phase_for_model}. "
            f"Available records: {len(model_data)}."
        )
    else:
        numeric_features = ["Building_Height_stories", "Earthquake_Intensity", "TMD_Length_cm"]
        categorical_features = ["BIS_Status", "TMD_Status"]
        preprocessor = ColumnTransformer(
            transformers=[
                ("numeric", "passthrough", numeric_features),
                ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ]
        )
        model = Pipeline(steps=[
            ("preprocess", preprocessor),
            ("regressor", ExtraTreesRegressor(
                n_estimators=300, min_samples_leaf=2, random_state=42,
                max_features=1.0, n_jobs=-1
            ))
        ])
        X = model_data[feature_cols]
        y = model_data[target_col].astype(float)
        model.fit(X, y)

        st.markdown("#### Choose experimental parameters")
        p1, p2, p3 = st.columns(3)
        heights_available = sorted(model_data["Building_Height_stories"].dropna().astype(int).unique().tolist())
        intensities_available = sorted(model_data["Earthquake_Intensity"].dropna().astype(int).unique().tolist())
        with p1:
            pred_height = st.selectbox(
                "Building height (storeys)", heights_available,
                key="predict_height"
            )
        with p2:
            pred_intensity = st.selectbox(
                "Earthquake intensity", intensities_available,
                key="predict_intensity"
            )
        with p3:
            bis_options = sorted(model_data["BIS_Status"].dropna().astype(str).unique().tolist())
            pred_bis = st.selectbox(
                "Base isolation", bis_options,
                format_func=lambda x: "With BIS" if x == "with_BIS" else "Without BIS",
                key="predict_bis"
            )

        p4, p5 = st.columns(2)
        with p4:
            tmd_options = sorted(model_data["TMD_Status"].dropna().astype(str).unique().tolist())
            pred_tmd = st.selectbox(
                "TMD configuration", tmd_options,
                format_func=lambda x: "TMD OFF" if x == "off" else x.replace("fixed_length_", "Fixed length "),
                key="predict_tmd"
            )
        available_lengths = sorted(
            pd.to_numeric(
                model_data.loc[model_data["TMD_Status"] != "off", "TMD_Length_cm"],
                errors="coerce"
            ).dropna().unique().tolist()
        )
        with p5:
            if pred_tmd == "off" or not available_lengths:
                pred_length = 0.0
                st.number_input("TMD length (cm)", value=0.0, disabled=True, key="predict_length_off")
            else:
                pred_length = st.select_slider(
                    "TMD length (cm)", options=available_lengths,
                    value=available_lengths[0], key="predict_length"
                )

        input_row = pd.DataFrame([{
            "Building_Height_stories": int(pred_height),
            "Earthquake_Intensity": int(pred_intensity),
            "BIS_Status": pred_bis,
            "TMD_Status": pred_tmd,
            "TMD_Length_cm": float(pred_length),
        }], columns=feature_cols)
        predicted = float(model.predict(input_row)[0])
        st.markdown("#### Predicted TOP response")
        st.metric(target_label, f"{predicted:.5f} g")
        st.caption(
            f"Model trained on {len(model_data)} TOP trial-summary records from the {phase_for_model} phase. "
            "TMD OFF is represented by a length of 0 cm."
        )

        # Cross-validation is a diagnostic, not a guarantee for a new experiment.
        if len(model_data) >= 20:
            try:
                cv = cross_val_score(
                    model, X, y, cv=min(5, max(2, len(model_data) // 10)),
                    scoring="r2", n_jobs=1
                )
                c1, c2, c3 = st.columns(3)
                c1.metric("Cross-validation mean R²", f"{np.mean(cv):.3f}")
                c2.metric("CV standard deviation", f"{np.std(cv):.3f}")
                c3.metric("Training records", str(len(model_data)))
            except Exception as exc:
                st.caption(f"Cross-validation diagnostic unavailable: {exc}")

        st.markdown("#### Compare predicted configurations")
        compare_rows = []
        for b in bis_options:
            for t in tmd_options:
                lengths = [0.0] if t == "off" else available_lengths
                for length in lengths:
                    candidate = pd.DataFrame([{
                        "Building_Height_stories": int(pred_height),
                        "Earthquake_Intensity": int(pred_intensity),
                        "BIS_Status": b,
                        "TMD_Status": t,
                        "TMD_Length_cm": float(length),
                    }], columns=feature_cols)
                    compare_rows.append({
                        "Base isolation": "With BIS" if b == "with_BIS" else "Without BIS",
                        "TMD": "OFF" if t == "off" else t.replace("fixed_length_", "Fixed "),
                        "TMD length (cm)": length,
                        "Predicted response (g)": float(model.predict(candidate)[0]),
                    })
        comparison = pd.DataFrame(compare_rows).sort_values("Predicted response (g)")
        st.dataframe(
            comparison, hide_index=True, use_container_width=True,
            column_config={
                "Predicted response (g)": st.column_config.NumberColumn(format="%.5f"),
                "TMD length (cm)": st.column_config.NumberColumn(format="%.1f"),
            }
        )
        st.download_button(
            "Download predicted configuration comparison (CSV)",
            data=comparison.to_csv(index=False).encode("utf-8"),
            file_name="seismiclab_predicted_configurations.csv",
            mime="text/csv",
            key="download_predictive_comparison"
        )
        st.warning(
            "Use predictions only for configurations represented by the experimental dataset. "
            "The model may be less reliable for sparse combinations, and cross-validation on a small "
            "experimental dataset does not establish real-world structural validity."
        )

