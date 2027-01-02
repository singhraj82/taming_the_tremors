def render_tab(tab):
    from shared_state import (st, pd, px, go, make_subplots, Path, np, scipy_stats, combinations, ColumnTransformer, ExtraTreesRegressor, Pipeline, OneHotEncoder, cross_val_score, trial, phase, metadata, height, intensity, bis, tmd, load_raw)
    with tab:
        st.info(
            "**What this tab does:** Explore the measured experiment summaries for the building "
            "configuration selected in the sidebar. Review trial-level RMS and peak acceleration, "
            "compare BASE and TOP responses, inspect scheduled phases, and open an individual raw recording."
        )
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
