def render_tab(tab):
    from shared_state import (st, pd, px, go, make_subplots, Path, np, scipy_stats, combinations, ColumnTransformer, ExtraTreesRegressor, Pipeline, OneHotEncoder, cross_val_score, trial, phase, metadata, heights, height, intensity, bis, tmd, load_raw)
    with tab:
        st.info(
            "**What this tab does:** Compare No BIS/No TMD, BIS only, TMD only, and BIS + TMD "
            "under matched building height and earthquake intensity. It summarizes measured response "
            "and shows the change relative to the unprotected baseline. Comparisons depend on available trials."
        )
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
