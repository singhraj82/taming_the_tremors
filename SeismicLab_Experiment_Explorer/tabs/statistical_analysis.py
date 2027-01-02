def render_tab(tab):
    from shared_state import (st, pd, px, go, make_subplots, Path, np, scipy_stats, combinations, ColumnTransformer, ExtraTreesRegressor, Pipeline, OneHotEncoder, cross_val_score, trial, phase, metadata, heights, height, intensity, bis, tmd, load_raw)
    with tab:
        st.info(
            "**What this tab does:** Assess trial-to-trial variability and whether measured response "
            "differences between protection strategies are statistically distinguishable. It provides "
            "descriptive statistics, confidence intervals, distribution plots, Kruskal–Wallis and "
            "Holm-adjusted pairwise Mann–Whitney tests. Results are exploratory when trial counts are small."
        )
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
