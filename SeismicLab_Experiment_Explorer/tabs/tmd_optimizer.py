def render_tab(tab):
    from shared_state import (st, pd, px, go, make_subplots, Path, np, scipy_stats, combinations, ColumnTransformer, ExtraTreesRegressor, Pipeline, OneHotEncoder, cross_val_score, trial, phase, metadata, heights, height, intensity, bis, tmd, load_raw)
    with tab:
        st.info(
            "**What this tab does:** Rank the TMD lengths that were actually tested for the selected "
            "building, earthquake intensity and BIS state. It uses measured TOP response to identify "
            "the lowest-response tested setting; it does not predict untested lengths or control the servo."
        )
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
