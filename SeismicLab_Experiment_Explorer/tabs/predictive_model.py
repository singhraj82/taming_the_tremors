def render_tab(tab):
    from shared_state import (
        st, pd, np, ColumnTransformer, ExtraTreesRegressor, Pipeline,
        OneHotEncoder, cross_val_score, trial
    )

    with tab:
        st.info(
            "**What this tab does:** Train regression models from historical TOP sensor trial summaries "
            "to estimate RMS and peak acceleration for selected building and BIS/TMD parameters. It also "
            "compares candidate configurations with a predicted No BIS + No TMD baseline. Predictions are "
            "experimental estimates, not full-scale engineering results or real-time controller outputs."
        )
        st.subheader("Experimental Response Predictor")
        st.write(
            "Estimate both TOP vibration metrics for a proposed building and protection configuration, "
            "then compare the estimates with the No BIS + No TMD baseline."
        )
        st.info(
            "These are data-driven estimates from the recorded model-building experiments. "
            "They are not full-scale engineering predictions or outputs from the ESP32/servo controller."
        )

        phase_for_model = st.selectbox(
            "Training phase", ["ALL", "DURING_SCHEDULED"], key="predict_phase"
        )

        feature_cols = [
            "Building_Height_stories", "Earthquake_Intensity",
            "BIS_Status", "TMD_Status", "TMD_Length_cm"
        ]
        target_cols = {
            "RMS": "Resultant_Dynamic_RMS_g",
            "Peak": "Peak_Resultant_Dynamic_g",
        }

        model_data = trial.copy()
        model_data = model_data[
            (model_data["Sensor"].astype(str).str.upper() == "TOP") &
            (model_data["Phase"].astype(str) == phase_for_model)
        ].copy()

        for col in [
            "Building_Height_stories", "Earthquake_Intensity", "TMD_Length_cm",
            target_cols["RMS"], target_cols["Peak"]
        ]:
            model_data[col] = pd.to_numeric(model_data[col], errors="coerce")
        model_data["TMD_Length_cm"] = model_data["TMD_Length_cm"].fillna(0.0)
        model_data = model_data.dropna(
            subset=feature_cols + [target_cols["RMS"], target_cols["Peak"]]
        )
        model_data = model_data[
            np.isfinite(model_data[target_cols["RMS"]]) &
            np.isfinite(model_data[target_cols["Peak"]])
        ]

        if len(model_data) < 12:
            st.warning(
                f"Not enough usable TOP trial summaries to train the two response models "
                f"for phase {phase_for_model}. Available records: {len(model_data)}."
            )
            return

        numeric_features = [
            "Building_Height_stories", "Earthquake_Intensity", "TMD_Length_cm"
        ]
        categorical_features = ["BIS_Status", "TMD_Status"]

        def build_model():
            preprocessor = ColumnTransformer(transformers=[
                ("numeric", "passthrough", numeric_features),
                ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ])
            return Pipeline(steps=[
                ("preprocess", preprocessor),
                ("regressor", ExtraTreesRegressor(
                    n_estimators=300, min_samples_leaf=2, random_state=42,
                    max_features=1.0, n_jobs=-1
                ))
            ])

        X = model_data[feature_cols]
        y_rms = model_data[target_cols["RMS"]].astype(float)
        y_peak = model_data[target_cols["Peak"]].astype(float)

        rms_model = build_model().fit(X, y_rms)
        peak_model = build_model().fit(X, y_peak)

        st.markdown("#### Choose experimental parameters")
        p1, p2, p3 = st.columns(3)
        heights_available = sorted(model_data["Building_Height_stories"].dropna().astype(int).unique().tolist())
        intensities_available = sorted(model_data["Earthquake_Intensity"].dropna().astype(int).unique().tolist())
        bis_options = sorted(model_data["BIS_Status"].dropna().astype(str).unique().tolist())
        tmd_options = sorted(model_data["TMD_Status"].dropna().astype(str).unique().tolist())

        with p1:
            pred_height = st.selectbox(
                "Building height (storeys)", heights_available, key="predict_height"
            )
        with p2:
            pred_intensity = st.selectbox(
                "Earthquake intensity", intensities_available, key="predict_intensity"
            )
        with p3:
            pred_bis = st.selectbox(
                "Base isolation", bis_options,
                format_func=lambda x: "With BIS" if x == "with_BIS" else "Without BIS",
                key="predict_bis"
            )

        p4, p5 = st.columns(2)
        available_lengths = sorted(
            pd.to_numeric(
                model_data.loc[model_data["TMD_Status"] != "off", "TMD_Length_cm"],
                errors="coerce"
            ).dropna().unique().tolist()
        )
        with p4:
            pred_tmd = st.selectbox(
                "TMD configuration", tmd_options,
                format_func=lambda x: "TMD OFF" if x == "off"
                else x.replace("fixed_length_", "Fixed length "),
                key="predict_tmd"
            )
        with p5:
            if pred_tmd == "off" or not available_lengths:
                pred_length = 0.0
                st.number_input(
                    "TMD length (cm)", value=0.0, disabled=True, key="predict_length_off"
                )
            else:
                pred_length = st.select_slider(
                    "TMD length (cm)", options=available_lengths,
                    value=available_lengths[0], key="predict_length"
                )

        def make_input(bis_state, tmd_state, length):
            return pd.DataFrame([{
                "Building_Height_stories": int(pred_height),
                "Earthquake_Intensity": int(pred_intensity),
                "BIS_Status": bis_state,
                "TMD_Status": tmd_state,
                "TMD_Length_cm": float(length),
            }], columns=feature_cols)

        selected_input = make_input(pred_bis, pred_tmd, pred_length)
        predicted_rms = max(0.0, float(rms_model.predict(selected_input)[0]))
        predicted_peak = max(0.0, float(peak_model.predict(selected_input)[0]))

        # Baseline is predicted for the same building height, intensity, and phase,
        # changing only the protection configuration to No BIS + No TMD.
        no_bis = next((value for value in bis_options if value != "with_BIS"), None)
        if no_bis is None:
            no_bis = "without_BIS" if "without_BIS" in model_data["BIS_Status"].values else None
        baseline_available = (no_bis is not None and "off" in tmd_options)
        if baseline_available:
            baseline_input = make_input(no_bis, "off", 0.0)
            baseline_rms = max(0.0, float(rms_model.predict(baseline_input)[0]))
            baseline_peak = max(0.0, float(peak_model.predict(baseline_input)[0]))
        else:
            baseline_rms = baseline_peak = np.nan

        st.markdown("#### Predicted TOP response")
        m1, m2 = st.columns(2)
        m1.metric("Resultant dynamic RMS acceleration", f"{predicted_rms:.5f} g")
        m2.metric("Peak resultant dynamic acceleration", f"{predicted_peak:.5f} g")

        if baseline_available and baseline_rms > 1e-12:
            rms_reduction = (baseline_rms - predicted_rms) / baseline_rms * 100.0
            st.metric(
                "Predicted RMS reduction vs No BIS + No TMD",
                f"{rms_reduction:+.1f}%",
                help="Positive means the selected configuration is predicted to reduce RMS acceleration; negative means it is predicted to increase it."
            )
            st.caption(
                f"Same-height/intensity baseline prediction: RMS {baseline_rms:.5f} g; "
                f"peak {baseline_peak:.5f} g. Baseline uses No BIS + TMD OFF."
            )
        else:
            st.warning(
                "A No BIS + No TMD baseline is not available in the training data for this phase, "
                "so percentage reduction cannot be calculated reliably."
            )

        st.caption(
            f"Both models were trained on {len(model_data)} TOP trial-summary records "
            f"from the {phase_for_model} phase. TMD OFF is represented by a length of 0 cm."
        )

        st.markdown("#### Model evaluation")
        if len(model_data) >= 20:
            try:
                folds = min(5, max(2, len(model_data) // 10))
                cv_rms = cross_val_score(
                    build_model(), X, y_rms, cv=folds, scoring="r2", n_jobs=1
                )
                cv_peak = cross_val_score(
                    build_model(), X, y_peak, cv=folds, scoring="r2", n_jobs=1
                )
                eval_cols = st.columns(3)
                eval_cols[0].metric("RMS cross-validation R²", f"{np.mean(cv_rms):.3f}")
                eval_cols[1].metric("Peak cross-validation R²", f"{np.mean(cv_peak):.3f}")
                eval_cols[2].metric("Training records", str(len(model_data)))
                st.caption(
                    f"CV standard deviation — RMS: {np.std(cv_rms):.3f}; "
                    f"Peak: {np.std(cv_peak):.3f}."
                )
            except Exception as exc:
                st.caption(f"Cross-validation diagnostic unavailable: {exc}")

        st.markdown("#### Compare predicted protection configurations")
        compare_rows = []
        for bis_state in bis_options:
            for tmd_state in tmd_options:
                candidate_lengths = [0.0] if tmd_state == "off" else available_lengths
                for length in candidate_lengths:
                    candidate = make_input(bis_state, tmd_state, length)
                    candidate_rms = max(0.0, float(rms_model.predict(candidate)[0]))
                    candidate_peak = max(0.0, float(peak_model.predict(candidate)[0]))
                    reduction = (
                        (baseline_rms - candidate_rms) / baseline_rms * 100.0
                        if baseline_available and baseline_rms > 1e-12 else np.nan
                    )
                    compare_rows.append({
                        "Base isolation": "With BIS" if bis_state == "with_BIS" else "Without BIS",
                        "TMD": "OFF" if tmd_state == "off"
                        else tmd_state.replace("fixed_length_", "Fixed "),
                        "TMD length (cm)": float(length),
                        "Predicted RMS (g)": candidate_rms,
                        "Predicted peak (g)": candidate_peak,
                        "RMS reduction vs baseline (%)": reduction,
                    })

        comparison = pd.DataFrame(compare_rows).sort_values("Predicted RMS (g)")
        st.dataframe(
            comparison, hide_index=True, use_container_width=True,
            column_config={
                "TMD length (cm)": st.column_config.NumberColumn(format="%.1f"),
                "Predicted RMS (g)": st.column_config.NumberColumn(format="%.5f"),
                "Predicted peak (g)": st.column_config.NumberColumn(format="%.5f"),
                "RMS reduction vs baseline (%)": st.column_config.NumberColumn(format="%.1f%%"),
            }
        )
        if not comparison.empty:
            best = comparison.iloc[0]
            st.success(
                f"Lowest predicted RMS among listed tested configurations: "
                f"{best['Base isolation']} + TMD {best['TMD']} "
                f"({best['Predicted RMS (g)']:.5f} g RMS; "
                f"{best['Predicted peak (g)']:.5f} g peak)."
            )
        st.download_button(
            "Download predicted configuration comparison (CSV)",
            data=comparison.to_csv(index=False).encode("utf-8"),
            file_name="seismiclab_predicted_configurations.csv",
            mime="text/csv",
            key="download_predictive_comparison"
        )
        st.warning(
            "Predictions are experimental estimates. Use only parameter combinations represented "
            "in the dataset; sparse combinations may be less reliable. The baseline comparison is "
            "a model-to-model estimate, not a measured percentage reduction. Cross-validation does "
            "not establish full-scale structural validity."
        )
