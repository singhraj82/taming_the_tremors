def render_tab(tab):
    from shared_state import (st, pd, px, go, make_subplots, Path, np, scipy_stats, combinations, ColumnTransformer, ExtraTreesRegressor, Pipeline, OneHotEncoder, cross_val_score, trial, phase, metadata, height, intensity, bis, tmd, load_raw)
    with tab:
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
