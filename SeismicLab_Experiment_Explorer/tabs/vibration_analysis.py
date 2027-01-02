def render_tab(tab):
    from shared_state import (st, pd, px, go, make_subplots, Path, np, scipy_stats, combinations, ColumnTransformer, ExtraTreesRegressor, Pipeline, OneHotEncoder, cross_val_score, trial, phase, metadata, height, intensity, bis, tmd, load_raw)
    with tab:
        st.info(
            "**What this tab does:** Inspect raw acceleration time histories for selected sensor channels, "
            "compare BASE and TOP signals, and examine the selected signal's FFT spectrum. Use it to see "
            "when vibration occurs and which frequency components are prominent in that recording."
        )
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
