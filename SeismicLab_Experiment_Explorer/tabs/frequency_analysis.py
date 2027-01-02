def render_tab(tab):
    from shared_state import st, pd, np, go, load_raw, metadata
    from scipy import signal

    with tab:
        st.info(
            "**What this tab does:** Convert raw acceleration recordings into frequency spectra using FFT "
            "or Welch PSD, compare BASE and TOP frequency content, and compare dominant response peaks "
            "across available BIS/TMD configurations. It identifies prominent response frequencies; a peak "
            "from earthquake data alone does not establish the building's natural frequency or resonance."
        )
        st.subheader("Frequency & Resonance Analysis")
        st.caption(
            "Explore the frequency content of measured BASE and TOP acceleration signals, "
            "and compare how BIS and TMD configurations change the response."
        )
        st.info(
            "A dominant peak in an earthquake recording is a dominant response frequency, "
            "not automatically the building's natural frequency. Natural-frequency identification "
            "needs suitable controlled excitation or free-decay data."
        )

        with st.expander("How to understand frequency and resonance", expanded=True):
            st.markdown(
                """
                **Frequency** describes how many times a repeating motion or vibration cycle occurs
                each second. It is measured in **hertz (Hz)**: 1 Hz means one cycle per second.
                A low-frequency vibration repeats slowly; a higher-frequency vibration repeats more quickly.

                **Why analyze frequency?** Two buildings can have similar peak acceleration but respond
                differently over time. A frequency spectrum helps show which vibration rates contain the
                strongest measured signal energy or amplitude. It can reveal response peaks that are not
                obvious from the time-history plot alone.

                **Resonance** is a condition in which an input excites a system near one of its natural
                frequencies, potentially producing a larger response. A peak in an earthquake spectrum
                is not proof of resonance: it may come from the earthquake input, the structure, the
                sensor, or a combination. Confirming resonance requires additional evidence, such as
                controlled excitation, a suitable free-vibration decay test, or input/output analysis.

                **BASE vs TOP:** BASE measurements describe motion near the building support; TOP
                measurements describe motion near the upper floor. Comparing their spectra can help
                show whether particular frequency components become more prominent toward the top.
                This comparison is descriptive and is not, by itself, a formal transfer-function or
                modal-shape measurement.
                """
            )
        with st.expander("FFT, Welch PSD, and the displayed measurements"):
            st.markdown(
                """
                - **FFT amplitude:** transforms the selected acceleration time series into frequency
                  components and displays an amplitude spectrum in g. It is useful for viewing prominent
                  components in one recording.
                - **Welch PSD:** divides the signal into overlapping segments, calculates spectra, and
                  averages them. The result is a power spectral density (PSD), shown here in g²/Hz.
                  Averaging often makes the overall spectral pattern less sensitive to individual noisy
                  segments, although peaks can appear broader or smaller.
                - **Dominant response peak:** the largest spectral value above 0 Hz for the selected
                  signal and method. It is a peak in the measured response, not automatically a
                  natural frequency.
                - **Detrended time history:** the slowly varying linear trend is removed before spectral
                  analysis so that offset or drift has less influence on the spectrum.
                """
            )
        with st.expander("Sampling rate, Nyquist limit, and frequency resolution"):
            st.markdown(
                """
                **Sampling rate (Hz)** is the number of sensor samples collected per second. This tab
                estimates it from the median positive difference between recorded timestamps rather than
                assuming the nominal interval is exact.

                **Nyquist frequency** is half the sampling rate. It is the highest frequency that can
                theoretically be represented without aliasing under ideal sampling conditions. For a
                sampling rate near 10 Hz, the Nyquist limit is near 5 Hz. Frequencies above that limit
                cannot be reliably distinguished from lower-frequency aliases.

                **Frequency resolution** is the spacing between neighboring frequency bins. It depends
                on the duration of the analyzed recording: longer records generally provide finer
                frequency spacing. A finely spaced spectrum does not guarantee accurate identification
                if the signal is noisy, short, irregularly sampled, or contains too few vibration cycles.
                """
            )
        with st.expander("Suggested analysis workflow"):
            st.markdown(
                """
                1. Select one building height and earthquake intensity so comparisons use similar test
                   conditions.
                2. Start with **ALL** scheduled phase to inspect the complete recording. Then inspect
                   **DURING_SCHEDULED** separately if you want to focus on the planned shaking window.
                3. Select an acceleration axis and compare **BASE** with **TOP**. Repeat for X, Y, and Z
                   if motion direction matters.
                4. Review the detrended time history first for clipping, gaps, unusual spikes, or very
                   short records. Then inspect the spectrum and its dominant response peak.
                5. Compare BIS/TMD configurations only when height and intensity are held constant.
                   Treat the comparison as exploratory because this table uses the first matching
                   recording for each configuration, not an average across all trials.
                """
            )

        meta = metadata.copy()
        if meta.empty:
            st.warning("No experiment metadata is available.")
            return

        with st.expander("Select experiment", expanded=True):
            c1, c2, c3 = st.columns(3)
            heights = ["All"] + sorted(meta["Building_Height_stories"].dropna().unique().tolist())
            intensities = ["All"] + sorted(meta["Earthquake_Intensity"].dropna().unique().tolist())
            with c1:
                h = st.selectbox("Building height", heights, key="freq_height")
            with c2:
                intensity_values = intensities if h == "All" else ["All"] + sorted(
                    meta.loc[meta["Building_Height_stories"] == h, "Earthquake_Intensity"].dropna().unique().tolist()
                )
                intensity = st.selectbox("Earthquake intensity", intensity_values, key="freq_intensity")
            with c3:
                phase_choice = st.selectbox("Scheduled phase", ["ALL", "DURING_SCHEDULED", "BEFORE", "AFTER"], key="freq_phase")

        subset = meta.copy()
        if h != "All":
            subset = subset[subset["Building_Height_stories"] == h]
        if intensity != "All":
            subset = subset[subset["Earthquake_Intensity"] == intensity]
        if subset.empty:
            st.warning("No recordings match these filters.")
            return

        subset = subset.sort_values(["BIS_Status", "TMD_Status", "Trial", "Source_File"])
        labels = {}
        for _, r in subset.iterrows():
            bis_label = "BIS" if str(r["BIS_Status"]) == "with_BIS" else "No BIS"
            tmd_label = "TMD OFF" if str(r["TMD_Status"]) == "off" else str(r["TMD_Status"]).replace("fixed_length_", "TMD ")
            labels[r["Source_File"]] = (
                f"{int(r['Building_Height_stories'])}-storey | I{int(r['Earthquake_Intensity'])} | "
                f"{bis_label} | {tmd_label} | Trial {int(r['Trial'])}"
            )
        selected_file = st.selectbox(
            "Recording", subset["Source_File"].tolist(),
            format_func=lambda f: labels[f], key="freq_recording"
        )
        data = load_raw(selected_file).copy()
        data["Elapsed_Time_s"] = pd.to_numeric(data["Elapsed_Time_s"], errors="coerce")
        data = data.sort_values("Elapsed_Time_s")

        phase_col = data["Phase_Scheduled"].astype(str)
        if phase_choice != "ALL":
            data = data[phase_col.loc[data.index] == phase_choice].copy()
        if len(data) < 16:
            st.warning("The selected phase has too few samples for a useful frequency analysis. Select ALL or another phase.")
            return

        controls = st.columns(3)
        with controls[0]:
            axis = st.selectbox("Acceleration axis", ["X", "Y", "Z"], key="freq_axis")
        with controls[1]:
            sensor = st.selectbox("Sensor location", ["TOP", "BASE", "Both"], key="freq_sensor")
        with controls[2]:
            method = st.selectbox("Spectrum method", ["Welch PSD", "FFT amplitude"], key="freq_method")

        def extract_signal(frame, location, selected_axis):
            col = f"{location.title()}_{selected_axis}_g"
            values = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
            times = pd.to_numeric(frame["Elapsed_Time_s"], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(values) & np.isfinite(times)
            values, times = values[valid], times[valid]
            if len(values) < 16:
                return None
            order = np.argsort(times)
            values, times = values[order], times[order]
            dt_values = np.diff(times)
            dt_values = dt_values[dt_values > 0]
            if len(dt_values) == 0:
                return None
            dt = float(np.median(dt_values))
            fs = 1.0 / dt
            # Resample to a uniform grid if timestamps are irregular.
            grid = np.arange(times[0], times[-1] + dt * 0.25, dt)
            values = np.interp(grid, times, values)
            values = signal.detrend(values, type="linear")
            return grid, values, fs

        def spectrum(values, fs, spectrum_method):
            if spectrum_method == "Welch PSD":
                nperseg = min(256, len(values))
                f, pxx = signal.welch(values, fs=fs, window="hann", nperseg=nperseg,
                                      detrend="constant", scaling="density")
                return f, pxx, "PSD (g²/Hz)"
            windowed = values * np.hanning(len(values))
            amp = 2.0 * np.abs(np.fft.rfft(windowed)) / max(1, np.sum(np.hanning(len(values))))
            f = np.fft.rfftfreq(len(values), d=1.0/fs)
            return f, amp, "Amplitude (g)"

        locations = ["BASE", "TOP"] if sensor == "Both" else [sensor]
        results = {}
        for location in locations:
            extracted = extract_signal(data, location, axis)
            if extracted is None:
                st.warning(f"Insufficient valid {location} samples.")
                continue
            times, values, fs = extracted
            f, spec, unit = spectrum(values, fs, method)
            positive = f > 0
            if not positive.any():
                continue
            peak_index = np.where(positive)[0][np.argmax(spec[positive])]
            peak_freq = float(f[peak_index])
            results[location] = (times, values, fs, f, spec, unit, peak_freq)

        if not results:
            st.warning("Unable to calculate a spectrum for this recording.")
            return

        st.markdown("#### Frequency spectrum")
        fig = go.Figure()
        for location, result in results.items():
            _, _, fs, f, spec, unit, peak_freq = result
            fig.add_trace(go.Scatter(
                x=f, y=spec, mode="lines", name=f"{location} (peak {peak_freq:.2f} Hz)"
            ))
        fig.update_layout(
            height=430, margin=dict(l=55, r=25, t=55, b=55),
            xaxis_title="Frequency (Hz)", yaxis_title=results[next(iter(results))][5],
            legend=dict(orientation="h", y=1.08), hovermode="x unified"
        )
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})
        metrics = st.columns(3)
        first = results[next(iter(results))]
        metrics[0].metric("Estimated sampling rate", f"{first[2]:.2f} Hz")
        metrics[1].metric("Nyquist frequency", f"{first[2]/2:.2f} Hz")
        metrics[2].metric("Frequency resolution", f"{(first[3][1]-first[3][0]) if len(first[3])>1 else 0:.4f} Hz")
        st.caption(
            "Read these values together: sampling rate sets the Nyquist limit, while the recording "
            "duration determines the spacing between frequency bins. A peak close to the Nyquist limit "
            "or in a very short recording should be interpreted cautiously."
        )
        peak_cols = st.columns(len(results))
        for i, (location, result) in enumerate(results.items()):
            peak_cols[i].metric(f"{location} dominant response peak", f"{result[6]:.3f} Hz")
        st.caption(
            "The dominant peak is the largest non-zero frequency component in the selected signal. "
            "It can reflect earthquake input, structural response, sensor noise or a mixture."
        )

        st.markdown("#### Time-domain acceleration")
        time_fig = go.Figure()
        for location, result in results.items():
            time_fig.add_trace(go.Scatter(x=result[0], y=result[1], mode="lines", name=f"{location} detrended"))
        time_fig.update_layout(
            height=320, margin=dict(l=55, r=25, t=35, b=50),
            xaxis_title="Elapsed time (s)", yaxis_title=f"{axis} acceleration (g)",
            legend=dict(orientation="h", y=1.08)
        )
        st.plotly_chart(time_fig, use_container_width=True, config={"displaylogo": False})

        with st.expander("How to interpret the BASE/TOP spectrum"):
            st.markdown(
                """
                Look for peaks that appear in both BASE and TOP, and peaks that are stronger or more
                distinct at TOP. A component present at BASE may be associated with the motion entering
                through the support, while a change at TOP may reflect how the building responds.
                However, this plot does not isolate the building's transfer function because it does not
                normalize the TOP response by the BASE input or calculate coherence.
                """
            )

        st.markdown("#### Compare BIS and TMD configurations")
        st.caption(
            "Compare the selected height and intensity across available protection configurations. "
            "Each configuration uses the first matching recording; choose a different trial above for the single-recording analysis."
        )
        config_rows = []
        comparison_meta = meta.copy()
        if h != "All":
            comparison_meta = comparison_meta[comparison_meta["Building_Height_stories"] == h]
        if intensity != "All":
            comparison_meta = comparison_meta[comparison_meta["Earthquake_Intensity"] == intensity]
        group_cols = ["BIS_Status", "TMD_Status"]
        if "TMD_Length_cm" in comparison_meta.columns:
            group_cols.append("TMD_Length_cm")
        comparison_meta = comparison_meta.drop_duplicates(group_cols, keep="first")
        for _, row in comparison_meta.iterrows():
            try:
                raw = load_raw(row["Source_File"]).copy()
                raw["Elapsed_Time_s"] = pd.to_numeric(raw["Elapsed_Time_s"], errors="coerce")
                if phase_choice != "ALL":
                    raw = raw[raw["Phase_Scheduled"].astype(str) == phase_choice]
                extracted = extract_signal(raw, "TOP", axis)
                if extracted is None:
                    continue
                _, vals, sample_rate = extracted
                f, spec, _ = spectrum(vals, sample_rate, method)
                positive = f > 0
                if not positive.any():
                    continue
                peak_index = np.where(positive)[0][np.argmax(spec[positive])]
                peak = float(f[peak_index])
                config_rows.append({
                    "Building": f"{int(row['Building_Height_stories'])}-storey",
                    "Intensity": int(row["Earthquake_Intensity"]),
                    "BIS": "Yes" if str(row["BIS_Status"]) == "with_BIS" else "No",
                    "TMD": "OFF" if str(row["TMD_Status"]) == "off" else str(row["TMD_Status"]).replace("fixed_length_", ""),
                    "TMD length (cm)": row.get("TMD_Length_cm", np.nan),
                    "Dominant TOP peak (Hz)": peak,
                    "Source_File": row["Source_File"],
                })
            except Exception:
                continue
        if config_rows:
            config_df = pd.DataFrame(config_rows)
            st.dataframe(config_df.drop(columns=["Source_File"]), hide_index=True, use_container_width=True)
            st.download_button(
                "Download frequency comparison (CSV)",
                data=config_df.to_csv(index=False).encode("utf-8"),
                file_name="seismiclab_frequency_comparison.csv",
                mime="text/csv", key="download_frequency_comparison"
            )
        else:
            st.info("No comparable configuration recordings were available for these filters.")

        st.warning(
            "The nominal sample interval is about 0.1 s (approximately 10 Hz sampling), giving a "
            "theoretical Nyquist limit near 5 Hz. Actual limits and frequency resolution are calculated "
            "from each recording. Frequencies above the Nyquist limit cannot be recovered reliably."
        )
