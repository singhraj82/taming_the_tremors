def render_tab(tab):
    from shared_state import (st, pd, px, go, make_subplots, Path, np, scipy_stats, combinations, ColumnTransformer, ExtraTreesRegressor, Pipeline, OneHotEncoder, cross_val_score, trial, phase, metadata, height, intensity, bis, tmd, load_raw)
    with tab:
        st.info(
            "**What this tab does:** Replay two recorded experiments as overlaid building-frame animations "
            "on one shared elapsed-time timeline. Use the same phase, sensor and axis settings to compare "
            "their illustrative sway patterns alongside measured acceleration summaries. The sway is "
            "normalized and exaggerated, not measured physical displacement."
        )
        st.subheader("Building Digital Twin")
        st.caption(
            "Overlay two recorded building responses on one synchronized graph. "
            "Choose the experiments first, then adjust the shared replay settings."
        )

        twin_meta = metadata.copy()
        twin_meta["Experiment"] = twin_meta.apply(
            lambda r: (
                f"{int(r['Building_Height_stories'])}-storey | I{int(r['Earthquake_Intensity'])} | "
                f"{'BIS' if r['BIS_Status'] == 'with_BIS' else 'No BIS'} | "
                f"{'TMD OFF' if r['TMD_Status'] == 'off' else str(r['TMD_Status']).replace('fixed_length_', '')} | "
                f"Trial {int(r['Trial'])}"
            ), axis=1
        )
        twin_meta = twin_meta.sort_values(
            ["Building_Height_stories", "Earthquake_Intensity", "BIS_Status", "TMD_Status", "Trial", "Source_File"]
        )

        st.markdown("#### Find experiment recordings")
        with st.expander("Filter recordings", expanded=True):
            f1, f2, f3, f4 = st.columns(4, gap="medium")
            height_filter_values = ["All"] + sorted(twin_meta["Building_Height_stories"].dropna().astype(int).unique().tolist())
            intensity_filter_values = ["All"] + sorted(twin_meta["Earthquake_Intensity"].dropna().astype(int).unique().tolist())
            bis_filter_values = ["All"] + sorted(twin_meta["BIS_Status"].dropna().astype(str).unique().tolist())
            tmd_filter_values = ["All"] + sorted(twin_meta["TMD_Status"].dropna().astype(str).unique().tolist())
            with f1:
                height_filter = st.selectbox("Building height", height_filter_values, key="twin_filter_height")
            with f2:
                intensity_filter = st.selectbox("Earthquake intensity", intensity_filter_values, key="twin_filter_intensity")
            with f3:
                bis_filter = st.selectbox(
                    "Base isolation", bis_filter_values,
                    format_func=lambda v: "All" if v == "All" else ("With BIS" if v == "with_BIS" else "No BIS"),
                    key="twin_filter_bis"
                )
            with f4:
                tmd_filter = st.selectbox(
                    "TMD", tmd_filter_values,
                    format_func=lambda v: "All" if v == "All" else ("OFF" if v == "off" else v.replace("fixed_length_", "Fixed ")),
                    key="twin_filter_tmd"
                )
            search_text = st.text_input(
                "Search recordings",
                placeholder="Try: Trial 2, 5-storey, intensity 3, 12.5...",
                key="twin_recording_search"
            )

        filtered_meta = twin_meta.copy()
        if height_filter != "All":
            filtered_meta = filtered_meta[filtered_meta["Building_Height_stories"] == height_filter]
        if intensity_filter != "All":
            filtered_meta = filtered_meta[filtered_meta["Earthquake_Intensity"] == intensity_filter]
        if bis_filter != "All":
            filtered_meta = filtered_meta[filtered_meta["BIS_Status"].astype(str) == bis_filter]
        if tmd_filter != "All":
            filtered_meta = filtered_meta[filtered_meta["TMD_Status"].astype(str) == tmd_filter]
        if search_text.strip():
            searchable = (
                filtered_meta["Experiment"].astype(str) + " " +
                filtered_meta["Source_File"].astype(str)
            ).str.lower()
            filtered_meta = filtered_meta[searchable.str.contains(search_text.strip().lower(), regex=False)]

        if filtered_meta.empty:
            st.warning("No recordings match these filters. Clear or broaden the search to see more experiments.")
            return

        source_options = filtered_meta["Source_File"].tolist()
        source_labels = dict(zip(filtered_meta["Source_File"], filtered_meta["Experiment"]))
        pick_a, pick_b = st.columns(2, gap="large")
        with pick_a:
            st.markdown("**Experiment A · Blue solid**")
            default_a = 0
            source_a = st.selectbox(
                "Select recording A", source_options, index=default_a,
                format_func=lambda f: source_labels[f], key="twin_source_a"
            )
        with pick_b:
            st.markdown("**Experiment B · Red dashed**")
            default_b = min(1, len(source_options) - 1)
            source_b = st.selectbox(
                "Select recording B", source_options, index=default_b,
                format_func=lambda f: source_labels[f], key="twin_source_b"
            )
        st.caption(f"{len(filtered_meta)} matching recording(s) available. Type in either dropdown to narrow the list further.")

        raw_a = load_raw(source_a).copy()
        raw_b = load_raw(source_b).copy()
        shared = pd.concat([raw_a, raw_b], ignore_index=True)
        phase_options = ["ALL"] + sorted(shared["Phase_Scheduled"].dropna().astype(str).unique().tolist())
        with st.expander("Replay settings", expanded=True):
            controls = st.columns([1.2, 1, 1, 1.4], gap="medium")
            with controls[0]:
                twin_phase = st.selectbox("Phase", phase_options, index=0, key="twin_compare_phase")
            with controls[1]:
                axis = st.selectbox("Axis", ["X", "Y", "Z"], index=0, key="twin_compare_axis")
            with controls[2]:
                sensor_choice = st.radio("Sensor", ["TOP", "BASE"], horizontal=True, key="twin_compare_sensor")
            max_available = min(
                float(pd.to_numeric(raw_a["Elapsed_Time_s"], errors="coerce").max()),
                float(pd.to_numeric(raw_b["Elapsed_Time_s"], errors="coerce").max())
            )
            with controls[3]:
                duration = st.slider(
                    "Duration (seconds)", min_value=0.5,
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
                # Normalize vertical position to 0..1 so different storey counts can
                # be overlaid with BASE and TOP aligned on the same axes.
                floors_a = np.linspace(0.0, 1.0, int(data_a["Building_Height_stories"].iloc[0]) + 1)
                floors_b = np.linspace(0.0, 1.0, int(data_b["Building_Height_stories"].iloc[0]) + 1)
                tmd_a = str(data_a["TMD_Status"].iloc[0]).lower() != "off"
                tmd_b = str(data_b["TMD_Status"].iloc[0]).lower() != "off"

                def offsets(response, floors):
                    return 0.85 * response * floors ** 1.5
                x_a0, x_b0 = offsets(norm_a[0], floors_a), offsets(norm_b[0], floors_b)
                sync_fig = go.Figure()
                sync_fig.add_trace(go.Scatter(
                    x=x_a0, y=floors_a, mode="lines+markers",
                    line=dict(width=7, color="#2563eb"),
                    marker=dict(size=9, color="#2563eb"),
                    name="Experiment A frame"
                ))
                sync_fig.add_trace(go.Scatter(
                    x=[x_a0[-1]], y=[floors_a[-1]], mode="markers+text",
                    marker=dict(size=14, color="#2563eb"),
                    text=["TOP"], textposition="top center", name="A TOP"
                ))
                sync_fig.add_trace(go.Scatter(
                    x=[x_a0[-1]+0.3] if tmd_a else [],
                    y=[floors_a[-1]-0.3] if tmd_a else [],
                    mode="markers", marker=dict(size=12, symbol="diamond", color="#2563eb"),
                    name="A TMD"
                ))
                sync_fig.add_trace(go.Scatter(
                    x=x_b0, y=floors_b, mode="lines+markers",
                    line=dict(width=7, color="#dc2626", dash="dash"),
                    marker=dict(size=9, color="#dc2626"),
                    name="Experiment B frame"
                ))
                sync_fig.add_trace(go.Scatter(
                    x=[x_b0[-1]], y=[floors_b[-1]], mode="markers+text",
                    marker=dict(size=14, color="#dc2626"),
                    text=["TOP"], textposition="top center", name="B TOP"
                ))
                sync_fig.add_trace(go.Scatter(
                    x=[x_b0[-1]+0.3] if tmd_b else [],
                    y=[floors_b[-1]-0.3] if tmd_b else [],
                    mode="markers", marker=dict(size=12, symbol="diamond", color="#dc2626"),
                    name="B TMD"
                ))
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
                        layout=go.Layout(annotations=[dict(
                            text=f"Elapsed time: {elapsed:.3f} s",
                            x=0.5, y=1.20, xref="paper", yref="paper",
                            showarrow=False, font=dict(size=13)
                        )])
                    ))
                sync_fig.frames = sync_frames
                sync_fig.update_xaxes(title_text="Illustrative lateral sway (schematic units)", range=[-1.5, 1.5], zeroline=True)
                sync_fig.update_yaxes(
                    title_text="Normalized building height",
                    range=[-0.08, 1.42],
                    tickmode="array", tickvals=[0, 0.5, 1],
                    ticktext=["BASE", "Mid-height", "TOP"]
                )
                sync_fig.update_layout(
                    height=570,
                    margin=dict(l=55, r=25, t=125, b=65),
                    showlegend=True,
                    legend=dict(orientation="h", x=0.5, xanchor="center", y=1.08, yanchor="bottom"),
                    updatemenus=[dict(
                        type="buttons", showactive=False,
                        x=0.02, y=1.19, xanchor="left", yanchor="top",
                        direction="left", pad=dict(r=6, t=0, b=0),
                        buttons=[
                            dict(label="▶ Play both", method="animate",
                                 args=[None, {"frame": {"duration": int(100/replay_speed), "redraw": True},
                                              "fromcurrent": True, "transition": {"duration": 0}}]),
                            dict(label="Ⅱ Pause both", method="animate",
                                 args=[[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False},
                                                "transition": {"duration": 0}}])
                        ])],
                    sliders=[dict(
                        active=0, x=0.02, y=1.00, len=0.96,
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
                st.markdown("#### Synchronized overlay")
                st.caption(
                    "Blue solid = A · Red dashed = B. Both buildings use the same elapsed-time playhead."
                )
                st.plotly_chart(
                    sync_fig, use_container_width=True, key="twin_synchronized_replay",
                    config={"responsive": True, "displaylogo": False}
                )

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
