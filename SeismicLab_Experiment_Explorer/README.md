# SeismicLab — Experiment Explorer

A first working data-exploration application built from the uploaded experiment archive.

## Requirements
- Python 3.10+
- Packages in `requirements.txt`

## Run on Windows PowerShell
```powershell
cd SeismicLab_Experiment_Explorer
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

## Included data
- `data/raw/`: 298 raw experiment CSV files.
- `data/processed/`: processed per-trial and per-phase summary CSV files.

## Current functionality
- Filters by building height, earthquake intensity, BIS and TMD configuration.
- Displays per-trial BASE/TOP summary metrics.
- Compares BASE and TOP response.
- Compares scheduled experimental phases.
- Plots raw acceleration time histories.
- Downloads the selected raw trial.

## Scientific notes
Phase labels are scheduled time windows, not independently detected motion periods. The current application explores recorded fixed TMD configurations; it does not claim that ML controlled the servo during these experiments.


## Statistical Analysis (Version 4)

The Statistical Analysis tab compares four protection strategies under matched building height,
earthquake intensity, sensor location, phase, and fixed TMD length. It includes descriptive
statistics, mean confidence intervals, box plots, a Kruskal-Wallis overall comparison, and
pairwise Mann-Whitney U tests with Holm adjustment. Results are exploratory because trial
counts are small.

Install dependencies with `py -m pip install -r requirements.txt`.


## TMD Configuration Optimizer (Version 5)

The TMD Optimizer ranks the tested fixed TMD lengths using measured TOP sensor trial
summaries for a selected building height, earthquake intensity, BIS condition, phase,
and response metric. It includes a response-versus-length plot, TMD-OFF baseline,
trial counts, variability, approximate 95% confidence intervals, and CSV export.

This is an empirical ranking of tested configurations only. It is not an ML prediction,
does not extrapolate to untested lengths, and does not establish a validated adaptive
controller setting.


## Version 6 — Building Digital Twin / Building Response Replay

The **Building Digital Twin** tab adds a replay view for an individual recorded raw experiment:
- Select a recording, scheduled phase, sensor location (BASE/TOP), acceleration axis, replay duration, and playback speed.
- Play or scrub a synchronized schematic response replay.
- Inspect the full measured acceleration time series for the selected sensor and axis.
- Review the experiment settings and download the selected raw samples.

**Scientific interpretation:** the animated lateral sway is a normalized visual exaggeration based on the selected acceleration signal's deviation from its segment median. It is a visualization aid only—not measured displacement, inter-storey drift, a validated structural model, or a prediction of real-building motion. The plotted time series remains the measured acceleration in g.


## Version 7 — Dual Building Digital Twin Comparison

The Building Digital Twin tab now supports side-by-side comparison of two recorded experiments:
- Select independent raw recordings for Experiment A and Experiment B.
- Apply the same scheduled phase, acceleration axis, sensor location, replay duration, and playback speed to both.
- View two building-response schematic replays side by side, with separate play/pause and frame-scrub controls.
- Compare the corresponding measured acceleration time-series charts.
- Review sample count, peak absolute dynamic acceleration, and centered RMS acceleration side by side.
- Download the selected samples for each experiment separately.

**Scientific interpretation:** each animated building sway is independently normalized and exaggerated from the selected acceleration signal. It is a visual aid, not measured displacement, inter-storey drift, or a validated structural simulation. Compare the measured acceleration charts and summary values for quantitative interpretation.


## Version 8 — Synchronized Dual Building Replay

The Building Digital Twin comparison now includes a synchronized replay:
- Both buildings are animated in a single Plotly figure using one shared play/pause control and one shared elapsed-time slider.
- The common timeline is the overlapping elapsed-time interval available in both selected recordings.
- Both signals are interpolated onto the same 100-point elapsed-time grid for synchronized visual playback.
- The measured acceleration charts and numerical comparisons remain available below the replay.

**Scientific interpretation:** interpolation aligns the visualization time positions; it does not make separately recorded trials physically simultaneous or phase-aligned. Each building sway is independently normalized and exaggerated and is not measured displacement or a structural simulation.


## Version 8.1 — Statistical namespace fix

Fixed a variable-name collision between the imported SciPy statistics module and a DataFrame named `stats` in the Protection Comparison section. SciPy statistical functions now use the explicit `scipy_stats` alias, including Student's t critical values, Kruskal-Wallis, and Mann-Whitney U tests.


## Version 8.2 — Synchronized replay UI refinement

Improved the synchronized Building Digital Twin replay layout:
- Separated play/pause controls and the shared timeline onto different rows.
- Increased chart height and top margin to keep controls clear of subplot titles.
- Reduced replay frames to 60 and limited visible slider tick labels to reduce crowding.
- Kept the shared elapsed-time control and synchronized animation behavior unchanged.


## Version 9 — Predictive Model

Added a Predictive Model tab that trains an Extra Trees regression model from the packaged trial-level summaries:
- Uses TOP sensor trial summaries and lets the user choose ALL or DURING_SCHEDULED training phase.
- Predicts either resultant dynamic RMS acceleration or peak resultant dynamic acceleration.
- Inputs include building height, earthquake intensity, BIS state, TMD configuration, and TMD length.
- Shows a predicted TOP response, a cross-validation R² diagnostic when enough records are available, and a ranked comparison of supported BIS/TMD configurations.
- Exports the predicted configuration comparison as CSV.

The model is trained from the experimental dataset at app runtime. It does not use a pre-trained model file and does not represent the ESP32/servo controller. Predictions should be limited to settings represented in the measured dataset and interpreted as experimental estimates, not full-scale structural engineering predictions.


## Version 10 — Modular application structure

The application has been refactored so each feature tab is maintained in a separate Python module.

```text
SeismicLab_Experiment_Explorer/
├── app.py
├── shared_state.py
├── tabs/
│   ├── __init__.py
│   ├── experiment_explorer.py
│   ├── protection_comparison.py
│   ├── vibration_analysis.py
│   ├── statistical_analysis.py
│   ├── tmd_optimizer.py
│   ├── building_digital_twin.py
│   └── predictive_model.py
├── data/
│   ├── raw/
│   └── processed/
├── requirements.txt
└── README.md
```

`app.py` now owns application initialization, data loading, shared sidebar filters, and tab dispatch. Each module exposes `render_tab(tab)` and contains only the UI and logic for its corresponding feature. `shared_state.py` is a lightweight runtime dependency container populated by `app.py` before tab modules render.

This is an organizational refactor; the existing seven feature tabs and their functionality are retained.


## Version 10.1 — Shared filter variable fix

Fixed a startup NameError in the modular tab refactor. The Protection Comparison, Statistical Analysis, and TMD Optimizer modules use the shared `heights` list to initialize their building-height selectors. `app.py` now computes this list from the loaded metadata and publishes it through `shared_state.py` before rendering the tabs.


## Version 11 — Expanded Predictive Model Outputs

The Predictive Model tab now trains two separate Extra Trees regression models and displays:
- Predicted TOP resultant dynamic RMS acceleration (g).
- Predicted TOP peak resultant dynamic acceleration (g).
- Predicted RMS percentage reduction relative to the same-height, same-intensity No BIS + No TMD baseline, when that baseline is represented in the training data.
- Cross-validation R² diagnostics for both targets.
- A configuration comparison table with predicted RMS, predicted peak, and RMS reduction vs baseline.
- The lowest-predicted-RMS configuration among the listed tested configurations.

The baseline percentage is a model-to-model estimate, not a measured reduction. Predictions remain experimental estimates and should not be interpreted as full-scale structural engineering results.


## Version 12 — Overlaid Synchronized Building Digital Twin

The Building Digital Twin now overlays Experiment A and Experiment B on one shared graph:
- Both building frames occupy the same axes rather than separate panels.
- Experiment A is shown as a blue solid frame; Experiment B as a red dashed frame.
- Both animations share one play/pause control and one elapsed-time slider.
- Building height is normalized from BASE (0) to TOP (1), allowing different storey counts to be overlaid without misaligning their base and roof levels.
- The measured acceleration charts and numerical summaries remain available below.

The sway remains independently normalized and exaggerated for visualization; it is not measured displacement or a structural simulation. Since the two recordings are separately collected trials, matching elapsed time does not establish physical phase alignment.


## Version 12.1 — Digital Twin UI cleanup

Refined the Building Digital Twin layout:
- Shortened the module heading and introductory text.
- Added clearer A/B labels that match the blue-solid and red-dashed graph styles.
- Grouped phase, axis, sensor, duration, and playback speed into a Replay settings expander.
- Reduced graph height and adjusted margins, legend, play/pause buttons, and shared slider positions to reduce collisions and crowding.
- Simplified the replay caption and hid Plotly's branding logo.


## Version 12.2 — Digital Twin top spacing fix

Added vertical headroom to the overlaid building replay so the TOP markers and building frames no longer touch the elapsed-time display or shared timeline. The normalized vertical axis now extends to 1.42 while the TOP remains at 1.0; the elapsed-time annotation is positioned higher and the chart top margin is increased. Playback synchronization and the underlying signal data are unchanged.


## Version 12.3 — Digital Twin left/right sway envelope

Added translucent background envelopes to the overlaid synchronized building replay. For each experiment, the shaded polygon shows the minimum-to-maximum illustrative lateral sway reached at each normalized building height across the selected replay interval:
- Experiment A envelope: translucent blue.
- Experiment B envelope: translucent red.
- The animated building frames remain blue solid and red dashed.
- Both frames continue to use the same synchronized playhead.

The envelopes are calculated from the normalized, exaggerated sway visualization, not measured displacement. They summarize the replay's visual left/right range and should not be interpreted as actual structural drift or clearance.


## Version 12.4 — Removed Digital Twin sway envelope

Removed the translucent left/right sway envelope traces from the synchronized overlaid replay. The two animated building frames, TOP markers, optional TMD markers, shared play/pause controls, and synchronized timeline remain.


## Version 12.5 — Tab navigation order

Reordered the Streamlit navigation tabs:
1. Building Digital Twin
2. Predictive Model
3. Experiment Explorer
4. Protection Comparison
5. Vibration Analysis
6. Statistical Analysis
7. TMD Optimizer

No tab functionality or underlying analysis logic was changed.


## Version 12.6 — Digital Twin recording search and filters

Improved experiment selection in the Building Digital Twin:
- Added filters for building height, earthquake intensity, BIS state, and TMD configuration.
- Added free-text search across concise experiment labels and source filenames.
- Shortened dropdown labels to show key experiment attributes and trial number without the long filename.
- Kept source filenames as the underlying unique recording identifiers.
- Added a matching-record count and clearer empty-search feedback.
- The A/B recording selectors now show only recordings matching the selected filters and search text.

All replay settings, synchronized overlay behavior, and other application modules are retained.


## Version 13 — Frequency & Resonance Analysis

Added a new Frequency & Resonance tab after Building Digital Twin:
- Select building height, earthquake intensity, scheduled phase, recording, sensor location and acceleration axis.
- Compute FFT amplitude spectrum or Welch power spectral density from raw acceleration recordings.
- Compare BASE and TOP spectra.
- Display dominant non-zero response peak, estimated sampling rate, Nyquist frequency and frequency resolution.
- Plot detrended time-domain acceleration.
- Compare dominant TOP response peaks across available BIS/TMD configurations and tested TMD lengths.
- Export configuration frequency comparison to CSV.

The analysis estimates the sampling interval from timestamps, resamples irregularly timed data onto a uniform grid, and detrends the signal before spectral analysis. The nominal 10 Hz sample rate has a theoretical Nyquist limit near 5 Hz. A dominant earthquake-response spectral peak is not automatically a natural frequency; natural-frequency identification requires suitable controlled excitation or free-decay analysis.


## Version 13.1 — Tab purpose and analysis descriptions

Added a concise "What this tab does" explanation at the top of every application tab:
- Building Digital Twin
- Frequency & Resonance
- Predictive Model
- Experiment Explorer
- Protection Comparison
- Vibration Analysis
- Statistical Analysis
- TMD Optimizer

Each explanation describes the analysis provided, the kind of question it helps answer, and relevant interpretation limits.
