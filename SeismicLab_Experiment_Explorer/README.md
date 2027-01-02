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
