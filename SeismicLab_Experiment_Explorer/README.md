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
