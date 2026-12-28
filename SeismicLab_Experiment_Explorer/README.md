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
