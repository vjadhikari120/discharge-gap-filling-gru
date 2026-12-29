# Discharge gap filling between satellite overpasses

A bridge model for the days between SWOT overpasses: given discharge on two overpass dates, predict daily discharge in between. Compares linear interpolation in log Q and in Q with gradient boosting and a bidirectional GRU that gives 10/50/90 % quantiles.

Part of the M.S. thesis on a SWOT-based virtual river gauging station on the Narayani (Gandaki) River at Devghat, Nepal.

## Scripts

| Script | What it does | Main outputs |
|---|---|---|
| `gauge_gap_filling.py` | Trains on the 2000-2018 daily gauge record, tunes on 2019-2022 and tests on 2023-2024 (measured discharge), for gaps of 5 to 45 days. Reports error by gap length and season and the quantile coverage. | metric tables and figures in `--out` |

## Data

- `Daily_Discharge_Devghat.txt`: measured daily discharge, 2000-2024
- `gauge_discharge_from_2023.csv`: daily discharge from 2023, including rating-curve values after Nov 2024
- optional `--swot`: table of SWOT dates and discharge from the Manning app

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Python 3.10 or newer. Set `THESIS_DATA_DIR` to the folder that holds the input data
(default `./data`) and `THESIS_OUTPUT_DIR` where results are written (default `./outputs`).

## Usage

```bash
python gauge_gap_filling.py --txt Daily_Discharge_Devghat.txt --csv gauge_discharge_from_2023.csv --out gap_results
python gauge_gap_filling.py --quick      # small, fast test run
```
Options: `--seeds` (ensemble size, default 3), `--epochs` (default 40). Splits are by time, never random.

## Author

Bijaya Adhikari, M.S. Geography and Anthropology, Louisiana State University.
