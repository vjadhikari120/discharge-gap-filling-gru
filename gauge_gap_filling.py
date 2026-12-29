#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gap-filling model for discharge between SWOT overpasses ("bridge model").

IDEA
    Pretend a satellite sees the river only every g days. Given discharge Q on
    two overpass dates (t0 and t1 = t0 + g), predict Q for every day between.
    Train on the 2000-2018 daily gauge record, tune on 2019-2022, test on 2023+.

MODELS COMPARED (all work in log Q)
    B0  linear interpolation in log Q                 (baseline to beat)
    B1  linear interpolation in Q                     (second baseline)
    GBM gradient boosting (quantile) on bridge features
    GRU bidirectional GRU with quantile output (10/50/90 %), 3-seed ensemble

SPLITS (never random; neighbouring days are almost identical)
    train  2000-01-01 .. 2018-12-31
    val    2019-01-01 .. 2022-12-31   (early stopping / small hyper-parameter grid)
    test   2023-01-01 .. 2024-11-20   (MEASURED discharge; primary test)
    test-R 2024-11-21 .. 2026-07-31   (rating-curve discharge; secondary, circular)

RUN (VS Code: open this file, use the "Run Cell" buttons on the # %% markers, or
run the whole file):
    python gauge_gap_filling.py --txt Daily_Discharge_Devghat.txt \
        --csv gauge_discharge_from_2023.csv --swot 04_discharge_primary_slope.csv \
        --out gap_results

Needs: numpy pandas scikit-learn torch matplotlib
"""

# %% imports and settings
import argparse
import os
import re
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

P = argparse.ArgumentParser()
P.add_argument("--txt", default="Daily_Discharge_Devghat.txt")
P.add_argument("--csv", default="gauge_discharge_from_2023.csv")
P.add_argument(
    "--swot",
    default="",
    help="04_discharge_primary_slope.csv from the Manning app (SWOT dates + Q_season)",
)
P.add_argument("--out", default="gap_results")
P.add_argument("--seeds", type=int, default=3)
P.add_argument("--epochs", type=int, default=40)
P.add_argument("--quick", action="store_true", help="small/fast run for testing")
ARGS, _ = P.parse_known_args()
OUT = ARGS.out
os.makedirs(OUT, exist_ok=True)

T_TRAIN = ("2000-01-01", "2018-12-31")
T_VAL = ("2019-01-01", "2022-12-31")
T_TEST = ("2023-01-01", "2024-11-20")
LAST_MEASURED = pd.Timestamp("2024-11-20")
G_MIN, G_MAX = 2, 60  # training gap range (days between overpasses)
EVAL_GAPS = [5, 10, 15, 21, 30, 45]
QUANTS = (0.1, 0.5, 0.9)
START = pd.Timestamp("2000-01-01")
RNG = np.random.default_rng(42)
if ARGS.quick:
    ARGS.seeds, ARGS.epochs = 1, 8


# %% 1. load and clean the gauge record
def read_txt(path):
    rows = []
    for ln in open(path, encoding="utf-8", errors="ignore"):
        m = re.match(r"\s*(\d\d/[A-Za-z]{3}/\d{4}),\s*([-\d.]+)", ln)
        if m:
            rows.append((pd.to_datetime(m[1], format="%d/%b/%Y"), float(m[2])))
    return pd.DataFrame(rows, columns=["date", "q"]).set_index("date")["q"]


def find_copied_blocks(s, min_run=7, lags=range(5, 400)):
    """Runs of >= min_run days whose values exactly repeat the series `lag` days earlier
    (a copy-paste error). Returns a boolean mask of the LATER copy."""
    bad = pd.Series(False, index=s.index)
    for lag in lags:
        same = (s == s.shift(lag)) & s.notna()
        run = same.astype(int).groupby((~same).cumsum()).cumsum()
        ends = run[run >= min_run].index
        for e in ends:
            n = run[e]
            bad.loc[e - pd.Timedelta(days=int(n) - 1) : e] = True
    return bad


def load_gauge():
    t = read_txt(ARGS.txt)
    c = pd.read_csv(ARGS.csv)
    c["date"] = pd.to_datetime(c["Day"], format="%m/%d/%Y")
    c = c.set_index("date")["q_dis"].astype(float)
    # txt = measured; csv beyond the last measured day = rating curve
    ov = t.index.intersection(c.index)
    maxdiff = float((t[ov] - c[ov]).abs().max()) if len(ov) else np.nan
    rc = c[c.index > t.index.max()]
    s = pd.concat([t, rc]).sort_index()
    s = s[~s.index.duplicated()]
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    s = s.reindex(full)
    src = pd.Series("measured", index=full)
    src[src.index > LAST_MEASURED] = "rating"
    # copy-paste detection (only meaningful on the rating segment; measured data is integer)
    dup = find_copied_blocks(s[s.index > LAST_MEASURED - pd.Timedelta(days=60)])
    dup = dup.reindex(full, fill_value=False)
    s[dup] = np.nan
    info = dict(
        n_days=len(s),
        n_missing=int(s.isna().sum()),
        overlap_days=len(ov),
        overlap_max_abs_diff=maxdiff,
        n_copied_removed=int(dup.sum()),
        copied_range=(
            (str(dup[dup].index.min().date()), str(dup[dup].index.max().date()))
            if dup.any()
            else None
        ),
    )
    return s, src, info


gauge, source, QC = load_gauge()
print("Gauge QC:", QC)
LQ = np.log(gauge.values.astype(float))  # log Q by day number (NaN = missing)
N = len(LQ)
DAYS = gauge.index
DOY = DAYS.dayofyear.values
SIN = np.sin(2 * np.pi * DOY / 365.25)
COS = np.cos(2 * np.pi * DOY / 365.25)
MONTH = DAYS.month.values


def day_idx(date):
    return int((pd.Timestamp(date) - START).days)


def season_of(m):
    return np.where(
        np.isin(m, [6, 7, 8, 9]), "Monsoon", np.where(np.isin(m, [10, 11]), "Post-monsoon", "Dry")
    )


def window_ok(i, g):
    return i >= 0 and i + g < N and np.isfinite(LQ[i : i + g + 1]).all()


def anchors_in(period, g):
    a, b = day_idx(period[0]), day_idx(period[1])
    return [i for i in range(a, b - g + 1) if window_ok(i, g)]


TRAIN_MU = float(np.nanmean(LQ[day_idx(T_TRAIN[0]) : day_idx(T_TRAIN[1]) + 1]))
TRAIN_SD = float(np.nanstd(LQ[day_idx(T_TRAIN[0]) : day_idx(T_TRAIN[1]) + 1]))


# %% 2. features for one window
def interp_log(lq0, lq1, g):
    k = np.arange(g + 1)
    return lq0 + (lq1 - lq0) * k / g


def gbm_features(lq0, lq1, i0, g):
    """Rows for the interior days k = 1..g-1 of one window."""
    k = np.arange(1, g)
    it = interp_log(lq0, lq1, g)[1:g]
    idx = i0 + k
    X = np.column_stack(
        [
            np.full(g - 1, lq0),
            np.full(g - 1, lq1),
            np.full(g - 1, g),
            k,
            k / g,
            SIN[idx],
            COS[idx],
            np.full(g - 1, lq1 - lq0),
            it,
        ]
    )
    return X, it


def build_gbm_table(anchors, gaps):
    Xs, ys = [], []
    for i, g in zip(anchors, gaps):
        X, it = gbm_features(LQ[i], LQ[i + g], i, g)
        Xs.append(X)
        ys.append(LQ[i + 1 : i + g] - it)
    return np.vstack(Xs), np.concatenate(ys)


def sample_windows(period, n_per_anchor, rng, gmin=G_MIN, gmax=G_MAX):
    a, b = day_idx(period[0]), day_idx(period[1])
    A, G = [], []
    for i in range(a, b - gmin + 1):
        for _ in range(n_per_anchor):
            g = int(rng.integers(gmin, gmax + 1))
            if i + g <= b and window_ok(i, g):
                A.append(i)
                G.append(g)
    return A, G


# %% 3. gradient boosting (quantile) model
from sklearn.ensemble import HistGradientBoostingRegressor


def pinball(y, p, q):
    d = y - p
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def fit_gbm():
    A, G = sample_windows(T_TRAIN, 2, RNG)
    X, y = build_gbm_table(A, G)
    Av, Gv = sample_windows(T_VAL, 1, np.random.default_rng(7))
    Xv, yv = build_gbm_table(Av, Gv)
    print(f"GBM train rows {len(y):,}  val rows {len(yv):,}")
    best = None
    grid = [(3, 150), (4, 300)] if ARGS.quick else [(3, 150), (3, 300), (5, 150), (5, 300)]
    for depth, iters in grid:
        m = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.5,
            max_depth=depth,
            max_iter=iters,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=0,
        )
        m.fit(X, y)
        sc = pinball(yv, m.predict(Xv), 0.5)
        print(f"  GBM depth={depth} iters={iters}  val pinball(0.5)={sc:.4f}")
        if best is None or sc < best[0]:
            best = (sc, depth, iters)
    _, depth, iters = best
    models = {}
    for q in QUANTS:
        m = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_depth=depth,
            max_iter=iters,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=0,
        )
        m.fit(X, y)
        models[q] = m
    print(f"  chosen depth={depth} iters={iters}")
    return models


def predict_gbm(models, wins):
    """wins: list of (lq0, lq1, i0, g) -> list of (med, lo, hi) arrays of length g+1 (log Q)."""
    out = []
    for lq0, lq1, i0, g in wins:
        X, it = gbm_features(lq0, lq1, i0, g)
        pr = np.sort(
            np.column_stack([models[q].predict(X) for q in QUANTS]), axis=1
        )  # ascending: q10, q50, q90
        order = (1, 0, 2)  # output rows are (median, lower, upper)
        full = np.full((3, g + 1), np.nan)
        for j, c in enumerate(order):
            full[j, 0], full[j, g] = lq0, lq1
            full[j, 1:g] = it + pr[:, c]
        out.append(full)
    return out


# %% 4. GRU model (PyTorch)
import torch
import torch.nn as nn

torch.set_num_threads(2)
F_IN = 8
OUT_SCALE = 0.3


def gru_inputs(lq0, lq1, i0, g, T):
    """(T, F_IN) feature matrix for one window, zero padded to length T."""
    k = np.arange(g + 1)
    it = interp_log(lq0, lq1, g)
    idx = i0 + k
    f = np.zeros((T, F_IN), dtype=np.float32)
    f[: g + 1, 0] = k / g
    f[: g + 1, 1] = g / G_MAX
    f[: g + 1, 2] = (lq0 - TRAIN_MU) / TRAIN_SD
    f[: g + 1, 3] = (lq1 - TRAIN_MU) / TRAIN_SD
    f[: g + 1, 4] = (it - TRAIN_MU) / TRAIN_SD
    f[: g + 1, 5] = SIN[idx]
    f[: g + 1, 6] = COS[idx]
    f[: g + 1, 7] = (lq1 - lq0) / TRAIN_SD
    return f, it


class BridgeGRU(nn.Module):
    def __init__(self, hidden=32, layers=2, drop=0.1):
        super().__init__()
        self.inp = nn.Linear(F_IN, hidden)
        self.rnn = nn.GRU(
            hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=drop
        )
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))

    def forward(self, x):
        h, _ = self.rnn(torch.relu(self.inp(x)))
        return self.head(h) * OUT_SCALE


def make_batch(items, T):
    """items: list of (lq0, lq1, i0, g, truth or None) -> tensors."""
    xs, ys, ms = [], [], []
    for lq0, lq1, i0, g, truth in items:
        f, it = gru_inputs(lq0, lq1, i0, g, T)
        xs.append(f)
        y = np.zeros(T, dtype=np.float32)
        m = np.zeros(T, dtype=np.float32)
        if truth is not None:
            y[: g + 1] = truth - it
        m[1:g] = 1.0  # only interior days count
        ys.append(y)
        ms.append(m)
    return torch.tensor(np.stack(xs)), torch.tensor(np.stack(ys)), torch.tensor(np.stack(ms))


def quantile_loss(pred, y, m):
    tot = 0.0
    for j, q in enumerate(QUANTS):
        d = y - pred[..., j]
        tot = tot + torch.maximum(q * d, (q - 1) * d)
    return (tot / 3 * m).sum() / m.sum()


def items_from(A, G):
    return [(LQ[i], LQ[i + g], i, g, LQ[i : i + g + 1]) for i, g in zip(A, G)]


def fit_gru(seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(100 + seed)
    Av, Gv = sample_windows(T_VAL, 1, np.random.default_rng(7))
    xv, yv, mv = make_batch(items_from(Av, Gv), G_MAX + 1)
    model = BridgeGRU()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    best, best_state, bad = 1e9, None, 0
    n_win = 1500 if ARGS.quick else 4000
    for ep in range(ARGS.epochs):
        A, G = sample_windows(T_TRAIN, 1, rng)
        sel = rng.choice(len(A), size=min(n_win, len(A)), replace=False)
        items = items_from([A[j] for j in sel], [G[j] for j in sel])
        model.train()
        perm = rng.permutation(len(items))
        for b in range(0, len(items), 64):
            x, y, m = make_batch([items[j] for j in perm[b : b + 64]], G_MAX + 1)
            opt.zero_grad()
            loss = quantile_loss(model(x), y, m)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(quantile_loss(model(xv), yv, mv))
        sched.step(vl)
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or ep == ARGS.epochs - 1:
            print(f"  seed {seed} epoch {ep:2d}  val pinball {vl:.4f}  best {best:.4f}")
        if bad >= 8:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best


def predict_gru(models, wins):
    out = []
    for b in range(0, len(wins), 256):
        chunk = wins[b : b + 256]
        T = max(g for _, _, _, g in chunk) + 1
        x, _, _ = make_batch([(a, c, i, g, None) for a, c, i, g in chunk], max(T, G_MAX + 1))
        with torch.no_grad():
            pr = torch.stack([m(x) for m in models]).mean(0).numpy()  # seed ensemble
        for n, (lq0, lq1, i0, g) in enumerate(chunk):
            it = interp_log(lq0, lq1, g)
            r = np.sort(pr[n, : g + 1, :], axis=1)  # ascending: q10, q50, q90
            full = np.full((3, g + 1), np.nan)
            for j, c in enumerate((1, 0, 2)):  # rows are (median, lower, upper)
                full[j] = it + r[:, c]
                full[j, 0], full[j, g] = lq0, lq1
            out.append(full)
    return out


# %% 5. train everything
t0 = time.time()
print("\n=== training GBM ===")
GBM = fit_gbm()
print("\n=== training GRU ===")
GRUS = []
for sd in range(ARGS.seeds):
    mdl, vb = fit_gru(sd)
    GRUS.append(mdl)
print(f"training done in {time.time() - t0:.0f} s")

MODEL_NAMES = ["B0 linear log-Q", "B1 linear Q", "GBM", "GRU"]


def predict_all(wins):
    """wins: list of (lq0, lq1, i0, g). Returns {model: list of (3,g+1) log-Q arrays (med, lo, hi)}."""
    res = {}
    res["B0 linear log-Q"] = [np.vstack([interp_log(a, c, g)] * 3) for a, c, i, g in wins]
    res["B1 linear Q"] = [
        np.vstack([np.log(np.exp(a) + (np.exp(c) - np.exp(a)) * np.arange(g + 1) / g)] * 3)
        for a, c, i, g in wins
    ]
    res["GBM"] = predict_gbm(GBM, wins)
    res["GRU"] = predict_gru(GRUS, wins)
    return res


# %% 6. metrics
def metrics(obs_log, pred_log, lo_log=None, hi_log=None, base_log=None):
    o, p = np.exp(obs_log), np.exp(pred_log)
    err = p - o
    d = dict(
        N=len(o),
        RMSE=float(np.sqrt(np.mean(err**2))),
        MAE=float(np.mean(np.abs(err))),
        MAPE_pct=float(100 * np.mean(np.abs(err) / o)),
        NSE=float(1 - np.sum(err**2) / np.sum((o - o.mean()) ** 2)),
        RMSE_log=float(np.sqrt(np.mean((pred_log - obs_log) ** 2))),
        bias_log=float(np.mean(pred_log - obs_log)),
    )
    if base_log is not None:
        d["skill_vs_B0_log"] = float(
            1 - np.mean((pred_log - obs_log) ** 2) / np.mean((base_log - obs_log) ** 2)
        )
    if lo_log is not None:
        d["coverage80_pct"] = float(100 * np.mean((obs_log >= lo_log) & (obs_log <= hi_log)))
        d["band_ratio_q90_q10"] = float(np.median(np.exp(hi_log - lo_log)))
    return d


def collect(wins, truths, res, tag_rows):
    """Flatten interior days of every window into one long frame per model."""
    rows = []
    for n, ((a, c, i0, g), tr) in enumerate(zip(wins, truths)):
        k = np.arange(1, g)
        idx = i0 + k
        for mname in MODEL_NAMES:
            arr = res[mname][n]
            df = pd.DataFrame(
                {
                    "win": n,
                    "g": g,
                    "k": k,
                    "date": DAYS[idx],
                    "obs_log": tr[1:g],
                    "med": arr[0, 1:g],
                    "lo": arr[1, 1:g],
                    "hi": arr[2, 1:g],
                    "base": res["B0 linear log-Q"][n][0, 1:g],
                    "model": mname,
                }
            )
            for key, v in tag_rows[n].items():
                df[key] = v
            rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out["season"] = season_of(out["date"].dt.month.values)
    return out


def summarize(df, by):
    rec = []
    for keys, sub in df.groupby(by + ["model"], sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        has_band = sub.model.iloc[0] in ("GBM", "GRU")
        m = metrics(
            sub.obs_log.values,
            sub.med.values,
            sub.lo.values if has_band else None,
            sub.hi.values if has_band else None,
            sub.base.values,
        )
        # peak error per window
        pe = []
        for _, w in sub.groupby("win"):
            if len(w) >= 3:
                pe.append(
                    abs(np.exp(w.med.max()) - np.exp(w.obs_log.max())) / np.exp(w.obs_log.max())
                )
        m["peak_err_median_pct"] = float(100 * np.median(pe)) if pe else np.nan
        rec.append(dict(zip(by + ["model"], keys), **m))
    return pd.DataFrame(rec)


# %% 7. evaluation A: simulated schedule on the measured test years (gap grid)
print("\n=== Evaluation A: measured test period, gap grid ===")
wins, truths, tags = [], [], []
for g in EVAL_GAPS:
    for i in anchors_in(T_TEST, g):
        wins.append((LQ[i], LQ[i + g], i, g))
        truths.append(LQ[i : i + g + 1])
        tags.append({"gap": g})
resA = predict_all(wins)
dfA = collect(wins, truths, resA, tags)
tabA_gap = summarize(dfA, ["gap"])
tabA_all = summarize(dfA.assign(all="all"), ["all"])
tabA_season = summarize(dfA, ["season"])
tabA_gs = summarize(dfA, ["gap", "season"])
for name, t in [
    ("A_by_gap", tabA_gap),
    ("A_overall", tabA_all),
    ("A_by_season", tabA_season),
    ("A_by_gap_season", tabA_gs),
]:
    t.to_csv(f"{OUT}/{name}.csv", index=False)
print(tabA_all.round(3).to_string())
print(
    tabA_gap[["gap", "model", "RMSE_log", "NSE", "MAPE_pct", "skill_vs_B0_log", "coverage80_pct"]]
    .round(3)
    .to_string()
)

# %% 8. evaluation B: the REAL SWOT schedule, gauge Q at the endpoints
real = None
if ARGS.swot and os.path.exists(ARGS.swot):
    sw = pd.read_csv(ARGS.swot, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    real = sw
    print(f"\n=== Evaluation B: real SWOT schedule ({len(sw)} dates) ===")
    winsB, truthsB, tagsB, winsC, tagsC = [], [], [], [], []
    for a, b in zip(sw.date[:-1], sw.date[1:]):
        i, j = day_idx(a), day_idx(b)
        g = j - i
        if g < 2 or g > G_MAX or not window_ok(i, g):
            continue
        kind = "measured" if b <= LAST_MEASURED else "rating"
        winsB.append((LQ[i], LQ[j], i, g))
        truthsB.append(LQ[i : j + 1])
        tagsB.append({"gap": g, "q_source": kind, "t0": a})
        # end-to-end: SWOT-derived Q at endpoints instead of gauge
        qa = float(sw.loc[sw.date == a, "Q_season"].iloc[0])
        qb = float(sw.loc[sw.date == b, "Q_season"].iloc[0])
        winsC.append((np.log(qa), np.log(qb), i, g))
        tagsC.append({"gap": g, "q_source": kind, "t0": a})
    resB = predict_all(winsB)
    dfB = collect(winsB, truthsB, resB, tagsB)
    tabB_src = summarize(dfB, ["q_source"])
    tabB_all = summarize(dfB.assign(all="all"), ["all"])
    tabB_season = summarize(dfB, ["season"])
    resC = predict_all(winsC)
    dfC = collect(winsC, truthsB, resC, tagsC)
    # the baseline column for C is the SWOT-endpoint interpolation, so also score vs gauge-endpoint B0 of B
    tabC_src = summarize(dfC, ["q_source"])
    tabC_all = summarize(dfC.assign(all="all"), ["all"])
    tabC_season = summarize(dfC, ["season"])
    for name, t in [
        ("B_real_by_source", tabB_src),
        ("B_real_overall", tabB_all),
        ("B_real_by_season", tabB_season),
        ("C_swot_endpoints_by_source", tabC_src),
        ("C_swot_endpoints_overall", tabC_all),
        ("C_swot_endpoints_by_season", tabC_season),
    ]:
        t.to_csv(f"{OUT}/{name}.csv", index=False)
    cols = ["model", "N", "RMSE", "NSE", "MAPE_pct", "RMSE_log", "bias_log", "coverage80_pct"]
    print("B (gauge endpoints):\n", tabB_all[cols].round(3).to_string())
    print("C (SWOT-derived endpoints, end to end):\n", tabC_all[cols].round(3).to_string())
else:
    print("No --swot file given: skipping evaluations B and C.")

# %% 9. product: daily discharge with an uncertainty band between SWOT overpasses
if real is not None:
    prod = []
    pairs = []
    for a, b in zip(real.date[:-1], real.date[1:]):
        i, j = day_idx(a), day_idx(b)
        g = j - i
        if g < 2:
            continue
        qa = float(real.loc[real.date == a, "Q_season"].iloc[0])
        qb = float(real.loc[real.date == b, "Q_season"].iloc[0])
        pairs.append((np.log(qa), np.log(qb), i, min(g, 103)))
    # windows longer than the training range are clipped in the GRU input scale only via g/G_MAX;
    # flag them so you do not over-trust them
    resP = predict_all(pairs)
    for n, (a, c, i0, g) in enumerate(pairs):
        for k in range(g + 1):
            idx = i0 + k
            prod.append(
                dict(
                    date=DAYS[idx].date(),
                    gap_days=g,
                    k=k,
                    Q_gauge=float(np.exp(LQ[idx])) if np.isfinite(LQ[idx]) else np.nan,
                    Q_linear=float(np.exp(resP["B0 linear log-Q"][n][0, k])),
                    Q_GBM=float(np.exp(resP["GBM"][n][0, k])),
                    Q_GBM_p10=float(np.exp(resP["GBM"][n][1, k])),
                    Q_GBM_p90=float(np.exp(resP["GBM"][n][2, k])),
                    Q_GRU=float(np.exp(resP["GRU"][n][0, k])),
                    Q_GRU_p10=float(np.exp(resP["GRU"][n][1, k])),
                    Q_GRU_p90=float(np.exp(resP["GRU"][n][2, k])),
                    gap_outside_training_range=bool(g > G_MAX),
                )
            )
    prod = pd.DataFrame(prod).drop_duplicates(subset="date", keep="first")
    prod.to_csv(f"{OUT}/daily_Q_between_swot_overpasses.csv", index=False)
    print(f"daily product: {len(prod)} days written")

# %% 10. figures
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = {
    "obs": "#0b0b0b",
    "B0 linear log-Q": "#9a9a95",
    "GBM": "#1baf7a",
    "GRU": "#2a78d6",
    "band": "#2a78d6",
}
plt.rcParams.update(
    {
        "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)

# 10a. skill vs gap length
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for m in ["B0 linear log-Q", "B1 linear Q", "GBM", "GRU"]:
    s = tabA_gap[tabA_gap.model == m]
    col = C.get(m, "#eb6834")
    ax[0].plot(s.gap, s.RMSE_log, "o-", label=m, color=col)
    ax[1].plot(s.gap, s.MAPE_pct, "o-", label=m, color=col)
ax[0].set_xlabel("gap between overpasses (days)")
ax[0].set_ylabel("RMSE of log Q (lower is better)")
ax[1].set_xlabel("gap between overpasses (days)")
ax[1].set_ylabel("MAPE of Q (%)")
ax[0].set_title("Error grows with gap length")
ax[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_error_vs_gap.png", dpi=160)
plt.close(fig)

# 10b. by season, gap 21
fig, ax = plt.subplots(figsize=(7, 4))
s21 = tabA_gs[tabA_gs.gap == 21]
seasons = ["Monsoon", "Post-monsoon", "Dry"]
w = 0.2
for j, m in enumerate(MODEL_NAMES):
    v = [float(s21[(s21.season == se) & (s21.model == m)].RMSE_log.iloc[0]) for se in seasons]
    ax.bar(np.arange(3) + (j - 1.5) * w, v, w, label=m, color=C.get(m, "#eb6834"))
ax.set_xticks(range(3))
ax.set_xticklabels(seasons)
ax.set_ylabel("RMSE of log Q, 21-day gap")
ax.set_title("Where the bridge helps: error by season (test 2023-24)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_error_by_season_gap21.png", dpi=160)
plt.close(fig)

# 10c. example windows (21-day, test years): one wet, one dry, one with a peak
g = 21
cands = anchors_in(T_TEST, g)
pick = []
for want in ("Monsoon", "Dry", "Post-monsoon"):
    sel = [i for i in cands if season_of(np.array([MONTH[i + g // 2]]))[0] == want]
    if sel:
        pick.append(sel[len(sel) // 2])
peak = max(cands, key=lambda i: np.nanmax(LQ[i : i + g + 1]) - max(LQ[i], LQ[i + g]))
pick.append(peak)
wins_e = [(LQ[i], LQ[i + g], i, g) for i in pick]
res_e = predict_all(wins_e)
fig, axs = plt.subplots(2, 2, figsize=(11, 7))
for ax, i, n in zip(axs.ravel(), pick, range(len(pick))):
    d = DAYS[i : i + g + 1]
    ax.plot(d, np.exp(LQ[i : i + g + 1]), color=C["obs"], lw=2, label="gauge (truth)")
    ax.plot(
        d,
        np.exp(res_e["B0 linear log-Q"][n][0]),
        color=C["B0 linear log-Q"],
        ls="--",
        label="linear (log Q)",
    )
    ax.plot(d, np.exp(res_e["GBM"][n][0]), color=C["GBM"], label="GBM")
    ax.plot(d, np.exp(res_e["GRU"][n][0]), color=C["GRU"], label="GRU")
    ax.fill_between(
        d,
        np.exp(res_e["GRU"][n][1]),
        np.exp(res_e["GRU"][n][2]),
        color=C["band"],
        alpha=0.15,
        label="GRU 10-90 %",
    )
    ax.scatter([d[0], d[-1]], [np.exp(LQ[i]), np.exp(LQ[i + g])], color=C["obs"], zorder=5, s=25)
    ax.set_ylabel("Q (m3/s)")
    ax.set_title(f"{d[0].date()}  (21-day gap)", fontsize=10)
    ax.tick_params(axis="x", rotation=30)
axs[0, 0].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_example_windows.png", dpi=160)
plt.close(fig)

# 10d. real schedule time series
if real is not None:
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(
        pd.to_datetime(prod.date), prod.Q_gauge, color=C["obs"], lw=1, label="gauge (daily truth)"
    )
    ax.plot(
        pd.to_datetime(prod.date),
        prod.Q_GRU,
        color=C["GRU"],
        lw=1.2,
        label="GRU from SWOT-derived Q",
    )
    ax.fill_between(
        pd.to_datetime(prod.date),
        prod.Q_GRU_p10,
        prod.Q_GRU_p90,
        color=C["band"],
        alpha=0.18,
        label="10-90 %",
    )
    ax.scatter(
        real.date,
        real.Q_season,
        s=14,
        color="#eb6834",
        zorder=5,
        label="SWOT overpass Q (seasonal n)",
    )
    ax.set_yscale("log")
    ax.set_ylabel("Q (m3/s)")
    ax.legend(frameon=False, ncol=4, fontsize=8)
    ax.set_title("Daily discharge between SWOT overpasses (Aug 2023 - Jul 2026)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_daily_between_overpasses.png", dpi=160)
    plt.close(fig)

# %% 11. save run notes
with open(f"{OUT}/RUN_NOTES.txt", "w") as f:
    f.write(
        f"Gauge QC: {QC}\nTrain {T_TRAIN}  Val {T_VAL}  Test {T_TEST}\n"
        f"GRU seeds {ARGS.seeds}, epochs {ARGS.epochs}; train log-Q mean {TRAIN_MU:.3f} sd {TRAIN_SD:.3f}\n"
        "Rating-curve days after 2024-11-20 are derived from stage: skill there is optimistic.\n"
    )
print("\nAll outputs in", OUT)
