"""
Follow-up experiments for the final paper (instructor feedback on the draft).

Every part uses the same split seeds (10-14), features, models and tuning protocol as experiments.py, and imports its
code so the definitions cannot drift apart. Each test set is scored once per part.

Parts (run all with `python extensions.py`, or one with `python extensions.py --part main`):
  main      Same 80/20 splits as Table 1. Re-runs the 5-fold CV tuning (this reproduces the draft's choices and Q-hat
            exactly), then caches the out-of-fold (OOF) and test quantiles of the chosen configurations. From the cache,
            `analyze` computes, with no further fitting:
              * symmetric CQR (the draft's method)                       [Romano et al. 2019]
              * asymmetric CQR: lower and upper ends calibrated separately at level 1 - alpha/2 each
                                                                        [Romano et al. 2019, asymmetric variant]
              * censoring-aware CQR: an upper bound whose raw estimate is at the $500,001 cap is never pulled below it
              * Mondrian CQR: a separate Q-hat within each quintile of the baseline's predicted value
              * cross-conformal Q-hat from a fresh fold assignment (isolates the reuse of the tuning folds)
              * other confidence levels (50%-95%) for the baseline, GBM CQR and QRF CQR (appendix)
  dropcap   Cap option (a): drop the 965 capped districts from training and test, re-tune, refit, re-calibrate.
  split     Split conformal: hold out 25% of each training set as a calibration set; tune by 5-fold CV and fit on the
            other 75% only; compute Q-hat on the calibration set. Finite-sample marginal guarantee [Lei et al. 2018].
  blocked   Region-blocked test: districts are grouped into 50 spatial blocks (k-means on latitude/longitude) and whole
            blocks are held out as the test set. Run twice: with random inner CV folds (as in the main pipeline) and
            with block-grouped inner folds, so tuning and calibration see the same kind of shift as the test set.
  widegrid  Robustness: re-tune GBM and QRF over a wider grid (appendix).
  analyze   Build all tables/figures/macros for the paper from the CSVs and caches.

Outputs: results/ext/*.csv, results/cache/*.npz, paper/tables/ext_*.tex, paper/tables/ext_macros.tex, paper/figures/*.pdf
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split
from sklearn.pipeline import Pipeline

import experiments as E

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "ext")
CACHE = os.path.join(HERE, "results", "cache")
TAB = os.path.join(HERE, "paper", "tables")
FIG = os.path.join(HERE, "paper", "figures")
SEEDS = [10, 11, 12, 13, 14]
ALPHA = E.ALPHA
LOG_CAP = np.log(E.CAP)
LEVELS = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]                       # nominal coverage levels for the appendix
QRF_QS = sorted({round(a / 2, 4) for a in (1 - np.array(LEVELS))} | {round(1 - a / 2, 4) for a in (1 - np.array(LEVELS))})
N_BLOCKS = 50

WIDE_GRIDS = {
    # draft grid chose the boundary min_samples_leaf=100 for GBM and min_samples_leaf=5, max_features=0.6 for QRF,
    # so the wider grid extends past those boundaries as well as adding learning rate / iterations / trees
    "gbm": E.grid(learning_rate=[0.05, 0.1], max_iter=[200, 500], max_leaf_nodes=[31, 63],
                  min_samples_leaf=[100, 200, 400]),
    "qrf": E.grid(n_estimators=[200, 500], min_samples_leaf=[2, 3, 5], max_features=[0.6, 1.0]),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Fitting helpers (fold-agnostic versions of the logic in experiments.py)
# ---------------------------------------------------------------------------------------------------------------------
def fit_pair(kind, params, seed, X, ly, qs):
    """Fit one model family and return a predict(X) -> (n, len(qs)) function on the log scale."""
    if kind == "gbm":
        prep = E.make_preprocessor().fit(X)
        Z = prep.transform(X)
        ms = [E.HistGradientBoostingRegressor(loss="quantile", quantile=q, early_stopping=False, random_state=seed,
                                              **params).fit(Z, ly) for q in qs]
        return lambda Xn: np.column_stack([m.predict(prep.transform(Xn)) for m in ms])
    prep = E.make_preprocessor().fit(X)
    qrf = E.QuantileRegressionForest(n_jobs=-1, random_state=seed, **params).fit(prep.transform(X), ly)
    return lambda Xn: qrf.predict_quantiles(prep.transform(Xn), qs)


def oof_quantiles(kind, params, seed, X, ly, folds, qs):
    oof = np.empty((len(ly), len(qs)))
    for tr, va in folds:
        oof[va] = fit_pair(kind, params, seed, X.iloc[tr], ly[tr], qs)(X.iloc[va])
    return oof


def sort_pair(q):
    return np.sort(q, axis=1)


def tune(kind, grid, seed, X, y, folds, tag=""):
    """Same rule as experiments.TunedQuantileIntervals: pick the config with the lowest mean OOF interval score."""
    ly = np.log(y)
    rows, best = [], None
    for c, params in enumerate(grid, 1):
        t0 = time.time()
        oof = sort_pair(oof_quantiles(kind, params, seed, X, ly, folds, [E.Q_LO, E.Q_HI]))
        lo, hi = np.exp(oof[:, 0]), np.exp(oof[:, 1])
        score = E.interval_score(y, lo, hi).mean()
        rows.append({**params, "cv_interval_score": score, "cv_coverage": np.mean(E.is_covered(y, lo, hi)),
                     "cv_mean_width": np.mean(hi - lo)})
        if best is None or score < best[0]:
            best = (score, params, oof)
        log(f"  {tag} {kind} config {c}/{len(grid)} {params}: CV IS ${score / 1e3:.1f}k ({time.time() - t0:.0f}s)")
    return best[1], best[2], pd.DataFrame(rows)


def baseline_oof(X, ly, folds):
    oof = np.empty(len(ly))
    for tr, va in folds:
        p = Pipeline([("prep", E.make_preprocessor()), ("m", LinearRegression())]).fit(X.iloc[tr], ly[tr])
        oof[va] = p.predict(X.iloc[va])
    full = Pipeline([("prep", E.make_preprocessor()), ("m", LinearRegression())]).fit(X, ly)
    return oof, full


# ---------------------------------------------------------------------------------------------------------------------
# Conformal corrections (all on the log scale; Q > 0 widens)
# ---------------------------------------------------------------------------------------------------------------------
def q_sym(lo, hi, ly, alpha=ALPHA):
    """Draft's CQR: one Q-hat from E_i = max(lo_i - ly_i, ly_i - hi_i) at level 1 - alpha."""
    return E.conformal_quantile(np.maximum(lo - ly, ly - hi), 1 - alpha)


def q_asym(lo, hi, ly, alpha=ALPHA):
    """Asymmetric CQR (Romano et al. 2019, asymmetric variant): each end calibrated on its own score at level 1 - alpha/2."""
    return E.conformal_quantile(lo - ly, 1 - alpha / 2), E.conformal_quantile(ly - hi, 1 - alpha / 2)


def at_cap(hi_log):
    return hi_log >= LOG_CAP - 1e-9


def q_cens(lo, hi, ly, alpha=ALPHA):
    """Censoring-aware CQR. For a district whose raw upper quantile already reaches the cap, the latent upper quantile
    is only known to be >= $500,001, so the interval's upper end is max(hi + Q, log cap) and is reported as
    '>= $500,001'. These intervals are nested in Q, so the usual conformal quantile of the scores applies; the upper
    part of the score is -inf for such districts because any recorded value (<= cap) is below the upper end."""
    up = np.where(at_cap(hi), -np.inf, ly - hi)
    return E.conformal_quantile(np.maximum(lo - ly, up), 1 - alpha)


def _out(lo, hi):
    # ends are not swapped: an inverted interval is an empty conformal set (covers nothing, length 0; see E.width)
    return np.exp(lo), np.exp(hi)


def apply_sym(lo, hi, Q):
    return _out(lo - Q, hi + Q)


def apply_asym(lo, hi, Qs):
    return _out(lo - Qs[0], hi + Qs[1])


def apply_cens(lo, hi, Q):
    up = np.where(at_cap(hi), np.maximum(hi + Q, LOG_CAP), hi + Q)
    return _out(lo - Q, up)


def apply_cens_asym(lo, hi, Qs):
    up = np.where(at_cap(hi), np.maximum(hi + Qs[1], LOG_CAP), hi + Qs[1])
    return _out(lo - Qs[0], up)


def q_cens_asym(lo, hi, ly, alpha=ALPHA):
    """Asymmetric + censoring-aware: lower end as in asymmetric CQR; upper end calibrated only on districts whose raw
    upper quantile is below the cap (at-cap upper ends are never moved below the cap)."""
    up = np.where(at_cap(hi), -np.inf, ly - hi)
    return E.conformal_quantile(lo - ly, 1 - alpha / 2), E.conformal_quantile(up, 1 - alpha / 2)


def mondrian_groups(pred_log, edges):
    return np.digitize(pred_log, edges)


def q_mondrian(lo, hi, ly, groups, alpha=ALPHA):
    return {g: q_sym(lo[groups == g], hi[groups == g], ly[groups == g], alpha) for g in np.unique(groups)}


def apply_mondrian(lo, hi, groups, Qs):
    Q = np.array([Qs[g] for g in groups])
    return _out(lo - Q, hi + Q)


# ---------------------------------------------------------------------------------------------------------------------
# Scoring. Two conventions for the capped districts:
#   as recorded  : y = 500,001 is treated as the value (the draft's Table 1)
#   cap option b : an upper bound >= cap is reported as ">= $500,001"; a capped district (true value >= cap) is covered
#                  iff lo <= cap <= hi, which is now an unambiguous statement; widths are measured to min(hi, cap).
# For coverage the two conventions agree number-for-number (the recorded value *is* the cap); option (b) changes what the
# number means and the width. Interval scores under (b) use hi_b = min(hi, cap); the miss penalty is unchanged.
# ---------------------------------------------------------------------------------------------------------------------
def metrics(y, lo, hi, pred_bin=None):
    cov = E.is_covered(y, lo, hi)
    capped = y >= E.CAP
    hi_b = np.minimum(hi, E.CAP)
    r = {
        "n": len(y), "coverage": cov.mean(), "cov_uncapped": cov[~capped].mean(),
        "cov_capped": cov[capped].mean() if capped.any() else np.nan, "n_capped": int(capped.sum()),
        "below": (y < lo * (1 - 1e-9)).mean(), "above": (y > hi * (1 + 1e-9)).mean(),
        "mean_width": E.width(lo, hi).mean(), "mean_width_b": E.width(lo, hi_b).mean(), "n_empty": int(np.sum(lo > hi)),
        "interval_score": E.interval_score(y, lo, hi).mean(), "interval_score_b": E.interval_score(y, lo, hi_b).mean(),
        "share_open_top": (hi >= E.CAP * (1 - 1e-9)).mean(),
    }
    if pred_bin is not None:
        for b in E.PRED_LABELS:
            m = np.asarray(pred_bin == b)
            r[f"cov_{b}"] = cov[m].mean()
            r[f"k_{b}"], r[f"n_{b}"] = int(cov[m].sum()), int(m.sum())
    r["k_capped"] = int(cov[capped].sum())
    return r


# ---------------------------------------------------------------------------------------------------------------------
# Part: main (same splits as Table 1) -> cache
# ---------------------------------------------------------------------------------------------------------------------
def part_main(seeds):
    X_all, y_all = E.load_data()
    os.makedirs(CACHE, exist_ok=True)
    chosen = []
    for seed in seeds:
        log(f"=== main, seed {seed} ===")
        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=E.TEST_SIZE, random_state=seed)
        ly = np.log(y_tr)
        folds = list(KFold(E.N_FOLDS, shuffle=True, random_state=seed).split(X_tr))
        fresh = list(KFold(E.N_FOLDS, shuffle=True, random_state=seed + 1000).split(X_tr))
        base_oof, base_full = baseline_oof(X_tr, ly, folds)
        c = {"y_tr": y_tr, "y_te": y_te, "base_oof": base_oof, "base_te": base_full.predict(X_te)}

        for kind in ("gbm", "qrf"):
            params, oof80, _ = tune(kind, E.GRIDS[kind], seed, X_tr, y_tr, folds, tag=f"seed {seed}")
            chosen.append({"seed": seed, "model": kind, "params": str(params)})
            c[f"{kind}_oof_80"] = oof80
            if kind == "qrf":
                # one forest gives every quantile: OOF + test for all levels at once
                c["qrf_oof_all"] = oof_quantiles(kind, params, seed, X_tr, ly, folds, QRF_QS)
                c["qrf_te_all"] = fit_pair(kind, params, seed, X_tr, ly, QRF_QS)(X_te)
                c["qrf_oof_fresh"] = sort_pair(oof_quantiles(kind, params, seed, X_tr, ly, fresh, [E.Q_LO, E.Q_HI]))
            else:
                for lev in LEVELS:
                    a = 1 - lev
                    qs = [a / 2, 1 - a / 2]
                    key = f"{int(round(lev * 100))}"
                    if lev == 0.80:
                        c[f"gbm_oof_{key}"] = oof80
                    else:
                        c[f"gbm_oof_{key}"] = sort_pair(oof_quantiles(kind, params, seed, X_tr, ly, folds, qs))
                    c[f"gbm_te_{key}"] = sort_pair(fit_pair(kind, params, seed, X_tr, ly, qs)(X_te))
                    log(f"  seed {seed} gbm level {lev:.2f} done")
                c["gbm_oof_fresh"] = sort_pair(oof_quantiles(kind, params, seed, X_tr, ly, fresh, [E.Q_LO, E.Q_HI]))
        np.savez_compressed(os.path.join(CACHE, f"main_seed{seed}.npz"), **c)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(chosen).to_csv(os.path.join(OUT, "main_chosen.csv"), index=False)


# ---------------------------------------------------------------------------------------------------------------------
# Generic pipeline used by dropcap / split / blocked / widegrid
# ---------------------------------------------------------------------------------------------------------------------
def run_pipeline(X_tr, y_tr, X_te, y_te, seed, folds, grids, tag, cal=None, linear_qr=False):
    """Tune on (X_tr, y_tr) with `folds`; fit on all of X_tr. If cal=(X_cal, y_cal) is given, Q-hat comes from the
    calibration set (split conformal); otherwise from the OOF predictions of the chosen config (cross-conformal)."""
    ly = np.log(y_tr)
    rows, chosen = {}, []
    base_o, base_full = baseline_oof(X_tr, ly, folds)
    if cal is None:
        r_lo, r_hi = np.quantile(ly - base_o, [E.Q_LO, E.Q_HI])
    else:
        r_lo, r_hi = np.quantile(np.log(cal[1]) - base_full.predict(cal[0]), [E.Q_LO, E.Q_HI])
    m = base_full.predict(X_te)
    rows["LR + CV residuals"] = (np.exp(m + r_lo), np.exp(m + r_hi))
    if linear_qr:
        rows["Linear QR"] = E.LinearQR().fit(X_tr, y_tr).predict_interval(X_te)
    for kind, label in (("gbm", "GBM"), ("qrf", "QRF")):
        params, oof, cvt = tune(kind, grids[kind], seed, X_tr, y_tr, folds, tag=tag)
        model = fit_pair(kind, params, seed, X_tr, ly, [E.Q_LO, E.Q_HI])
        te = sort_pair(model(X_te))
        if cal is None:
            s_lo, s_hi, s_ly = oof[:, 0], oof[:, 1], ly
        else:
            qc = sort_pair(model(cal[0]))
            s_lo, s_hi, s_ly = qc[:, 0], qc[:, 1], np.log(cal[1])
        Q, Qa = q_sym(s_lo, s_hi, s_ly), q_asym(s_lo, s_hi, s_ly)
        rows[f"{label} QR" if kind == "gbm" else label] = (np.exp(te[:, 0]), np.exp(te[:, 1]))
        rows[f"{label} CQR"] = apply_sym(te[:, 0], te[:, 1], Q)
        rows[f"{label} CQR asym"] = apply_asym(te[:, 0], te[:, 1], Qa)
        chosen.append({"seed": seed, "model": label, "params": str(params), "Q": Q, "Q_lo": Qa[0], "Q_hi": Qa[1],
                       "cv_best_is": cvt.cv_interval_score.min()})
    pred_bin = pd.qcut(np.exp(m), 5, labels=E.PRED_LABELS)
    res = [{**metrics(y_te, lo, hi, pred_bin), "seed": seed, "method": name} for name, (lo, hi) in rows.items()]
    return res, chosen


def part_dropcap(seeds):
    X_all, y_all = E.load_data()
    res, ch = [], []
    for seed in seeds:
        log(f"=== dropcap, seed {seed} ===")
        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=E.TEST_SIZE, random_state=seed)
        ktr, kte = y_tr < E.CAP, y_te < E.CAP
        X_tr, y_tr, X_te, y_te = X_tr[ktr], y_tr[ktr], X_te[kte], y_te[kte]
        folds = list(KFold(E.N_FOLDS, shuffle=True, random_state=seed).split(X_tr))
        r, c = run_pipeline(X_tr, y_tr, X_te, y_te, seed, folds, E.GRIDS, f"dropcap {seed}")
        res += r
        ch += c
    save(res, ch, "dropcap")


def part_split(seeds):
    X_all, y_all = E.load_data()
    res, ch = [], []
    for seed in seeds:
        log(f"=== split conformal, seed {seed} ===")
        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=E.TEST_SIZE, random_state=seed)
        X_pr, X_cal, y_pr, y_cal = train_test_split(X_tr, y_tr, test_size=0.25, random_state=seed)
        folds = list(KFold(E.N_FOLDS, shuffle=True, random_state=seed).split(X_pr))
        r, c = run_pipeline(X_pr, y_pr, X_te, y_te, seed, folds, E.GRIDS, f"split {seed}", cal=(X_cal, y_cal))
        res += r
        ch += c
    save(res, ch, "split")


def spatial_blocks(X):
    km = KMeans(N_BLOCKS, n_init=10, random_state=0).fit(X[["latitude", "longitude"]].to_numpy())
    return km.labels_


def part_blocked(seeds):
    X_all, y_all = E.load_data()
    blocks = spatial_blocks(X_all)
    pd.DataFrame({"block": blocks, "latitude": X_all.latitude, "longitude": X_all.longitude}).to_csv(
        os.path.join(OUT, "blocks.csv"), index=False)
    res, ch = [], []
    for seed in seeds:
        tr, te = next(GroupShuffleSplit(1, test_size=E.TEST_SIZE, random_state=seed).split(X_all, groups=blocks))
        X_tr, X_te, y_tr, y_te = X_all.iloc[tr], X_all.iloc[te], y_all[tr], y_all[te]
        g_tr = blocks[tr]
        for inner in ("random", "blocked"):
            log(f"=== blocked test, {inner} inner folds, seed {seed} (n_test={len(te)}) ===")
            if inner == "random":
                folds = list(KFold(E.N_FOLDS, shuffle=True, random_state=seed).split(X_tr))
            else:
                folds = list(GroupKFold(E.N_FOLDS).split(X_tr, groups=g_tr))
            r, c = run_pipeline(X_tr, y_tr, X_te, y_te, seed, folds, E.GRIDS, f"blocked/{inner} {seed}",
                                linear_qr=(inner == "random"))
            for x in r:
                x["inner"] = inner
            for x in c:
                x["inner"] = inner
            res += r
            ch += c
    save(res, ch, "blocked")


def part_widegrid(seeds):
    X_all, y_all = E.load_data()
    res, ch = [], []
    for seed in seeds:
        log(f"=== wide grid, seed {seed} ===")
        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=E.TEST_SIZE, random_state=seed)
        folds = list(KFold(E.N_FOLDS, shuffle=True, random_state=seed).split(X_tr))
        r, c = run_pipeline(X_tr, y_tr, X_te, y_te, seed, folds, WIDE_GRIDS, f"wide {seed}")
        res += r
        ch += c
    save(res, ch, "widegrid")


def save(res, ch, name):
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(res).to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    pd.DataFrame(ch).to_csv(os.path.join(OUT, f"{name}_chosen.csv"), index=False)
    log(f"saved results/ext/{name}.csv")


# ---------------------------------------------------------------------------------------------------------------------
# Analysis of the main-split cache
# ---------------------------------------------------------------------------------------------------------------------
def load_cache(seed):
    return dict(np.load(os.path.join(CACHE, f"main_seed{seed}.npz")))


def qrf_cols(c, lev):
    a = 1 - lev
    i, j = QRF_QS.index(round(a / 2, 4)), QRF_QS.index(round(1 - a / 2, 4))
    return (sort_pair(c["qrf_oof_all"][:, [i, j]]), sort_pair(c["qrf_te_all"][:, [i, j]]))


def _cens_misses(y, lo, hi):
    """Capped test districts missed by censoring-aware CQR, and how many of those have the lower end above the cap."""
    miss = (y >= E.CAP) & ~E.is_covered(y, lo, hi)
    return {"cens_capped_missed": int(miss.sum()), "cens_missed_lo_above_cap": int(np.sum(miss & (lo > E.CAP * (1 + 1e-9))))}


def analyze_main(seeds):
    rows, lev_rows, qhat_rows, mech = [], [], [], []
    for seed in seeds:
        c = load_cache(seed)
        y_tr, y_te = c["y_tr"], c["y_te"]
        ly = np.log(y_tr)
        pred_bin = pd.qcut(np.exp(c["base_te"]), 5, labels=E.PRED_LABELS)
        edges = np.quantile(c["base_oof"], [0.2, 0.4, 0.6, 0.8])
        g_tr, g_te = mondrian_groups(c["base_oof"], edges), mondrian_groups(c["base_te"], edges)
        r_lo, r_hi = np.quantile(ly - c["base_oof"], [E.Q_LO, E.Q_HI])
        ints = {"LR + CV residuals": (np.exp(c["base_te"] + r_lo), np.exp(c["base_te"] + r_hi))}
        for label, (oof, te, fresh) in {
            "GBM": (c["gbm_oof_80"], c["gbm_te_80"], c["gbm_oof_fresh"]),
            "QRF": (qrf_cols(c, 0.8)[0], qrf_cols(c, 0.8)[1], c["qrf_oof_fresh"]),
        }.items():
            lo, hi, tlo, thi = oof[:, 0], oof[:, 1], te[:, 0], te[:, 1]
            Q, Qa, Qc = q_sym(lo, hi, ly), q_asym(lo, hi, ly), q_cens(lo, hi, ly)
            Qm = q_mondrian(lo, hi, ly, g_tr)
            Qf = q_sym(fresh[:, 0], fresh[:, 1], ly)
            ints[f"{label} raw"] = (np.exp(tlo), np.exp(thi))
            ints[f"{label} CQR"] = apply_sym(tlo, thi, Q)
            ints[f"{label} CQR asym"] = apply_asym(tlo, thi, Qa)
            ints[f"{label} CQR cens"] = apply_cens(tlo, thi, Qc)
            Qca = q_cens_asym(lo, hi, ly)
            ints[f"{label} CQR cens asym"] = apply_cens_asym(tlo, thi, Qca)
            ints[f"{label} CQR Mondrian"] = apply_mondrian(tlo, thi, g_te, Qm)
            ints[f"{label} CQR fresh folds"] = apply_sym(tlo, thi, Qf)
            qhat_rows.append({"seed": seed, "model": label, "Q": Q, "Q_lo": Qa[0], "Q_hi": Qa[1], "Q_cens": Qc,
                              "Q_fresh": Qf, "Q_ca_lo": Qca[0], "Q_ca_hi": Qca[1], "n_cross_sym": int(np.sum(tlo - Q > thi + Q)), **{f"Q_mond_{E.PRED_LABELS[g]}": v for g, v in Qm.items()}})
            capped = y_te >= E.CAP
            mech.append({"seed": seed, "model": label, "n_capped": int(capped.sum()),
                         "raw_hi_at_cap": np.mean(at_cap(thi[capped])),
                         "raw_hi_at_cap_all": np.mean(at_cap(thi)),
                         "train_capped_upper_score_pos": np.mean((ly - hi)[y_tr >= E.CAP] > 0),
                         "sym_hi_reaches_cap": np.mean(thi[capped] + Q >= LOG_CAP - 1e-9),
                         "asym_hi_reaches_cap": np.mean(thi[capped] + Qa[1] >= LOG_CAP - 1e-9),
                         **_cens_misses(y_te, *ints[f"{label} CQR cens"])})
        for name, (lo, hi) in ints.items():
            rows.append({**metrics(y_te, lo, hi, pred_bin), "seed": seed, "method": name})

        # other confidence levels (appendix)
        for lev in LEVELS:
            a = 1 - lev
            key = f"{int(round(lev * 100))}"
            rl, rh = np.quantile(ly - c["base_oof"], [a / 2, 1 - a / 2])
            L = {"LR + CV residuals": (np.exp(c["base_te"] + rl), np.exp(c["base_te"] + rh))}
            for label, (oof, te) in {"GBM": (c[f"gbm_oof_{key}"], c[f"gbm_te_{key}"]), "QRF": qrf_cols(c, lev)}.items():
                L[f"{label} CQR"] = apply_sym(te[:, 0], te[:, 1], q_sym(oof[:, 0], oof[:, 1], ly, a))
                L[f"{label} CQR asym"] = apply_asym(te[:, 0], te[:, 1], q_asym(oof[:, 0], oof[:, 1], ly, a))
            for name, (lo, hi) in L.items():
                cov = E.is_covered(y_te, lo, hi)
                lev_rows.append({"seed": seed, "level": lev, "method": name, "coverage": cov.mean(),
                                 "cov_uncapped": cov[y_te < E.CAP].mean(), "cov_capped": cov[y_te >= E.CAP].mean(),
                                 "mean_width": E.width(lo, hi).mean(),
                                 "interval_score": E.interval_score(y_te, lo, hi, alpha=a).mean()})
    os.makedirs(OUT, exist_ok=True)
    out = {"main_variants": pd.DataFrame(rows), "levels": pd.DataFrame(lev_rows), "qhat": pd.DataFrame(qhat_rows),
           "cap_mechanism": pd.DataFrame(mech)}
    for k, v in out.items():
        v.to_csv(os.path.join(OUT, f"{k}.csv"), index=False)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Tables, macros and figures
# ---------------------------------------------------------------------------------------------------------------------
def agg(df, by="method", order=None):
    g = df.groupby(by, sort=False)
    s = g.mean(numeric_only=True)
    sd = g.std(numeric_only=True).add_suffix("_sd")
    s = pd.concat([s, sd], axis=1)
    for b in E.PRED_LABELS:
        if f"k_{b}" in df:
            s[f"pooled_{b}"] = g[f"k_{b}"].sum() / g[f"n_{b}"].sum()
    if "k_capped" in df:
        s["pooled_capped"] = g["k_capped"].sum() / g["n_capped"].sum()
    if order is not None:
        s = s.reindex([o for o in order if o in s.index])
    return s


def fmt_cov(r, col="coverage"):
    return f"${r[col]:.3f} \\pm {r[col + '_sd']:.3f}$"


def k(x):
    return f"{x / 1e3:.1f}"


def tex_table(path, header, colspec, lines):
    body = [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", header + r" \\", r"\midrule"] + lines + \
           [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(body) + "\n")


def worst_q(r):
    return min(r[f"pooled_{b}"] for b in E.PRED_LABELS)


def build_outputs(main):
    os.makedirs(TAB, exist_ok=True)
    mac = {}

    # ---- cap + calibration variants (main text) ----------------------------------------------------------------
    order = ["LR + CV residuals", "GBM CQR", "GBM CQR asym", "GBM CQR cens", "GBM CQR cens asym", "QRF raw", "QRF CQR",
             "QRF CQR asym", "QRF CQR cens", "QRF CQR cens asym"]
    names = {"LR + CV residuals": "LR+res (baseline)", "GBM CQR": "GBM CQR, symmetric (draft)",
             "GBM CQR asym": "GBM CQR, asymmetric", "GBM CQR cens": "GBM CQR, censoring-aware (c)",
             "QRF raw": "QRF, raw", "QRF CQR": "QRF CQR, symmetric (draft)", "QRF CQR asym": "QRF CQR, asymmetric",
             "QRF CQR cens": "QRF CQR, censoring-aware (c)", "GBM CQR Mondrian": "GBM CQR, Mondrian",
             "GBM CQR cens asym": "GBM CQR, asym.\\ + censoring-aware", "QRF CQR cens asym": "QRF CQR, asym.\\ + censoring-aware",
             "QRF CQR Mondrian": "QRF CQR, Mondrian"}
    v = agg(main["main_variants"])
    dc = agg(pd.read_csv(os.path.join(OUT, "dropcap.csv")))
    lines = []
    for mth in order:
        r = v.loc[mth]
        lines.append(f"{names[mth]} & {fmt_cov(r)} & {r.cov_uncapped:.3f} & {r.pooled_capped:.2f} & "
                     f"{r.pooled_Q5:.2f} & {k(r.mean_width_b)} & {k(r.interval_score)} \\\\")
        if mth in ("LR + CV residuals", "GBM CQR cens asym"):
            lines.append(r"\addlinespace")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{7}{l}{\emph{(a) capped districts dropped from training and test; claims limited to "
                 r"values below \$500{,}001}} \\")
    for mth, nm in (("LR + CV residuals", "LR+res (baseline)"), ("GBM CQR", "GBM CQR, symmetric"),
                    ("GBM CQR asym", "GBM CQR, asymmetric"), ("QRF CQR", "QRF CQR, symmetric"),
                    ("QRF CQR asym", "QRF CQR, asymmetric")):
        r = dc.loc[mth]
        lines.append(f"{nm} & {fmt_cov(r)} & {r.cov_uncapped:.3f} & --- & {r.pooled_Q5:.2f} & {k(r.mean_width_b)} & "
                     f"{k(r.interval_score)} \\\\")
    tex_table(os.path.join(TAB, "ext_cap.tex"),
              r"Method & Coverage & Uncapped & Capped & Top pred.\ quintile & Width (b) (\$k) & Interval score (\$k)",
              "lcccccc", lines)

    # Mondrian (appendix-size table, also referenced in the text)
    lines = []
    for mth in ("LR + CV residuals", "GBM CQR", "GBM CQR Mondrian", "QRF CQR", "QRF CQR Mondrian"):
        r = v.loc[mth]
        qs = " & ".join(f"{r[f'pooled_{b}']:.2f}" for b in E.PRED_LABELS)
        lines.append(f"{names[mth]} & {fmt_cov(r)} & {qs} & {r.pooled_capped:.2f} & {k(r.mean_width)} & "
                     f"{k(r.interval_score)} \\\\")
    tex_table(os.path.join(TAB, "ext_mondrian.tex"),
              r"Method & Coverage & Q1 & Q2 & Q3 & Q4 & Q5 & Capped & Width (\$k) & IS (\$k)", "lccccccccc", lines)

    # ---- split vs cross conformal ----------------------------------------------------------------------------------
    sp = agg(pd.read_csv(os.path.join(OUT, "split.csv")))
    lines = []
    for mth, nm in (("LR + CV residuals", "LR+res (baseline)"), ("GBM CQR", "GBM CQR, symmetric"),
                    ("GBM CQR asym", "GBM CQR, asymmetric"), ("QRF CQR", "QRF CQR, symmetric"),
                    ("QRF CQR asym", "QRF CQR, asymmetric")):
        a = v.loc[mth]
        f = v.loc[mth.replace(" asym", "") + " fresh folds"] if mth in ("GBM CQR", "QRF CQR") else None
        s = sp.loc[mth]
        fcell = f"{fmt_cov(f)}" if f is not None else "---"
        lines.append(f"{nm} & {fmt_cov(a)} & {fcell} & {fmt_cov(s)} & {k(a.mean_width)} & {k(s.mean_width)} & "
                     f"{k(a.interval_score)} & {k(s.interval_score)} \\\\")
    tex_table(os.path.join(TAB, "ext_split.tex"),
              r"& \multicolumn{3}{c}{Coverage} & \multicolumn{2}{c}{Width (\$k)} & \multicolumn{2}{c}{Interval score (\$k)} \\"
              "\n" r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}" "\n"
              r"Method & Cross (tuning folds) & Cross (fresh folds) & Split & Cross & Split & Cross & Split",
              "lccccccc", lines)

    # ---- region-blocked ------------------------------------------------------------------------------------------
    bl = pd.read_csv(os.path.join(OUT, "blocked.csv"))
    br, bb = agg(bl[bl.inner == "random"]), agg(bl[bl.inner == "blocked"])
    lines = []
    for mth, nm in (("LR + CV residuals", "LR+res (baseline)"), ("Linear QR", "Linear QR"), ("GBM QR", "GBM QR"),
                    ("GBM CQR", "GBM CQR, symmetric"), ("GBM CQR asym", "GBM CQR, asymmetric"), ("QRF", "QRF"),
                    ("QRF CQR", "QRF CQR, symmetric"), ("QRF CQR asym", "QRF CQR, asymmetric")):
        a = br.loc[mth]
        if mth in bb.index:
            b = bb.loc[mth]
            bcell = f"{fmt_cov(b)} & {k(b.mean_width)} & {k(b.interval_score)}"
        else:
            bcell = "--- & --- & ---"
        lines.append(f"{nm} & {fmt_cov(a)} & {k(a.mean_width)} & {k(a.interval_score)} & {bcell} \\\\")
    tex_table(os.path.join(TAB, "ext_blocked.tex"),
              r"& \multicolumn{3}{c}{Random inner folds} & \multicolumn{3}{c}{Block-grouped inner folds} \\"
              "\n" r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" "\n"
              r"Method & Coverage & Width (\$k) & IS (\$k) & Coverage & Width (\$k) & IS (\$k)", "lcccccc", lines)

    # ---- levels (appendix) ----------------------------------------------------------------------------------------
    lv = main["levels"]
    g = lv.groupby(["level", "method"], sort=False)
    L = g.mean(numeric_only=True).join(g.std(numeric_only=True).add_suffix("_sd"))
    lines = []
    for lev in LEVELS:
        cells = []
        for mth in ("LR + CV residuals", "GBM CQR", "GBM CQR asym", "QRF CQR", "QRF CQR asym"):
            r = L.loc[(lev, mth)]
            cells.append(f"{r.coverage:.3f} / {k(r.mean_width)}")
        lines.append(f"{lev:.2f} & " + " & ".join(cells) + r" \\")
    tex_table(os.path.join(TAB, "ext_levels.tex"),
              r"Nominal & LR+res & GBM CQR & GBM CQR asym. & QRF CQR & QRF CQR asym.", "lccccc", lines)

    # ---- wide grid (appendix) -------------------------------------------------------------------------------------
    wpath = os.path.join(OUT, "widegrid.csv")
    if os.path.exists(wpath):
        wg = agg(pd.read_csv(wpath))
        wc = pd.read_csv(os.path.join(OUT, "widegrid_chosen.csv"))
        lines = []
        for mth, nm in (("GBM CQR", "GBM CQR"), ("GBM CQR asym", "GBM CQR, asymmetric"), ("QRF CQR", "QRF CQR"),
                        ("QRF CQR asym", "QRF CQR, asymmetric")):
            a, b = v.loc[mth], wg.loc[mth]
            lines.append(f"{nm} & {fmt_cov(a)} & {fmt_cov(b)} & {k(a.mean_width)} & {k(b.mean_width)} & "
                         f"{k(a.interval_score)} & {k(b.interval_score)} \\\\")
        tex_table(os.path.join(TAB, "ext_widegrid.tex"),
                  r"& \multicolumn{2}{c}{Coverage} & \multicolumn{2}{c}{Width (\$k)} & \multicolumn{2}{c}{IS (\$k)} \\"
                  "\n" r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
                  r"Method & Draft grid & Wide grid & Draft & Wide & Draft & Wide", "lcccccc", lines)
        lines = []
        for _, r in wc.iterrows():
            p = r.params.replace("{", "").replace("}", "").replace("'", "").replace("_", r"\_")
            lines.append(f"{r.seed} & {r.model} & {p} & ${r.Q:+.4f}$ \\\\")
        tex_table(os.path.join(TAB, "ext_widegrid_chosen.tex"), r"Seed & Model & Selected (wide grid) & $\hat Q$",
                  "llll", lines)
        wraw = pd.read_csv(wpath)
        r = wraw[wraw.method == "QRF CQR asym"]
        mac["WgQrfAsymCov"] = f"{r.coverage.mean():.3f}"
        mac["WgQrfAsymCapped"] = f"{r.k_capped.sum() / r.n_capped.sum():.2f}"
        r = wraw[wraw.method == "QRF CQR"]
        mac["WgQrfCapped"] = f"{r.k_capped.sum() / r.n_capped.sum():.2f}"
        q = wc[wc.model == "QRF"]
        mac["WgQrfQhiMaxAbs"] = f"{q.Q_hi.abs().max():.4f}"
        for lab, key in (("GBM CQR", "WgGbm"), ("QRF CQR", "WgQrf")):
            mac[f"{key}Cov"] = f"{wg.loc[lab].coverage:.3f}"
            mac[f"{key}IS"] = k(wg.loc[lab].interval_score)
            mac[f"{key}Width"] = k(wg.loc[lab].mean_width)

    # ---- macros ---------------------------------------------------------------------------------------------------
    mech = main["cap_mechanism"].groupby("model").mean(numeric_only=True)
    qh = main["qhat"].groupby("model").mean(numeric_only=True)
    tags = {"LR + CV residuals": "Base", "GBM CQR": "GbmSym", "GBM CQR asym": "GbmAsym", "GBM CQR cens": "GbmCens",
            "QRF raw": "QrfRaw", "QRF CQR": "QrfSym", "QRF CQR asym": "QrfAsym", "QRF CQR cens": "QrfCens",
            "GBM CQR Mondrian": "GbmMond", "QRF CQR Mondrian": "QrfMond", "GBM CQR fresh folds": "GbmFresh",
            "QRF CQR fresh folds": "QrfFresh", "GBM raw": "GbmRaw", "GBM CQR cens asym": "GbmCA",
            "QRF CQR cens asym": "QrfCA"}
    for mth, t in tags.items():
        r = v.loc[mth]
        mac[f"X{t}Cov"] = f"{r.coverage:.3f}"
        mac[f"X{t}CovSD"] = f"{r.coverage_sd:.3f}"
        mac[f"X{t}Uncap"] = f"{r.cov_uncapped:.3f}"
        mac[f"X{t}Capped"] = f"{r.pooled_capped:.2f}"
        mac[f"X{t}QFive"] = f"{r.pooled_Q5:.2f}"
        mac[f"X{t}QOne"] = f"{r.pooled_Q1:.2f}"
        mac[f"X{t}Worst"] = f"{worst_q(r):.2f}"
        mac[f"X{t}Width"] = k(r.mean_width)
        mac[f"X{t}WidthB"] = k(r.mean_width_b)
        mac[f"X{t}IS"] = k(r.interval_score)
        mac[f"X{t}Open"] = f"{100 * r.share_open_top:.1f}"
    for lab, t in (("GBM", "Gbm"), ("QRF", "Qrf")):
        q = qh.loc[lab]
        mac[f"Q{t}Sym"] = f"{q.Q:+.3f}"
        mac[f"Q{t}Lo"] = f"{q.Q_lo:+.3f}"
        mac[f"Q{t}Hi"] = f"{q.Q_hi:+.3f}"
        mac[f"Q{t}Cens"] = f"{q.Q_cens:+.3f}"
        mac[f"Q{t}Fresh"] = f"{q.Q_fresh:+.4f}"
        mac[f"Q{t}SymFour"] = f"{q.Q:+.4f}"
        mac[f"Q{t}CALo"] = f"{q.Q_ca_lo:+.3f}"
        mac[f"Q{t}CAHi"] = f"{q.Q_ca_hi:+.3f}"
        mac[f"Q{t}HiMax"] = f"{main['qhat'][main['qhat'].model == lab].Q_hi.max():+.4f}"
        mac[f"N{t}Cross"] = f"{main['qhat'][main['qhat'].model == lab].n_cross_sym.sum()}"
        m = mech.loc[lab]
        mac[f"M{t}RawAtCap"] = f"{100 * m.raw_hi_at_cap:.0f}"
        mac[f"M{t}SymReach"] = f"{100 * m.sym_hi_reaches_cap:.0f}"
        mac[f"M{t}AsymReach"] = f"{100 * m.asym_hi_reaches_cap:.0f}"
        mac[f"M{t}TrainCapUp"] = f"{100 * m.train_capped_upper_score_pos:.0f}"
        ms = main["cap_mechanism"][main["cap_mechanism"].model == lab]
        mac[f"M{t}CensMissed"] = f"{ms.cens_capped_missed.sum()}"
        mac[f"M{t}CensMissedLo"] = f"{ms.cens_missed_lo_above_cap.sum()}"
        mac[f"M{t}NCapped"] = f"{ms.n_capped.sum()}"
    for mth, t in (("LR + CV residuals", "Base"), ("GBM CQR", "GbmSym"), ("GBM CQR asym", "GbmAsym"),
                   ("QRF CQR", "QrfSym"), ("QRF CQR asym", "QrfAsym")):
        r = dc.loc[mth]
        mac[f"D{t}Cov"] = f"{r.coverage:.3f}"
        mac[f"D{t}QFive"] = f"{r.pooled_Q5:.2f}"
        mac[f"D{t}Width"] = k(r.mean_width)
        mac[f"D{t}IS"] = k(r.interval_score)
        s = sp.loc[mth]
        mac[f"S{t}Cov"] = f"{s.coverage:.3f}"
        mac[f"S{t}CovSD"] = f"{s.coverage_sd:.3f}"
        mac[f"S{t}Width"] = k(s.mean_width)
        mac[f"S{t}IS"] = k(s.interval_score)
    for mth, t in (("LR + CV residuals", "Base"), ("Linear QR", "LinQR"), ("GBM QR", "GbmRaw"), ("GBM CQR", "GbmSym"),
                   ("GBM CQR asym", "GbmAsym"), ("QRF", "QrfRaw"), ("QRF CQR", "QrfSym"), ("QRF CQR asym", "QrfAsym")):
        for tbl, pre in ((br, "BR"), (bb, "BB")):
            if mth in tbl.index:
                r = tbl.loc[mth]
                mac[f"{pre}{t}Cov"] = f"{r.coverage:.3f}"
                mac[f"{pre}{t}CovSD"] = f"{r.coverage_sd:.3f}"
                mac[f"{pre}{t}Width"] = k(r.mean_width)
                mac[f"{pre}{t}IS"] = k(r.interval_score)
    blk = pd.read_csv(os.path.join(OUT, "blocked.csv"))
    mac["BlockTestN"] = f"{blk[blk.inner == 'random'].groupby('seed').n.first().mean():,.0f}".replace(",", "{,}")
    mac["BlockTestNMin"] = f"{blk.groupby('seed').n.first().min():,}".replace(",", "{,}")
    mac["BlockTestNMax"] = f"{blk.groupby('seed').n.first().max():,}".replace(",", "{,}")
    mac["NBlocks"] = str(N_BLOCKS)
    dcn = pd.read_csv(os.path.join(OUT, "dropcap.csv"))
    mac["DropTestN"] = f"{dcn.groupby('seed').n.first().mean():,.0f}".replace(",", "{,}")
    for lev in (0.5, 0.95):
        for mth, t in (("LR + CV residuals", "Base"), ("GBM CQR", "Gbm"), ("QRF CQR", "Qrf"), ("QRF CQR asym", "QrfAsym")):
            r = L.loc[(lev, mth)]
            mac[f"L{'Fifty' if lev == 0.5 else 'NinetyFive'}{t}Cov"] = f"{r.coverage:.3f}"
    lvl = lv[lv.method.isin(["GBM CQR", "QRF CQR", "QRF CQR asym", "GBM CQR asym"])].groupby(["level", "method"]).coverage.mean()
    mac["LevMaxDev"] = f"{(lvl - lvl.index.get_level_values('level')).abs().max():.3f}"
    g_l = lv[lv.method == "GBM CQR"].groupby("level").coverage.mean()
    mac["LevGbmMaxDev"] = f"{(g_l - g_l.index.values).abs().max():.3f}"
    bq = pd.read_csv(os.path.join(OUT, "blocked_chosen.csv"))
    for lab, t in (("GBM", "Gbm"), ("QRF", "Qrf")):
        for inner, pre in (("random", "BR"), ("blocked", "BB")):
            mac[f"{pre}{t}Q"] = f"{bq[(bq.model == lab) & (bq.inner == inner)].Q.mean():+.3f}"
    bg = blk[(blk.method == "GBM CQR") & (blk.inner == "blocked")].coverage
    mac["BBGbmSymCovMin"], mac["BBGbmSymCovMax"] = f"{bg.min():.2f}", f"{bg.max():.2f}"
    spl = pd.read_csv(os.path.join(OUT, "split.csv"))
    for lab, t in (("GBM CQR", "Gbm"), ("QRF CQR", "Qrf")):
        mac[f"S{t}SymIScost"] = k(sp.loc[lab].interval_score - v.loc[lab].interval_score)
        mac[f"S{t}CovGap"] = f"{(1 - ALPHA) - sp.loc[lab].coverage:.3f}"
        mac[f"S{t}CovSE"] = f"{spl[spl.method == lab].coverage.std() / np.sqrt(len(spl[spl.method == lab])):.4f}"
    mac["SQrfCapped"] = f"{spl[spl.method == 'QRF CQR'].k_capped.sum() / spl[spl.method == 'QRF CQR'].n_capped.sum():.2f}"
    lb = lv[lv.method == "LR + CV residuals"].groupby("level")[["mean_width"]].mean()
    for lab, t in (("GBM CQR", "Gbm"),):
        lg = lv[lv.method == lab].groupby("level")[["mean_width"]].mean()
        red = 100 * (1 - lg.mean_width / lb.mean_width)
        mac[f"Lev{t}RedMin"], mac[f"Lev{t}RedMax"] = f"{red.min():.0f}", f"{red.max():.0f}"
    names_mac = "".join(f"\\newcommand{{\\{kk}}}{{{vv}}}\n" for kk, vv in mac.items())
    open(os.path.join(TAB, "ext_macros.tex"), "w").write(names_mac)
    make_cap_figure(main)
    log("wrote paper/tables/ext_*.tex and ext_macros.tex")


def make_cap_figure(main):
    """Coverage by predicted quintile and for capped districts: symmetric vs asymmetric vs censoring-aware CQR."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = main["main_variants"]
    SURFACE, INK2, MUTED, GRID, AXIS = "#ffffff", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
    plt.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 7,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "legend.frameon": False,
    })
    show = [("CQR", "symmetric (draft)", "#2a78d6"), ("CQR asym", "asymmetric", "#1baf7a"),
            ("CQR cens", "censoring-aware", "#eb6834"), ("CQR cens asym", "asym. + censoring-aware", "#6250d6")]
    cats = E.PRED_LABELS + ["capped"]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.3), sharey=True)
    for ax, model in zip(axes, ("QRF", "GBM")):
        x = np.arange(len(cats))
        ax.axhline(1 - ALPHA, color=MUTED, lw=0.9, ls="--", zorder=1)
        for j, (suf, lab, col) in enumerate(show):
            d = v[v.method == f"{model} {suf}"]
            ks = [d[f"k_{b}"].sum() for b in E.PRED_LABELS] + [d.k_capped.sum()]
            ns = [d[f"n_{b}"].sum() for b in E.PRED_LABELS] + [d.n_capped.sum()]
            p = np.array(ks) / np.array(ns)
            se = np.sqrt(p * (1 - p) / np.array(ns))
            ax.errorbar(x + (j - 1.5) * 0.17, p, yerr=1.96 * se, fmt="o", ms=3.2, color=col, mec=SURFACE, mew=0.6,
                        elinewidth=1, capsize=0, label=lab, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(cats)
        ax.set_title(f"({'a' if model == 'QRF' else 'b'}) {model} CQR", loc="left", color="#0b0b0b")
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Predicted-value quintile, and capped districts")
    axes[0].set_ylabel("Test coverage (95% CI)")
    axes[0].set_ylim(0.0, 1.0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04), handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "cap_correction.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "cap_correction.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["main", "dropcap", "split", "blocked", "widegrid", "analyze", "all"],
                    default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    parts = ["main", "dropcap", "split", "blocked", "widegrid", "analyze"] if args.part == "all" else [args.part]
    for p in parts:
        t0 = time.time()
        if p == "analyze":
            build_outputs(analyze_main(args.seeds))
        else:
            globals()[f"part_{p}"](args.seeds)
        log(f"part {p} finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
