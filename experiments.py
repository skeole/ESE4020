"""
Experiments for the draft paper:
  "Do 80% prediction intervals for California district house values cover 80%?"

Methods (all model log price; intervals are converted back to dollars):
  1. LR + CV residuals  (course baseline)  OLS; interval = prediction + 10th/90th pct of 5-fold out-of-fold residuals
  2. Linear QR                              linear quantile regression at tau = 0.1, 0.9 (untuned, as in the baseline report)
  3. GBM QR / 4. GBM CQR                    gradient-boosted quantile regression, tuned by 5-fold CV; CQR = + conformal correction
  5. QRF    / 6. QRF CQR                    quantile regression forest, tuned by 5-fold CV;        CQR = + conformal correction

Protocol: for each split seed, 80/20 train/test. Everything (tuning, residuals, conformal scores) uses only the 80% training
part via 5-fold CV. The 20% test part is scored once.

Usage:
  python experiments.py                 # final run: seeds 10-14 (fresh; seeds 0-4 were spent on the baseline report)
  python experiments.py --quick         # fast smoke test on dev seed 0, small grids; writes to results_quick/
Outputs: results/*.csv, paper/figures/*.pdf, paper/tables/*.tex, paper/tables/macros.tex
"""
import argparse
import itertools
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, QuantileRegressor
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA = 0.20                      # 80% intervals
Q_LO, Q_HI = ALPHA / 2, 1 - ALPHA / 2
CAP = 500_001                     # top-code of median_house_value
TEST_SIZE = 0.20
N_FOLDS = 5
N_BOOT = 2000

# ---------------------------------------------------------------------------------------------------------------------
# Data (identical features to the baseline notebook)
# ---------------------------------------------------------------------------------------------------------------------
NUM_FEATS = ["longitude", "latitude", "housing_median_age", "median_income",
             "log_rooms_per_household", "bedrooms_per_room",
             "log_population_per_household", "log_households"]
CAT_FEATS = ["ocean_proximity"]


def load_data():
    df = pd.read_csv(os.path.join(HERE, "housing.csv"))
    d = df.copy()
    d["rooms_per_household"] = d.total_rooms / d.households
    d["bedrooms_per_room"] = d.total_bedrooms / d.total_rooms          # NaN where total_bedrooms is NaN
    d["population_per_household"] = d.population / d.households
    d["log_rooms_per_household"] = np.log(d.rooms_per_household)
    d["log_population_per_household"] = np.log(d.population_per_household)
    d["log_households"] = np.log(d.households)
    return d[NUM_FEATS + CAT_FEATS], d["median_house_value"].to_numpy(float)


def make_preprocessor():
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", num, NUM_FEATS), ("cat", cat, CAT_FEATS)])


# ---------------------------------------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------------------------------------
def interval_score(y, lo, hi, alpha=ALPHA):
    """Gneiting & Raftery (2007) interval score, per point; lower is better. Equals (2/alpha) x the sum of the two
    pinball losses, so it rewards narrow intervals and charges 2/alpha per dollar of miss."""
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)


def conformal_quantile(scores, level):
    """ceil((n+1) level)-th smallest score: the finite-sample-corrected quantile used by split/cross conformal."""
    n = len(scores)
    k = int(np.ceil((n + 1) * level))
    return np.inf if k > n else np.sort(scores)[k - 1]


# ---------------------------------------------------------------------------------------------------------------------
# Baseline and linear QR (same definitions as the baseline notebook)
# ---------------------------------------------------------------------------------------------------------------------
class ResidualIntervalLR:
    name = "LR + CV residuals"

    def __init__(self, seed):
        self.seed = seed

    def fit(self, X, y):
        ly = np.log(y)
        oof = np.empty(len(y))
        for tr, va in KFold(N_FOLDS, shuffle=True, random_state=self.seed).split(X):
            p = Pipeline([("prep", make_preprocessor()), ("m", LinearRegression())]).fit(X.iloc[tr], ly[tr])
            oof[va] = p.predict(X.iloc[va])
        self.r_lo_, self.r_hi_ = np.quantile(ly - oof, [Q_LO, Q_HI])
        self.pipe_ = Pipeline([("prep", make_preprocessor()), ("m", LinearRegression())]).fit(X, ly)
        return self

    def predict_log(self, X):
        return self.pipe_.predict(X)

    def predict_interval(self, X):
        m = self.predict_log(X)
        return np.exp(m + self.r_lo_), np.exp(m + self.r_hi_)


class LinearQR:
    name = "Linear QR"

    def fit(self, X, y):
        ly = np.log(y)
        self.models_ = [Pipeline([("prep", make_preprocessor()),
                                  ("m", QuantileRegressor(quantile=q, alpha=0.0, solver="highs"))]).fit(X, ly)
                        for q in (Q_LO, Q_HI)]
        return self

    def predict_interval(self, X):
        q = np.sort(np.column_stack([m.predict(X) for m in self.models_]), axis=1)   # fix rare crossings
        return np.exp(q[:, 0]), np.exp(q[:, 1])


# ---------------------------------------------------------------------------------------------------------------------
# Quantile regression forest (Meinshausen 2006)
# ---------------------------------------------------------------------------------------------------------------------
class QuantileRegressionForest:
    """Random forest that keeps the training targets in each leaf. The weight of training point i for query x is the
    average over trees of 1[i shares x's leaf] / leaf size; quantiles are read off the weighted empirical CDF.
    Training targets are sorted before fitting so the sparse weight matrix's columns are in ascending-y order, which
    lets one global cumsum + searchsorted return every quantile for every query."""

    def __init__(self, **rf_kwargs):
        self.rf = RandomForestRegressor(**rf_kwargs)

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        order = np.argsort(y, kind="stable")
        X, self.y_sorted_ = X[order], y[order]
        self.rf.fit(X, self.y_sorted_)
        node_counts = [est.tree_.node_count for est in self.rf.estimators_]
        self.offsets_ = np.concatenate([[0], np.cumsum(node_counts)[:-1]])
        self.n_nodes_, self.T_ = int(sum(node_counts)), len(node_counts)
        leaves = (self.rf.apply(X) + self.offsets_).ravel()
        leaf_size = np.bincount(leaves, minlength=self.n_nodes_)
        rows = np.repeat(np.arange(len(X)), self.T_)
        self.M_ = sparse.csr_matrix((1.0 / (self.T_ * leaf_size[leaves]), (leaves, rows)),
                                    shape=(self.n_nodes_, len(X)))
        return self

    def _weights(self, X):
        leaves = self.rf.apply(np.asarray(X, float)) + self.offsets_
        nq = len(leaves)
        Q = sparse.csr_matrix((np.ones(leaves.size), (np.repeat(np.arange(nq), self.T_), leaves.ravel())),
                              shape=(nq, self.n_nodes_))
        W = (Q @ self.M_).tocsr()
        W.sort_indices()
        return W

    def _quantiles(self, W, qs):
        cs = np.cumsum(W.data)
        start, end = W.indptr[:-1], W.indptr[1:]
        base = np.where(start > 0, cs[np.maximum(start - 1, 0)], 0.0)
        total = cs[end - 1] - base
        out = np.empty((W.shape[0], len(qs)))
        for j, q in enumerate(qs):
            pos = np.clip(np.searchsorted(cs, base + q * total - 1e-12, side="left"), start, end - 1)
            out[:, j] = self.y_sorted_[W.indices[pos]]
        return out

    def predict_quantiles(self, X, qs, batch=2000):
        X = np.asarray(X, float)
        return np.vstack([self._quantiles(self._weights(X[i:i + batch]), qs) for i in range(0, len(X), batch)])


# ---------------------------------------------------------------------------------------------------------------------
# Tuned quantile models + cross-conformal calibration
# ---------------------------------------------------------------------------------------------------------------------
class QuantilePair:
    """Lower/upper conditional quantiles of log price from one model family."""

    def __init__(self, kind, params, seed):
        self.kind, self.params, self.seed = kind, params, seed

    def fit(self, X, ly):
        self.prep_ = make_preprocessor().fit(X)
        Z = self.prep_.transform(X)
        if self.kind == "gbm":
            self.models_ = [HistGradientBoostingRegressor(loss="quantile", quantile=q, early_stopping=False,
                                                          random_state=self.seed, **self.params).fit(Z, ly)
                            for q in (Q_LO, Q_HI)]
        else:
            self.qrf_ = QuantileRegressionForest(n_jobs=-1, random_state=self.seed, **self.params).fit(Z, ly)
        return self

    def predict_q(self, X):
        Z = self.prep_.transform(X)
        if self.kind == "gbm":
            q = np.column_stack([m.predict(Z) for m in self.models_])
        else:
            q = self.qrf_.predict_quantiles(Z, [Q_LO, Q_HI])
        return np.sort(q, axis=1)


class TunedQuantileIntervals:
    """5-fold CV inside the training set picks hyperparameters by mean interval score. The winning configuration's
    out-of-fold quantiles give the conformity scores E_i = max(lo_i - log y_i, log y_i - hi_i); the CQR correction
    Q = ceil((n+1)(1-alpha))-th smallest E_i is applied on the log scale (i.e. multiplicatively in dollars). This is the
    cross-conformal analogue of the baseline's out-of-fold residuals, and needs no separate calibration split."""

    def __init__(self, kind, grid, seed):
        self.kind, self.grid, self.seed = kind, grid, seed

    def fit(self, X, y):
        ly = np.log(y)
        folds = list(KFold(N_FOLDS, shuffle=True, random_state=self.seed).split(X))
        rows, best = [], None
        for c, params in enumerate(self.grid, 1):
            t0 = time.time()
            oof = np.empty((len(ly), 2))
            for f, (tr, va) in enumerate(folds, 1):
                oof[va] = QuantilePair(self.kind, params, self.seed).fit(X.iloc[tr], ly[tr]).predict_q(X.iloc[va])
                print(f"\r    {self.kind.upper()} config {c}/{len(self.grid)}  fold {f}/{N_FOLDS}", end="", flush=True)
            lo, hi = np.exp(oof[:, 0]), np.exp(oof[:, 1])
            score = interval_score(y, lo, hi).mean()
            cov = np.mean(is_covered(y, lo, hi))
            rows.append({**params, "cv_interval_score": score, "cv_coverage": cov, "cv_mean_width": np.mean(hi - lo)})
            if best is None or score < best[0]:
                best = (score, params, oof)
            short = ", ".join(f"{k}={v}" for k, v in params.items() if k != "n_estimators")
            print(f"\r    {self.kind.upper()} config {c}/{len(self.grid)} [{short}]: CV interval score "
                  f"${score / 1e3:.1f}k, coverage {cov:.3f} ({time.time() - t0:.0f}s)"
                  f"{'  <- best so far' if best[1] is params else ''}", flush=True)
        print(f"    refitting {self.kind.upper()} on the full training set...", flush=True)
        self.cv_table_ = pd.DataFrame(rows)
        self.params_ = best[1]
        oof = best[2]
        self.qhat_ = conformal_quantile(np.maximum(oof[:, 0] - ly, ly - oof[:, 1]), 1 - ALPHA)
        self.model_ = QuantilePair(self.kind, self.params_, self.seed).fit(X, ly)
        return self

    def predict_interval(self, X, conformal):
        q = self.model_.predict_q(X)
        adj = self.qhat_ if conformal else 0.0
        # A negative correction can push the lower end above the upper end. The conformal set
        # {y : max(lo - y, y - hi) <= Q} is then empty: it covers nothing and has length 0 (see `width`). The ends are
        # deliberately NOT swapped. The draft swapped them, which turned these empty sets into spurious intervals
        # around $500,001 and inflated QRF CQR's coverage of capped districts from 0 to about 0.19.
        return np.exp(q[:, 0] - adj), np.exp(q[:, 1] + adj)


def width(lo, hi):
    """Length of [lo, hi]; an inverted (empty) interval has length 0. The interval score is computed from the ends as
    given, which equals (2/alpha) x the sum of the two pinball losses whether or not the ends are in order."""
    return np.maximum(hi - lo, 0.0)


def grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, vals)) for vals in itertools.product(*axes.values())]


GRIDS = {
    "gbm": grid(learning_rate=[0.1], max_iter=[200], max_leaf_nodes=[15, 31, 63], min_samples_leaf=[20, 100]),
    "qrf": grid(n_estimators=[200], min_samples_leaf=[5, 10, 20], max_features=[0.33, 0.6]),
}
QUICK_GRIDS = {
    "gbm": grid(learning_rate=[0.1], max_iter=[200], max_leaf_nodes=[15, 31]),
    "qrf": grid(n_estimators=[100], min_samples_leaf=[10, 20], max_features=[0.6]),
}

METHODS = ["LR + CV residuals", "Linear QR", "GBM QR", "GBM CQR", "QRF", "QRF CQR"]
SHORT = {"LR + CV residuals": "LR+res (baseline)", "Linear QR": "Linear QR", "GBM QR": "GBM QR",
         "GBM CQR": "GBM CQR", "QRF": "QRF", "QRF CQR": "QRF CQR"}

# ---------------------------------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------------------------------
PRICE_BINS = [0, 100_000, 200_000, 300_000, 400_000, CAP - 1, np.inf]
PRICE_LABELS = ["<100k", "100-200k", "200-300k", "300-400k", "400-500k", "capped"]
PRED_LABELS = ["Q1", "Q2", "Q3", "Q4", "Q5"]


def is_covered(y, lo, hi):
    # relative tolerance: exp(log(500001)) can round to 500000.99999, which would wrongly "miss" capped districts
    return (y >= lo * (1 - 1e-9)) & (y <= hi * (1 + 1e-9))


def evaluate(y, lo, hi, boot_idx):
    covered = is_covered(y, lo, hi)
    w = width(lo, hi)
    iscore = interval_score(y, lo, hi)
    capped = y >= CAP
    n, c = len(y), covered.mean()
    w_boot = w[boot_idx].mean(axis=1)
    s_boot = iscore[boot_idx].mean(axis=1)
    return {
        "n": n, "coverage": c, "coverage_se": np.sqrt(c * (1 - c) / n),
        "cov_uncapped": covered[~capped].mean(), "cov_capped": covered[capped].mean(),
        "below": (y < lo).mean(), "above": (y > hi).mean(),
        "mean_width": w.mean(), "width_ci_lo": np.quantile(w_boot, 0.025), "width_ci_hi": np.quantile(w_boot, 0.975),
        "median_width": np.median(w), "n_empty": int(np.sum(lo > hi)),
        "interval_score": iscore.mean(), "is_ci_lo": np.quantile(s_boot, 0.025), "is_ci_hi": np.quantile(s_boot, 0.975),
    }, iscore, covered


def bin_rows(y, lo, hi, true_bin, pred_bin):
    covered = is_covered(y, lo, hi)
    out = []
    for kind, labels in [("true price", true_bin), ("predicted price quintile", pred_bin)]:
        df = pd.DataFrame({"bin": labels, "covered": covered, "width": width(lo, hi)})
        g = df.groupby("bin", observed=False).agg(n=("covered", "size"), k=("covered", "sum"), width=("width", "mean"))
        for b, r in g.iterrows():
            out.append({"bin_type": kind, "bin": str(b), "n": int(r.n), "k": int(r.k), "mean_width": r.width})
    return out


def run(seeds, grids, outdir):
    X_all, y_all = load_data()
    per_seed, bins, tuning, chosen = [], [], [], []
    t_start = time.time()
    for i_seed, seed in enumerate(seeds, 1):
        print(f"=== seed {seed} ({i_seed}/{len(seeds)}) ===", flush=True)
        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=TEST_SIZE, random_state=seed)
        rng = np.random.default_rng(seed)
        boot_idx = rng.integers(0, len(y_te), size=(N_BOOT, len(y_te)))        # shared -> paired comparisons
        intervals = {}

        t0 = time.time()
        print("    fitting baseline (LR + CV residuals)...", flush=True)
        base = ResidualIntervalLR(seed).fit(X_tr, y_tr)
        print("    fitting linear quantile regression (slowest linear step, ~30-60s)...", flush=True)
        intervals["LR + CV residuals"] = base.predict_interval(X_te)
        chosen.append({"seed": seed, "model": "LR + CV residuals", "params": "none",
                       "correction": f"r_lo={base.r_lo_:+.3f}, r_hi={base.r_hi_:+.3f}"})
        intervals["Linear QR"] = LinearQR().fit(X_tr, y_tr).predict_interval(X_te)
        print(f"[seed {seed}] linear models {time.time() - t0:.0f}s", flush=True)

        for kind, label in [("gbm", "GBM"), ("qrf", "QRF")]:
            t0 = time.time()
            m = TunedQuantileIntervals(kind, grids[kind], seed).fit(X_tr, y_tr)
            intervals[f"{label} QR" if kind == "gbm" else label] = m.predict_interval(X_te, conformal=False)
            intervals[f"{label} CQR"] = m.predict_interval(X_te, conformal=True)
            tuning.append(m.cv_table_.assign(seed=seed, model=label))
            chosen.append({"seed": seed, "model": label, "params": str(m.params_),
                           "correction": f"Q={m.qhat_:+.4f}"})
            print(f"[seed {seed}] {label}: best {m.params_}, Q={m.qhat_:+.4f} ({time.time() - t0:.0f}s)", flush=True)

        true_bin = pd.cut(y_te, PRICE_BINS, labels=PRICE_LABELS, right=True)
        pred_bin = pd.qcut(np.exp(base.predict_log(X_te)), 5, labels=PRED_LABELS)   # available at prediction time
        base_is = None
        for name in METHODS:
            lo, hi = intervals[name]
            r, iscore, _ = evaluate(y_te, lo, hi, boot_idx)
            if name == METHODS[0]:
                base_is = iscore
            d = iscore - base_is
            d_boot = d[boot_idx].mean(axis=1)
            r.update(seed=seed, method=name, d_is=d.mean(),
                     d_is_ci_lo=np.quantile(d_boot, 0.025), d_is_ci_hi=np.quantile(d_boot, 0.975))
            per_seed.append(r)
            for b in bin_rows(y_te, lo, hi, true_bin, pred_bin):
                bins.append({**b, "seed": seed, "method": name})
        elapsed = time.time() - t_start
        eta = elapsed / i_seed * (len(seeds) - i_seed)
        print(f"[seed {seed}] done; elapsed {elapsed / 60:.1f} min, ~{eta / 60:.1f} min remaining", flush=True)

    os.makedirs(outdir, exist_ok=True)
    per_seed = pd.DataFrame(per_seed)
    bins = pd.DataFrame(bins)
    tuning = pd.concat(tuning, ignore_index=True)
    chosen = pd.DataFrame(chosen)
    per_seed.to_csv(os.path.join(outdir, "per_seed.csv"), index=False)
    bins.to_csv(os.path.join(outdir, "bins.csv"), index=False)
    tuning.to_csv(os.path.join(outdir, "tuning.csv"), index=False)
    chosen.to_csv(os.path.join(outdir, "chosen.csv"), index=False)
    return per_seed, bins, tuning, chosen


# ---------------------------------------------------------------------------------------------------------------------
# Tables and figures for the paper
# ---------------------------------------------------------------------------------------------------------------------
def summarize(per_seed, bins):
    g = per_seed.groupby("method", sort=False)
    s = pd.DataFrame({
        "coverage": g.coverage.mean(), "coverage_sd": g.coverage.std(), "coverage_se": g.coverage_se.mean(),
        "cov_uncapped": g.cov_uncapped.mean(), "cov_capped": g.cov_capped.mean(),
        "width": g.mean_width.mean(), "width_sd": g.mean_width.std(),
        "width_halfci": ((per_seed.width_ci_hi - per_seed.width_ci_lo) / 2).groupby(per_seed.method).mean(),
        "is": g.interval_score.mean(), "is_sd": g.interval_score.std(),
        "d_is": g.d_is.mean(), "d_is_sd": g.d_is.std(),
        "d_is_sig": (per_seed.d_is_ci_hi < 0).groupby(per_seed.method).sum(),
        "n_seeds": g.size(),
    }).reindex(METHODS)
    pooled = bins.groupby(["method", "bin_type", "bin"], sort=False)[["n", "k"]].sum()
    pooled["coverage"] = pooled.k / pooled.n
    for kind, col in [("true price", "worst_true"), ("predicted price quintile", "worst_pred")]:
        p = pooled.xs(kind, level="bin_type")
        s[col] = p.coverage.groupby(level="method").min()
        s[col.replace("worst", "gap")] = (p.coverage - (1 - ALPHA)).abs().groupby(level="method").max()
    return s, pooled.reset_index()


def write_tables(s, chosen, tuning, tabdir, pooled):
    os.makedirs(tabdir, exist_ok=True)
    n_seeds = int(s.n_seeds.iloc[0])
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Method & Coverage & Uncapped & Mean width (\$k) & Interval score (\$k) & $\Delta$ IS vs.\ baseline (\$k) "
             r"& Worst pred.\ quintile \\",
             r"\midrule"]
    for name, r in s.iterrows():
        dis = "---" if name == METHODS[0] else f"${r.d_is / 1e3:+.1f} \\pm {r.d_is_sd / 1e3:.1f}$ ({int(r.d_is_sig)}/{n_seeds})"
        lines.append(
            f"{SHORT[name]} & ${r.coverage:.3f} \\pm {r.coverage_sd:.3f}$ & {r.cov_uncapped:.3f} & "
            f"${r.width / 1e3:.1f} \\pm {r.width_sd / 1e3:.1f}$ & ${r['is'] / 1e3:.1f} \\pm {r.is_sd / 1e3:.1f}$ & "
            f"{dis} & {r.worst_pred:.3f} \\\\")
        if name in ("Linear QR", "GBM CQR"):
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(tabdir, "main_results.tex"), "w").write("\n".join(lines) + "\n")

    # chosen hyperparameters per seed
    lines = [r"\begin{tabular}{llll}", r"\toprule", r"Seed & Model & CV-selected hyperparameters & Calibration \\",
             r"\midrule"]
    for _, r in chosen.iterrows():
        p = r.params.replace("{", "").replace("}", "").replace("'", "").replace("_", r"\_")
        corr = (r.correction.replace("r_lo=", r"$r_{0.1}=$").replace("r_hi=", r"$r_{0.9}=$")
                .replace("Q=", r"$\hat Q=$"))
        lines.append(f"{r.seed} & {SHORT.get(r.model, r.model)} & {p} & {corr} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(tabdir, "chosen.tex"), "w").write("\n".join(lines) + "\n")

    # macros used in the prose (so the text stays in sync with the numbers)
    def m(name, val):
        return f"\\newcommand{{\\{name}}}{{{val}}}\n"
    b, q, gq, lq = s.loc[METHODS[0]], s.loc["QRF CQR"], s.loc["GBM CQR"], s.loc["Linear QR"]
    mac = "".join([
        m("NSeeds", n_seeds),
        m("BaseCov", f"{b.coverage:.3f}"), m("BaseCovSD", f"{b.coverage_sd:.3f}"), m("BaseCovSE", f"{b.coverage_se:.3f}"),
        m("BaseWidth", f"{b.width / 1e3:.1f}"), m("BaseWidthCI", f"{b.width_halfci / 1e3:.1f}"),
        m("BaseIS", f"{b['is'] / 1e3:.1f}"), m("BaseWorstPred", f"{b.worst_pred:.2f}"), m("BaseWorstTrue", f"{b.worst_true:.2f}"),
        m("LinQRCov", f"{lq.coverage:.3f}"), m("LinQRWidth", f"{lq.width / 1e3:.1f}"), m("LinQRIS", f"{lq['is'] / 1e3:.1f}"),
        m("QrfCov", f"{q.coverage:.3f}"), m("QrfWidth", f"{q.width / 1e3:.1f}"), m("QrfIS", f"{q['is'] / 1e3:.1f}"),
        m("QrfDIS", f"{-q.d_is / 1e3:.1f}"), m("QrfDISpct", f"{-100 * q.d_is / b['is']:.0f}"),
        m("QrfWorstPred", f"{q.worst_pred:.2f}"), m("QrfWorstTrue", f"{q.worst_true:.2f}"),
        m("GbmCov", f"{gq.coverage:.3f}"), m("GbmWidth", f"{gq.width / 1e3:.1f}"), m("GbmIS", f"{gq['is'] / 1e3:.1f}"),
        m("GbmDIS", f"{-gq.d_is / 1e3:.1f}"), m("GbmWorstPred", f"{gq.worst_pred:.2f}"),
        m("QrfRawCov", f"{s.loc['QRF'].coverage:.3f}"), m("GbmRawCov", f"{s.loc['GBM QR'].coverage:.3f}"),
        m("GbmDISpct", f"{-100 * gq.d_is / b['is']:.0f}"), m("GbmWidthPct", f"{100 * (1 - gq.width / b.width):.0f}"),
        m("QrfWidthPct", f"{100 * (1 - q.width / b.width):.0f}"),
        m("QrfCapCov", f"{q.cov_capped:.2f}"), m("QrfRawCapCov", f"{s.loc['QRF'].cov_capped:.2f}"),
        m("QrfUncapCov", f"{q.cov_uncapped:.3f}"), m("GbmCapCov", f"{gq.cov_capped:.2f}"),
        m("BaseCapCov", f"{b.cov_capped:.2f}"),
    ])
    # pooled subgroup coverages quoted in the text
    names = {"LR + CV residuals": "Base", "Linear QR": "LinQR", "GBM CQR": "Gbm", "QRF CQR": "Qrf"}
    bins_tex = {"<100k": "Low", "400-500k": "High", "Q1": "QOne", "Q5": "QFive"}
    for meth, mp in names.items():
        for bin_label, bp in bins_tex.items():
            r = pooled[(pooled.method == meth) & (pooled.bin == bin_label)]
            if len(r):
                mac += m(f"{mp}Cov{bp}", f"{r.coverage.iloc[0]:.2f}")
    open(os.path.join(tabdir, "macros.tex"), "w").write(mac)


def make_figure(pooled, figpath):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURFACE, INK2, MUTED, GRID, AXIS = "#ffffff", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
    show = [("LR + CV residuals", "#2a78d6"), ("Linear QR", "#eb6834"), ("GBM CQR", "#1baf7a"), ("QRF CQR", "#6250d6")]
    plt.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 7,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "legend.frameon": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.35), sharey=True)
    for ax, (kind, labels, title) in zip(axes, [
        ("true price", PRICE_LABELS, "(a) by true value (diagnostic)"),
        ("predicted price quintile", PRED_LABELS, "(b) by predicted-value quintile"),
    ]):
        x = np.arange(len(labels))
        ax.axhline(1 - ALPHA, color=MUTED, lw=0.9, ls="--", zorder=1)
        for j, (name, color) in enumerate(show):
            p = pooled[(pooled.method == name) & (pooled.bin_type == kind)].set_index("bin").reindex(labels)
            se = np.sqrt(p.coverage * (1 - p.coverage) / p.n)
            off = (j - (len(show) - 1) / 2) * 0.17
            ax.errorbar(x + off, p.coverage, yerr=1.96 * se, fmt="o", ms=3.2, color=color, mec=SURFACE, mew=0.6,
                        elinewidth=1, capsize=0, label=SHORT[name], zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=0 if kind != "true price" else 25,
                           ha="center" if kind != "true price" else "right")
        ax.set_title(title, loc="left", color="#0b0b0b")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test coverage (95% CI)")
    lowest = pooled[pooled.method.isin([n for n, _ in show])].coverage.min()
    axes[0].set_ylim(min(0.4, np.floor(lowest * 10) / 10 - 0.05), 1.0)
    axes[1].set_xlabel("Quintile of baseline predicted value")
    axes[0].set_xlabel("True district value ($)")
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04), handletextpad=0.2,
               columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    os.makedirs(os.path.dirname(figpath), exist_ok=True)
    fig.savefig(figpath, bbox_inches="tight")
    fig.savefig(figpath.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[10, 11, 12, 13, 14])
    ap.add_argument("--quick", action="store_true", help="smoke test: dev seed 0, small grids, separate output dirs")
    ap.add_argument("--from-csv", action="store_true", help="skip fitting; rebuild tables/figures from saved CSVs")
    args = ap.parse_args()

    if args.quick:
        seeds, grids, outdir, paperdir = [0], QUICK_GRIDS, os.path.join(HERE, "results_quick"), os.path.join(HERE, "results_quick", "paper")
    else:
        seeds, grids, outdir, paperdir = args.seeds, GRIDS, os.path.join(HERE, "results"), os.path.join(HERE, "paper")

    if args.from_csv:
        per_seed = pd.read_csv(os.path.join(outdir, "per_seed.csv"))
        bins = pd.read_csv(os.path.join(outdir, "bins.csv"))
        tuning = pd.read_csv(os.path.join(outdir, "tuning.csv"))
        chosen = pd.read_csv(os.path.join(outdir, "chosen.csv"))
    else:
        per_seed, bins, tuning, chosen = run(seeds, grids, outdir)

    s, pooled = summarize(per_seed, bins)
    s.to_csv(os.path.join(outdir, "summary.csv"))
    pooled.to_csv(os.path.join(outdir, "bins_pooled.csv"), index=False)
    write_tables(s, chosen, tuning, os.path.join(paperdir, "tables"), pooled)
    make_figure(pooled, os.path.join(paperdir, "figures", "coverage_by_bin.pdf"))
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:,.4f}".format):
        print(s)


if __name__ == "__main__":
    main()
