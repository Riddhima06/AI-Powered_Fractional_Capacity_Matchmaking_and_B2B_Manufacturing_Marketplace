"""
train_model.py - trains and evaluates the ForgeMatch supplier-delivery-risk model (version 2).

Run once:   python train_model.py        (a few minutes on a laptop CPU, no GPU needed)

THE ML PROBLEM
  For an (order, supplier) pair, predict whether the supplier will deliver LATE (positive class = late).
  ForgeMatch ranks eligible suppliers by on-time likelihood = 1 - P(late).

DATA   data/scms_delivery_history.csv - USAID "SCMS Delivery History" (10,324 real orders, 2006-2015).
       We keep supplier-delivered ("Direct Drop") orders with a known PO date.

STEPS
  1. Load + clean, build the target (late = delivered after the scheduled date)
  2. Supplier-history features using ONLY orders delivered before each order's PO date (no leakage)
  3. Chronological split: oldest 80% = development, newest 20% = untouched test set
  4. Feature ablation (which inputs help?) with time-series cross-validation on the development set
  5. Compare algorithms (Logistic Regression, Random Forest, Gradient Boosting, LightGBM, XGBoost) with
     tuning and class-imbalance options, again ONLY on the development set
  6. Choose the best by cross-validated PR-AUC; choose probability calibration and the decision thresholds
     from out-of-fold (validation) predictions - never from the test set
  7. Evaluate the final model ONCE on the test set; save model, metrics and charts

PRECISION (positive class = late): of all orders the model flags as late, what share really were late?
  precision = true late flagged / all flagged.   It is NOT accuracy (accuracy also counts on-time orders).
"""
import hashlib
import json
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
try:                      # optional: only needed for retraining, skipped if not installed
    import lightgbm as lgb
except ImportError:
    lgb = None
try:
    import xgboost as xgb
except ImportError:
    xgb = None

from features import (ALPHA, CATEGORICAL_FEATURES, FEATURE_COLUMNS, FEATURE_GROUPS,
                      NUMERIC_FEATURES, late_probability, make_feature_row)

warnings.filterwarnings("ignore")
BASE = Path(__file__).parent
RAW_CSV = BASE / "data" / "scms_delivery_history.csv"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)
(BASE / "models").mkdir(exist_ok=True)
SEED = 42
NAVY, TEAL, ORANGE, GREY = "#0d1b2a", "#12a899", "#e8743b", "#9aa7b8"


# --------------------------------------------------------------------------- 1. load + clean
def load_clean_data():
    raw = pd.read_csv(RAW_CSV)
    info = {"raw_rows": len(raw), "raw_columns": raw.shape[1],
            "md5": hashlib.md5(RAW_CSV.read_bytes()).hexdigest(),
            "exact_duplicate_rows": int(raw.duplicated().sum()),
            "duplicate_order_ids": int(raw["ID"].duplicated().sum())}

    # Dates: scheduled/delivered use "2-Jun-06"; PO date uses "8/27/14". "Date Not Captured" -> NaT
    df = pd.DataFrame({
        "order_id": raw["ID"],
        "vendor": raw["Vendor"].str.strip(),
        "fulfill_via": raw["Fulfill Via"],
        "sched": pd.to_datetime(raw["Scheduled Delivery Date"], format="%d-%b-%y"),
        "deliv": pd.to_datetime(raw["Delivered to Client Date"], format="%d-%b-%y"),
        "po": pd.to_datetime(raw["PO Sent to Vendor Date"], format="%m/%d/%y", errors="coerce"),
        "qty": raw["Line Item Quantity"].astype(float),
        "shipment_mode": raw["Shipment Mode"],
        "incoterm": raw["Vendor INCO Term"],
        "product_group": raw["Product Group"],
    })
    # TARGET: 1 = delivered after the scheduled delivery date (late), 0 = on time or early
    df["late"] = (df["deliv"] > df["sched"]).astype(int)
    df["lead_days"] = (df["sched"] - df["po"]).dt.days

    # "From RDC" orders are shipped from SCMS's own warehouse, not by a supplier -> not supplier selection
    info["rows_from_rdc_warehouse_removed"] = int((df["fulfill_via"] == "From RDC").sum())
    df = df[df["fulfill_via"] == "Direct Drop"].copy()
    info["supplier_delivered_rows"] = len(df)

    # Missing values: Shipment Mode is missing for a few rows -> "Unknown" category.
    info["missing_shipment_mode"] = int(df["shipment_mode"].isna().sum())
    df["shipment_mode"] = df["shipment_mode"].fillna("Unknown").replace({"Air Charter": "Air"})
    return df, info


# --------------------------------------------------------------------------- 2. supplier history (no leakage)
def build_modelling_table(dd, info):
    """For every order, compute the supplier's track record using ONLY orders that had
    already been DELIVERED before this order's PO date. That is exactly what a buyer could
    have known at ordering time, so the future never leaks into the features."""
    usable = dd["po"].notna() & (dd["lead_days"] > 0)
    info["rows_without_po_date_removed"] = int(dd["po"].isna().sum())
    info["rows_with_nonpositive_lead_removed"] = int((dd["po"].notna() & (dd["lead_days"] <= 0)).sum())

    hist_cols = ["past_orders", "past_late", "typical_qty", "largest_qty", "typical_lead_days", "recent_n", "recent_late"]
    hist = {c: pd.Series(np.nan, index=dd.index) for c in hist_cols}
    for _, g in dd.groupby("vendor"):
        ids = g.index.to_numpy()
        deliv, late = g["deliv"].to_numpy(), g["late"].to_numpy()
        qty, lead = g["qty"].to_numpy(), g["lead_days"].to_numpy(dtype=float)
        lead_ok = np.where(g["po"].notna().to_numpy() & (lead > 0), lead, np.nan)
        for i in g.index[usable.loc[g.index]]:
            po_i = g.at[i, "po"]
            prior = (deliv < po_i.to_datetime64()) & (ids != i)   # already delivered before this PO
            n = int(prior.sum())
            hist["past_orders"][i] = n
            hist["past_late"][i] = int(late[prior].sum()) if n else 0
            if n:
                last = np.where(prior)[0]
                last = last[np.argsort(deliv[last])][-10:]          # the supplier's 10 most recent deliveries
                hist["recent_n"][i], hist["recent_late"][i] = len(last), int(late[last].sum())
                hist["typical_qty"][i] = np.median(qty[prior])
                hist["largest_qty"][i] = qty[prior].max()
                known = lead_ok[prior]
                known = known[~np.isnan(known)]
                if len(known):
                    hist["typical_lead_days"][i] = np.median(known)
    for c in hist_cols:
        dd[c] = hist[c]

    data = dd[usable].sort_values(["po", "order_id"]).reset_index(drop=True)   # chronological
    info["modelling_rows"] = len(data)
    info["vendors_in_modelling_rows"] = int(data["vendor"].nunique())
    info["rows_with_no_prior_supplier_history"] = int((data["past_orders"] == 0).sum())
    return data


def attach_features(data, population_rate):
    rows = [make_feature_row(r.qty, r.lead_days, r.shipment_mode, r.incoterm, r.past_orders, r.past_late,
                             None if np.isnan(r.typical_qty) else r.typical_qty,
                             None if np.isnan(r.largest_qty) else r.largest_qty,
                             None if np.isnan(r.typical_lead_days) else r.typical_lead_days,
                             population_rate)
            for r in data.itertuples()]
    return pd.DataFrame(rows, index=data.index)


# --------------------------------------------------------------------------- 3/4. models
TARGET_PRECISION = 0.80   # the goal requested for the late class
MIN_FLAGGED = 25          # a threshold must flag at least this many validation orders to count as evidence


def make_preprocessor(num_cols, cat_cols, scale):
    """Numbers: fill missing with the median (+ a 'was missing' flag). Categories: one-hot."""
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    parts = [("num", Pipeline(steps), num_cols)]
    if cat_cols:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols))
    return ColumnTransformer(parts)


def candidate_models(num_cols=None, cat_cols=None):
    """name -> (pipeline, hyper-parameter grid). Grids include class-imbalance options
    (class_weight / scale_pos_weight). Probabilities are re-calibrated afterwards anyway."""
    num_cols, cat_cols = num_cols or NUMERIC_FEATURES, cat_cols or CATEGORICAL_FEATURES

    def pipe(clf, scale=False):
        return Pipeline([("prep", make_preprocessor(num_cols, cat_cols, scale)), ("model", clf)])
    models = {
        "Logistic Regression": (pipe(LogisticRegression(max_iter=3000), scale=True),
                                {"model__C": [0.03, 0.3, 3], "model__class_weight": [None, "balanced"]}),
        "Random Forest": (pipe(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1)),
                          {"model__max_depth": [4, 6], "model__min_samples_leaf": [5, 15],
                           "model__class_weight": [None, "balanced_subsample"]}),
        "Gradient Boosting": (pipe(HistGradientBoostingClassifier(random_state=SEED, max_iter=150)),
                              {"model__learning_rate": [0.03, 0.1], "model__max_leaf_nodes": [4, 8],
                               "model__min_samples_leaf": [20, 50]}),
    }
    if lgb is not None:
        models["LightGBM"] = (pipe(lgb.LGBMClassifier(n_estimators=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                                      verbose=-1, random_state=SEED, n_jobs=1)),
                              {"model__learning_rate": [0.03, 0.1], "model__num_leaves": [4, 8],
                               "model__min_child_samples": [20, 50], "model__scale_pos_weight": [1, 5]})
    if xgb is not None:
        models["XGBoost"] = (pipe(xgb.XGBClassifier(n_estimators=200, subsample=0.8, colsample_bytree=0.8,
                                                    eval_metric="logloss", random_state=SEED, n_jobs=1)),
                             {"model__max_depth": [2, 3, 4], "model__learning_rate": [0.03, 0.1],
                              "model__scale_pos_weight": [1, 5]})
    return models


def out_of_fold_scores(estimator, X, y, cv):
    """Predict each validation block with a model trained only on EARLIER data.
    Returns scores, truth (both chronological) - used for calibration and threshold choice."""
    from sklearn.base import clone
    scores, truth = [], []
    for tr, va in cv.split(X):
        m = clone(estimator).fit(X.iloc[tr], y.iloc[tr])
        scores.append(m.predict_proba(X.iloc[va])[:, 1])
        truth.append(y.iloc[va].to_numpy())
    return np.concatenate(scores), np.concatenate(truth)


def cv_pr_auc(estimator, X, y, cv):
    from sklearn.base import clone
    vals = []
    for tr, va in cv.split(X):
        m = clone(estimator).fit(X.iloc[tr], y.iloc[tr])
        vals.append(average_precision_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
    return float(np.mean(vals)), float(np.std(vals)), [float(v) for v in vals]


# --------------------------------------------------------------------------- calibration + thresholds
def fit_calibrator(method, scores, y):
    if method == "none":
        return None
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(scores, y)
    return LogisticRegression(C=1e6, max_iter=1000).fit(scores.reshape(-1, 1), y)      # sigmoid / Platt


def apply_calibrator(method, cal, scores):
    if cal is None:
        return scores
    return cal.predict(scores) if method == "isotonic" else cal.predict_proba(scores.reshape(-1, 1))[:, 1]


def choose_calibration(oof, y):
    """Pick none / sigmoid / isotonic by forward-chaining Brier score on the validation (out-of-fold) predictions."""
    blocks = np.array_split(np.arange(len(oof)), 4)
    result = {}
    for method in ("none", "sigmoid", "isotonic"):
        briers = []
        for k in (1, 2, 3):                       # fit on earlier blocks, score on the next block
            fit_idx = np.concatenate(blocks[:k])
            cal = fit_calibrator(method, oof[fit_idx], y[fit_idx])
            briers.append(brier_score_loss(y[blocks[k]], apply_calibrator(method, cal, oof[blocks[k]])))
        result[method] = float(np.mean(briers))
    return min(result, key=result.get), result


def threshold_table(scores, y):
    """Precision / recall / F1 for flagging every order with score >= threshold."""
    order = np.argsort(-scores)
    s, t = scores[order], y[order]
    tp = np.cumsum(t); flagged = np.arange(1, len(s) + 1)
    last_of_tie = np.r_[s[1:] != s[:-1], True]            # evaluate only at real score changes
    prec, rec = tp / flagged, tp / max(1, t.sum())
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return pd.DataFrame({"threshold": s, "flagged": flagged, "precision": prec, "recall": rec, "f1": f1})[last_of_tie]


def choose_operating_points(oof_cal, y):
    """Thresholds are chosen on VALIDATION (out-of-fold) predictions only."""
    tab = threshold_table(oof_cal, y)
    ok = tab[tab["flagged"] >= MIN_FLAGGED]
    f1_pt = ok.loc[ok["f1"].idxmax()]
    reach = ok[ok["precision"] >= TARGET_PRECISION]
    best_prec = ok.sort_values(["precision", "recall"], ascending=False).iloc[0]
    points = {
        "f1_optimal": {"threshold": float(f1_pt["threshold"]), "rule": "maximises F1 on validation predictions"},
        "high_precision": {"threshold": float(best_prec["threshold"]),
                           "rule": f"highest validation precision among thresholds that flag at least {MIN_FLAGGED} orders"}}
    summary = {"target_precision": TARGET_PRECISION, "min_flagged_orders": MIN_FLAGGED,
               "validation_target_reachable": bool(len(reach)),
               "validation_max_precision": float(best_prec["precision"]),
               "validation_max_precision_flagged": int(best_prec["flagged"]), "validation_orders": int(len(y)),
               "validation_late_orders": int(y.sum())}
    if len(reach):
        r = reach.sort_values("recall", ascending=False).iloc[0]
        points["target_80_precision"] = {"threshold": float(r["threshold"]),
                                         "rule": "lowest threshold whose validation precision >= 80%"}
    for name, p in points.items():
        row = tab.iloc[(tab["threshold"] - p["threshold"]).abs().argmin()]
        p.update({"validation_precision": float(row["precision"]), "validation_recall": float(row["recall"]),
                  "validation_flagged": int(row["flagged"])})
    return points, summary, tab


def classification_metrics(y_true, score, threshold):
    y_true = np.asarray(y_true); pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"roc_auc": float(roc_auc_score(y_true, score)), "pr_auc": float(average_precision_score(y_true, score)),
            "brier": float(brier_score_loss(y_true, score)), "threshold": float(threshold),
            "flagged_as_late": int(pred.sum()),
            "accuracy": float(accuracy_score(y_true, pred)),
            "precision": float(precision_score(y_true, pred, zero_division=0)),
            "recall": float(recall_score(y_true, pred)), "f1": float(f1_score(y_true, pred, zero_division=0)),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def bootstrap_ci(y_true, score, metric, n=2000):
    """95% interval by resampling the test set. Resamples where the metric is undefined are skipped."""
    rng, vals = np.random.default_rng(SEED), []
    y_true = np.asarray(y_true)
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].sum() == 0:
            continue
        v = metric(y_true[idx], score[idx])
        if v is not None:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) > 50 else None


def precision_at(threshold):
    def f(y, s):
        flagged = s >= threshold
        return float(y[flagged].mean()) if flagged.sum() else None
    return f


def recall_at(threshold):
    return lambda y, s: float(y[s >= threshold].sum() / y.sum())


# --------------------------------------------------------------------------- 5. EDA
def eda_summary(data):
    base = float(data["late"].mean())
    qty_bins = pd.qcut(data["qty"], 5, duplicates="drop")
    by_vendor = data.groupby("vendor")["late"].agg(["count", "mean"])
    by_vendor = by_vendor[by_vendor["count"] >= 100].sort_values("mean", ascending=False)
    return {
        "late_rate": base,
        "by_shipment_mode": {k: {"orders": int(v["count"]), "late_rate": float(v["mean"])}
                             for k, v in data.groupby("shipment_mode")["late"].agg(["count", "mean"]).iterrows()},
        "by_incoterm": {k: {"orders": int(v["count"]), "late_rate": float(v["mean"])}
                        for k, v in data.groupby("incoterm")["late"].agg(["count", "mean"]).iterrows()},
        "by_quantity_quintile": [{"range": str(k), "orders": int(v["count"]), "late_rate": float(v["mean"])}
                                 for k, v in data.groupby(qty_bins, observed=True)["late"].agg(["count", "mean"]).iterrows()],
        "supplier_late_rate_spread_(suppliers_with_100+_orders)": {
            "suppliers": int(len(by_vendor)),
            "min_late_rate": float(by_vendor["mean"].min()), "max_late_rate": float(by_vendor["mean"].max())},
        "by_year": {str(k): {"orders": int(v["count"]), "late_rate": float(v["mean"])}
                    for k, v in data.groupby(data["po"].dt.year)["late"].agg(["count", "mean"]).iterrows()},
    }


def save_eda_plots(data):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    mode = data.groupby("shipment_mode")["late"].agg(["mean", "count"])
    ax[0].bar(mode.index, mode["mean"] * 100, color=TEAL)
    for i, (m, c) in enumerate(zip(mode["mean"], mode["count"])):
        ax[0].text(i, m * 100 + .3, f"n={c}", ha="center", fontsize=8)
    ax[0].set_title("Late rate by transport mode"); ax[0].set_ylabel("% of orders late")
    q = pd.qcut(data["qty"], 5, duplicates="drop")
    qr = data.groupby(q, observed=True)["late"].mean() * 100
    ax[1].bar(range(len(qr)), qr.values, color=TEAL)
    ax[1].set_xticks(range(len(qr))); ax[1].set_xticklabels([f"Q{i+1}" for i in range(len(qr))])
    ax[1].set_title("Late rate by order-size quintile (Q5 = largest)")
    v = data.groupby("vendor")["late"].agg(["mean", "count"]); v = v[v["count"] >= 100].sort_values("mean")
    ax[2].barh(range(len(v)), v["mean"] * 100, color=TEAL)
    ax[2].set_yticks(range(len(v))); ax[2].set_yticklabels([f"Supplier {chr(65 + i)}" for i in range(len(v))])
    ax[2].set_title("Late rate by supplier (100+ orders)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "eda_late_rates.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    counts = data["late"].value_counts().sort_index()
    ax.bar(["On time", "Late"], counts.values, color=[TEAL, ORANGE])
    for i, c in enumerate(counts.values):
        ax.text(i, c + 30, f"{c} ({c / len(data):.1%})", ha="center")
    ax.set_title("Target distribution (modelling rows)"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "target_distribution.png", dpi=130); plt.close(fig)


# --------------------------------------------------------------------------- main
def feature_ablation(X_dev, y_dev, cv, recent_candidate):
    """Does each feature group help? Reference model: a fixed Random Forest, scored by time-series CV PR-AUC."""
    ref = lambda nc, cc: Pipeline([("prep", make_preprocessor(nc, cc, False)),
                                   ("model", RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=15,
                                                                    random_state=SEED, n_jobs=1))])
    rows = []

    def run(label, cols, frame):
        nc = [c for c in cols if c in NUMERIC_FEATURES or c == "supplier_recent_late_rate"]
        cc = [c for c in cols if c in CATEGORICAL_FEATURES]
        mean, std, folds = cv_pr_auc(ref(nc, cc), frame[cols], y_dev, cv)
        row = {"feature_set": label, "cv_pr_auc": mean, "cv_pr_auc_std": std, "n_features": len(cols), "fold_pr_auc": folds}
        if rows:                                   # paired comparison with the full feature set, fold by fold
            diff = np.array(folds) - np.array(rows[0]["fold_pr_auc"])
            row.update({"paired_diff_mean": float(diff.mean()), "folds_better_than_full": int((diff > 0).sum()),
                        "paired_diff_se": float(diff.std(ddof=1) / np.sqrt(len(diff)))})
        rows.append(row)
    run("All 7 features (used)", FEATURE_COLUMNS, X_dev)
    for group, cols in FEATURE_GROUPS.items():
        run(f"Without: {group}", [c for c in FEATURE_COLUMNS if c not in cols], X_dev)
    with_recent = X_dev.assign(supplier_recent_late_rate=recent_candidate)
    run("All 7 + recent-lateness (last 10 orders), candidate", FEATURE_COLUMNS + ["supplier_recent_late_rate"], with_recent)
    return rows


def main():
    print("1. Loading and cleaning the real dataset ...")
    dd, info = load_clean_data()
    data = build_modelling_table(dd, info)
    data[["recent_n", "recent_late"]] = data[["recent_n", "recent_late"]].fillna(0)
    print(f"   {info['raw_rows']} raw rows -> {info['modelling_rows']} modelling rows, "
          f"{info['vendors_in_modelling_rows']} suppliers, late rate {data['late'].mean():.2%}")

    cut = int(len(data) * 0.8)                       # chronological: older 80% = development, newest 20% = test
    dev_rows, test_rows = data.iloc[:cut], data.iloc[cut:]
    population_rate = float(dev_rows["late"].mean())  # smoothing prior from development data only
    feats = attach_features(data, population_rate)
    recent_candidate = ((data["recent_late"] + 3 * population_rate) / (data["recent_n"] + 3)).iloc[:cut].reset_index(drop=True)
    X_dev, y_dev = feats.iloc[:cut].reset_index(drop=True), dev_rows["late"].reset_index(drop=True)
    X_test, y_test = feats.iloc[cut:].reset_index(drop=True), test_rows["late"].reset_index(drop=True)
    split_info = {
        "development_rows": len(X_dev), "development_late": int(y_dev.sum()),
        "development_period": [str(dev_rows["po"].min().date()), str(dev_rows["po"].max().date())],
        "test_rows": len(X_test), "test_late": int(y_test.sum()),
        "test_period": [str(test_rows["po"].min().date()), str(test_rows["po"].max().date())],
        "method": "chronological split on PO date (no shuffling) so the test set is the 'future'"}
    print(f"   development {len(X_dev)} rows ({int(y_dev.sum())} late) | test {len(X_test)} rows ({int(y_test.sum())} late)")

    eda = eda_summary(data)
    save_eda_plots(data)
    data.assign(**{c: feats[c] for c in FEATURE_COLUMNS}).drop(columns=["fulfill_via"]).to_csv(
        BASE / "data" / "supplier_orders_prepared.csv", index=False)

    cv = TimeSeriesSplit(n_splits=5)
    fold_info = [{"train_rows": int(len(a)), "validation_rows": int(len(b)), "validation_late": int(y_dev.iloc[b].sum())}
                 for a, b in cv.split(X_dev)]

    print("2. Feature ablation (time-series CV, reference Random Forest) ...")
    ablation = feature_ablation(X_dev, y_dev, cv, recent_candidate)
    for r in ablation:
        extra = f" | vs full: {r['paired_diff_mean']:+.3f} (se {r['paired_diff_se']:.3f}), better in {r['folds_better_than_full']}/5 folds" if "paired_diff_mean" in r else ""
        print(f"   {r['feature_set']:68s} CV PR-AUC {r['cv_pr_auc']:.3f} +/- {r['cv_pr_auc_std']:.3f}{extra}")

    print("3. Comparing algorithms with tuning and imbalance options (development set only) ...")
    results, fitted = {}, {}
    for name, (pipe, grid) in candidate_models().items():
        search = GridSearchCV(pipe, grid, cv=cv, scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
                              refit="pr_auc", n_jobs=1)
        search.fit(X_dev, y_dev)
        i = search.best_index_
        results[name] = {"best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
                         "combinations_tried": int(len(search.cv_results_["params"])),
                         "cv_pr_auc": float(search.cv_results_["mean_test_pr_auc"][i]),
                         "cv_pr_auc_std": float(search.cv_results_["std_test_pr_auc"][i]),
                         "cv_roc_auc": float(search.cv_results_["mean_test_roc_auc"][i]),
                         "cv_roc_auc_std": float(search.cv_results_["std_test_roc_auc"][i])}
        fitted[name] = search.best_estimator_
        print(f"   {name:20s} CV PR-AUC {results[name]['cv_pr_auc']:.3f} +/- {results[name]['cv_pr_auc_std']:.3f} | "
              f"CV ROC-AUC {results[name]['cv_roc_auc']:.3f} | {results[name]['best_params']}")
    skipped = [n for n, lib in (("LightGBM", lgb), ("XGBoost", xgb)) if lib is None]
    if skipped:
        print("   (not installed, skipped:", ", ".join(skipped), ")")

    best_name = max(results, key=lambda n: results[n]["cv_pr_auc"])
    best_model = fitted[best_name]
    print(f"4. Selected by cross-validated PR-AUC: {best_name}")

    print("5. Calibration and thresholds from out-of-fold validation predictions ...")
    oof, oof_y = out_of_fold_scores(best_model, X_dev, y_dev, cv)
    cal_method, cal_briers = choose_calibration(oof, oof_y)
    calibrator = fit_calibrator(cal_method, oof, oof_y)
    oof_cal = apply_calibrator(cal_method, calibrator, oof)
    op_points, op_summary, val_table = choose_operating_points(oof_cal, oof_y)
    print(f"   calibration chosen: {cal_method} (validation Brier {cal_briers})")
    for k, p in op_points.items():
        print(f"   {k:16s} threshold {p['threshold']:.3f} -> validation precision {p['validation_precision']:.2f}, "
              f"recall {p['validation_recall']:.2f}, flagged {p['validation_flagged']}")
    print(f"   80% precision reachable on validation data (>= {MIN_FLAGGED} flagged)? {op_summary['validation_target_reachable']} "
          f"(best: {op_summary['validation_max_precision']:.2f} with {op_summary['validation_max_precision_flagged']} flagged)")

    bundle = {"pipeline": best_model, "model_name": best_name, "feature_columns": FEATURE_COLUMNS,
              "numeric_features": NUMERIC_FEATURES, "categorical_features": CATEGORICAL_FEATURES,
              "feature_groups": FEATURE_GROUPS, "calibrator": calibrator, "calibration_method": cal_method}

    print("6. Evaluating on the untouched test set (first and only time) ...")
    raw_test = {n: m.predict_proba(X_test)[:, 1] for n, m in fitted.items()}
    for n in results:
        results[n]["test"] = {"pr_auc": float(average_precision_score(y_test, raw_test[n])),
                              "roc_auc": float(roc_auc_score(y_test, raw_test[n])),
                              "brier": float(brier_score_loss(y_test, raw_test[n]))}
    test_scores = late_probability(bundle, X_test)             # calibrated scores of the selected model
    yt = y_test.to_numpy()
    op_test = {}
    for k, p in op_points.items():
        m = classification_metrics(yt, test_scores, p["threshold"])
        m["precision_95ci"] = bootstrap_ci(yt, test_scores, precision_at(p["threshold"]))
        m["recall_95ci"] = bootstrap_ci(yt, test_scores, recall_at(p["threshold"]))
        op_test[k] = {**p, "test": m}
    # A fixed alert budget decided in advance (not tuned): flag the 5% of test orders with the highest predicted risk.
    k5 = max(1, int(len(test_scores) * 0.05))
    thr5 = float(np.sort(test_scores)[::-1][k5 - 1])
    m5 = classification_metrics(yt, test_scores, thr5)
    m5["precision_95ci"] = bootstrap_ci(yt, test_scores, precision_at(thr5)); m5["recall_95ci"] = bootstrap_ci(yt, test_scores, recall_at(thr5))
    op_test["alert_top_5pct"] = {"threshold": thr5, "rule": "flag the 5% of orders with the highest predicted risk (fixed budget; threshold read from the scores, not tuned)", "test": m5}
    score_shift = {"validation_max_p_late": float(oof_cal.max()), "validation_p95_p_late": float(np.percentile(oof_cal, 95)),
                   "test_max_p_late": float(test_scores.max()), "test_p95_p_late": float(np.percentile(test_scores, 95)),
                   "validation_late_rate": float(oof_y.mean()), "test_late_rate": float(y_test.mean())}
    best_test = dict(op_test["f1_optimal"]["test"])
    best_test["roc_auc_95ci"] = bootstrap_ci(yt, test_scores, roc_auc_score)
    best_test["pr_auc_95ci"] = bootstrap_ci(yt, test_scores, average_precision_score)
    for k, v in op_test.items():
        t = v["test"]
        print(f"   {k:16s} thr {t['threshold']:.3f}: flagged {t['flagged_as_late']:3d} | precision {t['precision']:.3f} "
              f"(95% CI {t['precision_95ci']}) | recall {t['recall']:.3f} | F1 {t['f1']:.3f} | acc {t['accuracy']:.3f} | CM {t['confusion_matrix']}")
    print(f"   ROC-AUC {best_test['roc_auc']:.3f} {best_test['roc_auc_95ci']} | PR-AUC {best_test['pr_auc']:.3f} {best_test['pr_auc_95ci']} | Brier {best_test['brier']:.4f}")
    baselines = {
        "Always predict on-time (prevalence)": {"pr_auc": float(y_test.mean()), "roc_auc": 0.5},
        "Rule: supplier's past late rate only": {
            "pr_auc": float(average_precision_score(y_test, X_test["supplier_late_rate"])),
            "roc_auc": float(roc_auc_score(y_test, X_test["supplier_late_rate"]))}}

    order = np.argsort(-test_scores)
    tenth, twentieth = max(1, len(order) // 10), max(1, len(order) // 20)
    rank_eval = {
        "base_late_rate": float(y_test.mean()),
        "precision_in_top_5pct_riskiest": float(y_test.iloc[order[:twentieth]].mean()),
        "late_rate_in_top_10pct_riskiest": float(y_test.iloc[order[:tenth]].mean()),
        "share_of_all_late_orders_in_top_20pct_riskiest": float(y_test.iloc[order[:len(order) // 5]].sum() / max(1, y_test.sum())),
        "late_rate_in_safest_50pct": float(y_test.iloc[order[len(order) // 2:]].mean())}
    quint = pd.qcut(pd.Series(test_scores).rank(method="first"), 5, labels=False)
    lift = [{"quintile": int(q) + 1, "mean_predicted_late": float(test_scores[quint == q].mean()),
             "actual_late_rate": float(y_test[quint == q].mean()), "orders": int((quint == q).sum())} for q in range(5)]
    raw_best = raw_test[best_name]
    lift_raw = [{"quintile": int(q) + 1, "mean_predicted_late": float(raw_best[quint == q].mean()),
                 "actual_late_rate": float(y_test[quint == q].mean())} for q in range(5)]

    print("7. Permutation importance on the test set ...")
    perm = permutation_importance(best_model, X_test, y_test, scoring="average_precision", n_repeats=30, random_state=SEED)
    importance = sorted([{"feature": f, "mean": float(m), "std": float(s)}
                         for f, m, s in zip(FEATURE_COLUMNS, perm.importances_mean, perm.importances_std)], key=lambda d: -d["mean"])

    reference = {c: float(X_dev[c].median()) for c in NUMERIC_FEATURES}
    reference.update({c: X_dev[c].mode().iloc[0] for c in CATEGORICAL_FEATURES})
    bands = {"moderate_above_p_late": population_rate, "weak_above_p_late": op_points["f1_optimal"]["threshold"]}
    if bands["weak_above_p_late"] <= bands["moderate_above_p_late"]:
        bands["weak_above_p_late"] = bands["moderate_above_p_late"] * 2
    bundle.update({"reference_values": reference, "population_late_rate": population_rate, "alpha": ALPHA,
                   "risk_bands": bands, "operating_points": {k: v["threshold"] for k, v in op_points.items()},
                   "trained_at": datetime.now().isoformat(timespec="seconds"), "version": datetime.now().strftime("%Y%m%d-%H%M")})
    joblib.dump(bundle, BASE / "models" / "supplier_model.joblib")

    snap = []                                    # anonymised real supplier histories (used only for the demo profiles)
    for v, g in dd.groupby("vendor"):
        lead = g.loc[g["po"].notna() & (g["lead_days"] > 0), "lead_days"]
        if len(g) >= 8 and len(lead):
            snap.append({"past_orders": int(len(g)), "past_late": int(g["late"].sum()), "typical_qty": float(g["qty"].median()),
                         "largest_qty": float(g["qty"].max()), "typical_lead_days": float(lead.median()),
                         "incoterm": g["incoterm"].mode().iloc[0]})
    snap = sorted(snap, key=lambda d: -d["past_orders"])
    for i, s in enumerate(snap):
        s["id"] = f"SCMS-V{i + 1:02d}"
    (BASE / "data" / "vendor_track_records.json").write_text(json.dumps(snap, indent=1))

    # ----------------------------------------------------------------- before / after
    before = None
    old = BASE / "data" / "baseline_v1_metrics.json"
    if old.exists():
        o = json.loads(old.read_text()); rf = o["models"]["Random Forest"]["test"]
        before = {"label": "Version 1 (Random Forest, 7 features, F1-chosen threshold)",
                  "precision": rf["precision"], "recall": rf["recall"], "f1": rf["f1"], "accuracy": rf["accuracy"],
                  "roc_auc": rf["roc_auc"], "pr_auc": rf["pr_auc"], "brier": rf["brier"], "threshold": rf["threshold"],
                  "flagged_as_late": sum(rf["confusion_matrix"][0][1:]) + rf["confusion_matrix"][1][1],
                  "confusion_matrix": rf["confusion_matrix"], "test_late_orders": o["split"]["test_late"]}

    # ----------------------------------------------------------------- charts built from the real results
    names = list(results)
    fig, ax = plt.subplots(figsize=(9, 4.4)); x = np.arange(len(names)); w = 0.38
    ax.bar(x - w / 2, [results[n]["cv_pr_auc"] for n in names], w, yerr=[results[n]["cv_pr_auc_std"] for n in names], label="Cross-validation (dev set)", color=NAVY, capsize=3)
    ax.bar(x + w / 2, [results[n]["test"]["pr_auc"] for n in names], w, label="Held-out test set", color=TEAL)
    ax.axhline(y_test.mean(), color=ORANGE, ls="--", label=f"Always-on-time baseline ({y_test.mean():.3f})")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9); ax.set_ylabel("PR-AUC (late deliveries)"); ax.set_title("Model comparison")
    ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "model_comparison.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4)); imp = importance[::-1]
    ax.barh([d["feature"] for d in imp], [d["mean"] for d in imp], xerr=[d["std"] for d in imp], color=TEAL)
    ax.set_xlabel("Drop in test PR-AUC when the feature is shuffled"); ax.set_title(f"Permutation importance - {best_name}")
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(OUT / "feature_importance.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for a, key, title in ((ax[0], "f1_optimal", "F1-optimal threshold"), (ax[1], "high_precision", "High-precision threshold")):
        t = op_test[key]["test"]; cm = np.array(t["confusion_matrix"]); a.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            a.text(j, i, str(v), ha="center", va="center", fontsize=15, color="white" if v > cm.max() / 2 else NAVY)
        a.set_xticks([0, 1]); a.set_xticklabels(["Pred on-time", "Pred late"]); a.set_yticks([0, 1]); a.set_yticklabels(["On-time", "Late"])
        a.set_title(f"{title} ({t['threshold']:.3f})\nprecision {t['precision']:.2f}, recall {t['recall']:.2f}", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrix.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for n in names:
        p, r, _ = precision_recall_curve(y_test, raw_test[n]); ax[0].plot(r, p, label=n, lw=2 if n == best_name else 1)
        fpr, tpr, _ = roc_curve(y_test, raw_test[n]); ax[1].plot(fpr, tpr, label=n, lw=2 if n == best_name else 1)
    ax[0].axhline(TARGET_PRECISION, color=ORANGE, ls=":", label="80% precision target"); ax[0].axhline(y_test.mean(), color=GREY, ls="--")
    ax[0].set_xlabel("Recall"); ax[0].set_ylabel("Precision (late class)"); ax[0].set_title("Precision-recall (test)"); ax[0].legend(frameon=False, fontsize=7)
    ax[1].plot([0, 1], [0, 1], color=GREY, ls="--"); ax[1].set_xlabel("False positive rate"); ax[1].set_ylabel("True positive rate"); ax[1].set_title("ROC (test)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "pr_roc_curves.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.4)); vt = val_table[val_table["flagged"] >= 5]
    ax.plot(vt["threshold"], vt["precision"], color=NAVY, label="Precision"); ax.plot(vt["threshold"], vt["recall"], color=TEAL, label="Recall")
    ax.axhline(TARGET_PRECISION, color=ORANGE, ls=":", label="80% precision target")
    for k, c in (("f1_optimal", GREY), ("high_precision", ORANGE)):
        ax.axvline(op_points[k]["threshold"], color=c, ls="--", lw=1)
    ax.set_xlabel("Decision threshold on calibrated P(late)"); ax.set_ylabel("Validation precision / recall"); ax.set_ylim(0, 1.02)
    ax.set_title("Threshold selection on validation (out-of-fold) predictions"); ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(OUT / "threshold_selection.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4.4)); top = max(l["actual_late_rate"] for l in lift + lift_raw) * 1.2 + .02
    ax.plot([0, top], [0, top], color=GREY, ls="--", label="Perfect calibration")
    ax.plot([l["mean_predicted_late"] for l in lift_raw], [l["actual_late_rate"] for l in lift_raw], "o-", color=GREY, label="Raw model output")
    ax.plot([l["mean_predicted_late"] for l in lift], [l["actual_late_rate"] for l in lift], "o-", color=TEAL, label=f"Calibrated ({cal_method})")
    ax.set_xlabel("Mean predicted P(late)"); ax.set_ylabel("Actual late rate"); ax.set_title("Calibration by risk quintile (test)")
    ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(OUT / "calibration.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 3.8)); ab = ablation[::-1]
    ax.barh([a["feature_set"] for a in ab], [a["cv_pr_auc"] for a in ab], xerr=[a["cv_pr_auc_std"] for a in ab], color=NAVY, capsize=2)
    ax.set_xlabel("Cross-validated PR-AUC (reference Random Forest)"); ax.set_title("Feature ablation"); ax.tick_params(axis="y", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(OUT / "feature_ablation.png", dpi=130); plt.close(fig)

    if before:
        hp = op_test["alert_top_5pct"]["test"]; f1p = op_test["f1_optimal"]["test"]
        labels = ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
        v1 = [before["precision"], before["recall"], before["f1"], before["roc_auc"], before["pr_auc"]]
        v2 = [f1p["precision"], f1p["recall"], f1p["f1"], f1p["roc_auc"], f1p["pr_auc"]]
        v3 = [hp["precision"], hp["recall"], hp["f1"], hp["roc_auc"], hp["pr_auc"]]
        fig, ax = plt.subplots(figsize=(8.5, 4.2)); x = np.arange(5); w = 0.27
        ax.bar(x - w, v1, w, label="Before (v1)", color=GREY); ax.bar(x, v2, w, label="After: F1-optimal threshold", color=TEAL); ax.bar(x + w, v3, w, label="After: riskiest-5% alert budget", color=NAVY)
        ax.axhline(TARGET_PRECISION, color=ORANGE, ls=":", label="80% precision target")
        ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.0); ax.set_title("Before vs after (same chronological test set)")
        ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(OUT / "before_after.png", dpi=130); plt.close(fig)

    metrics = {"trained_at": bundle["trained_at"], "model_version": bundle["version"],
               "task": "Binary classification: will the supplier deliver this order LATE? (1 = late, the positive class). "
                       "ForgeMatch ranks suppliers by on-time likelihood = 1 - P(late).",
               "dataset": {"name": "USAID SCMS Delivery History Dataset (PEPFAR health commodities)",
                           "source_url": "https://data.usaid.gov/api/views/a3rc-nmf6/rows.csv?accessType=DOWNLOAD",
                           "portal_page": "https://data.usaid.gov/HIV-AIDS/Supply-Chain-Shipment-Pricing-Dataset/a3rc-nmf6",
                           "copy_used": "https://github.com/ajitnarsupalli7/supply-chain-eda (identical file in 3 GitHub repos)",
                           **info, "positive_class": "late delivery",
                           "class_distribution": {"on_time": int((data['late'] == 0).sum()), "late": int(data['late'].sum())}},
               "split": split_info, "cv_folds": fold_info, "features": FEATURE_COLUMNS, "feature_groups": FEATURE_GROUPS,
               "population_late_rate": population_rate, "models": results, "baselines": baselines, "best_model": best_name,
               "algorithms_not_run": skipped,
               "selection_rule": "highest mean PR-AUC across 5 expanding-window time-series CV folds on the development set",
               "feature_ablation": ablation,
               "calibration": {"method": cal_method, "validation_brier_by_method": cal_briers},
               "operating_points": op_test, "score_shift": score_shift, "precision_target": {**op_summary,
                   "met_on_test": bool(any(v["test"]["precision"] >= TARGET_PRECISION and v["test"]["flagged_as_late"] >= MIN_FLAGGED for v in op_test.values()))},
               "test_metrics_best": best_test, "ranking_evaluation": rank_eval, "calibration_by_quintile": lift,
               "calibration_by_quintile_raw": lift_raw, "permutation_importance": importance, "risk_bands": bands,
               "before": before, "eda": eda}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"8. Saved model ({best_name}, calibration: {cal_method}), metrics.json and charts. 80% precision met on test: {metrics['precision_target']['met_on_test']}")


if __name__ == "__main__":
    main()
