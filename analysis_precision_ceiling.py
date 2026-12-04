"""
analysis_precision_ceiling.py - why can't this dataset reach 80% precision for late deliveries?

Run:  python analysis_precision_ceiling.py      (about 2-3 minutes; needs lightgbm and xgboost)
Output: outputs/precision_ceiling.json  (shown on the ML model page)

This script only uses the DEVELOPMENT part of the data (the oldest 80%); the test set is never touched.
Every experiment uses out-of-fold predictions from 5-fold time-series cross-validation, so each prediction is made
by a model that never saw that order. Because different algorithms output probabilities on different scales, we
compare them with scale-free numbers: precision among the k riskiest-ranked orders (k = 25, 50, 100).

Questions answered
  A. With the features ForgeMatch can really supply, how precise is each algorithm?
  B. Would extra information help? (features ForgeMatch can NOT supply are used here only as a diagnostic)
  C. Is a stricter definition of 'late' easier to predict?
  D. How are late orders distributed across purchase orders?
"""
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

import train_model as T
from features import FEATURE_COLUMNS

warnings.filterwarnings("ignore")
BASE = Path(__file__).parent
KS = (25, 50, 100)

ALGORITHMS = {
    "Logistic Regression": lambda: LogisticRegression(C=0.3, max_iter=3000),
    "Random Forest": lambda: RandomForestClassifier(300, max_depth=6, min_samples_leaf=5, class_weight="balanced_subsample", random_state=1, n_jobs=1),
    "Gradient Boosting": lambda: HistGradientBoostingClassifier(learning_rate=0.03, max_leaf_nodes=8, min_samples_leaf=30, max_iter=150, random_state=1),
    "LightGBM": lambda: lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=4, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=1, n_jobs=1),
    "XGBoost": lambda: xgb.XGBClassifier(n_estimators=200, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=1, n_jobs=1),
}


def design(frame, cols):
    X = frame[cols].copy()
    for c in [c for c in cols if not pd.api.types.is_numeric_dtype(X[c])]:
        X = pd.concat([X.drop(columns=c), pd.get_dummies(X[c].astype(str), prefix=c, dtype=float)], axis=1)
    X.columns = ["".join(ch if ch.isalnum() else "_" for ch in str(c)) for c in X.columns]   # some libraries reject commas etc.
    return X.fillna(X.median(numeric_only=True))


def oof_scores(make, X, y):
    out = np.full(len(y), np.nan)
    for tr, va in TimeSeriesSplit(5).split(X):
        out[va] = make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
    m = ~np.isnan(out)
    return out[m], y[m]


def summarize(s, y):
    order = np.argsort(-s)
    res = {"oof_orders": int(len(y)), "oof_late": int(y.sum()), "pr_auc": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s))}
    for k in KS:
        res[f"precision_top_{k}"] = float(y[order[:k]].mean())
    return res


def main():
    dd, info = T.load_clean_data()
    data = T.build_modelling_table(dd, info)
    cut = int(len(data) * 0.8)
    dev = data.iloc[:cut].reset_index(drop=True)
    raw = pd.read_csv(BASE / "data" / "scms_delivery_history.csv").set_index("ID")
    F = T.attach_features(dev, float(dev["late"].mean()))
    y = dev["late"].to_numpy()
    for src, name in (("Country", "country"), ("Product Group", "product_group"), ("Manufacturing Site", "site"), ("PO / SO #", "po_no")):
        dev[name] = dev["order_id"].map(raw[src])
    F["country"], F["product_group"], F["site"] = dev["country"], dev["product_group"], dev["site"]
    F["log_value"] = np.log1p(dev["order_id"].map(raw["Line Item Value"]).astype(float))
    F["log_unit_price"] = np.log1p(dev["order_id"].map(raw["Unit Price"]).astype(float))
    F["lines_in_po"] = dev.groupby("po_no")["order_id"].transform("count").to_numpy()
    out = {"note": "Development data only (oldest 80%). Out-of-fold predictions from 5-fold time-series CV.", "development_orders": int(len(y)), "development_late": int(y.sum())}

    print("A. Algorithms on the 7 features ForgeMatch can supply ...")
    X = design(F, FEATURE_COLUMNS)
    out["A_deployable_features"] = {}
    for name, make in ALGORITHMS.items():
        out["A_deployable_features"][name] = summarize(*oof_scores(make, X, y))
        print("  ", name, {k: round(v, 3) for k, v in out["A_deployable_features"][name].items() if k.startswith(("precision", "pr_auc"))})

    print("B. Would extra information help? (diagnostic only; Random Forest and LightGBM) ...")
    sets = {"7 deployable features": FEATURE_COLUMNS,
            "+ number of lines on the same purchase order (ForgeMatch cannot know this)": FEATURE_COLUMNS + ["lines_in_po"],
            "+ order value, unit price, destination country, product group, manufacturing site (not portable to manufacturing)":
                FEATURE_COLUMNS + ["log_value", "log_unit_price", "country", "product_group", "site", "lines_in_po"]}
    out["B_extra_information"] = {}
    for label, cols in sets.items():
        Xs = design(F, cols)
        out["B_extra_information"][label] = {n: summarize(*oof_scores(ALGORITHMS[n], Xs, y)) for n in ("Random Forest", "LightGBM")}
        print("  ", label[:60], {n: round(v["precision_top_50"], 2) for n, v in out["B_extra_information"][label].items()})

    print("C. Stricter definitions of 'late' (Random Forest, deployable features) ...")
    delay = (dev["deliv"] - dev["sched"]).dt.days.to_numpy()
    out["C_stricter_late_definitions"] = {}
    for days in (1, 7, 14, 30):
        yb = (delay >= days).astype(int)
        r = summarize(*oof_scores(ALGORITHMS["Random Forest"], X, yb)); r["positives"] = int(yb.sum()); r["base_rate"] = float(yb.mean())
        out["C_stricter_late_definitions"][f"late by {days}+ days" if days > 1 else "late by 1+ days (current target)"] = r

    print("D. Where do late orders sit? ...")
    full = data.assign(po_no=data["order_id"].map(raw["PO / SO #"]))
    g = full.groupby("po_no")["late"].agg(["sum", "count"])
    multi = g[g["count"] > 1]
    out["D_po_clustering"] = {"modelling_orders": int(len(full)), "late_orders": int(full["late"].sum()),
                              "purchase_orders": int(len(g)), "purchase_orders_with_several_lines": int(len(multi)),
                              "late_orders_in_multi_line_purchase_orders": int(multi["sum"].sum())}
    (BASE / "outputs" / "precision_ceiling.json").write_text(json.dumps(out, indent=1))
    print("Saved outputs/precision_ceiling.json")


if __name__ == "__main__":
    main()
