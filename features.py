"""
features.py - the ONE place where model features are defined.

Both train_model.py (training) and matching.py (the running web app) call
make_feature_row(), so a supplier-order pair is described to the model in exactly
the same way at training time and at prediction time.

Every feature here is "domain neutral": it can be computed both for the historical
procurement orders the model learns from AND for a ForgeMatch buyer requirement
matched against a ForgeMatch manufacturer profile.
"""
import math

# 5 numeric + 2 categorical = 7 model inputs
NUMERIC_FEATURES = [
    "log_lead_ratio",          # ln(requested lead time / supplier's typical lead time)
    "log_qty_vs_typical",      # ln(order quantity / supplier's typical order size)
    "log_qty_vs_largest",      # ln(order quantity / largest order supplier has delivered)
    "supplier_log_past_orders",  # ln(1 + number of past orders of the supplier)
    "supplier_late_rate",      # smoothed share of the supplier's past orders delivered late
]
CATEGORICAL_FEATURES = [
    "shipment_mode",           # Air / Truck / Ocean / Unknown
    "incoterm",                # delivery terms: EXW, FCA, CIP, DDP, Other
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Groups used by the "what-if" explanation (each group is explained as one idea).
FEATURE_GROUPS = {
    "Supplier track record": ["supplier_log_past_orders", "supplier_late_rate"],
    "Order size vs. what the supplier usually handles": ["log_qty_vs_typical", "log_qty_vs_largest"],
    "Deadline vs. supplier's typical lead time": ["log_lead_ratio"],
    "Transport mode": ["shipment_mode"],
    "Delivery terms (Incoterm)": ["incoterm"],
}

SHIPMENT_MODES = ["Air", "Truck", "Ocean"]
INCOTERMS = ["EXW", "FCA", "CIP", "DDP"]   # anything else is grouped as "Other"

# Smoothing: a supplier with few past orders is pulled towards the population late rate,
# as if it had ALPHA extra "average" orders. Stops 1 late order out of 1 from meaning "100% late".
ALPHA = 10


def smoothed_late_rate(past_orders, past_late, population_rate):
    return (past_late + ALPHA * population_rate) / (past_orders + ALPHA)


def _log_ratio(numerator, denominator):
    """ln(a/b), or NaN when either value is unknown (the pipeline imputes NaN)."""
    if numerator is None or denominator is None or numerator <= 0 or denominator <= 0:
        return float("nan")
    return math.log(numerator / denominator)


def clean_incoterm(value):
    return value if value in INCOTERMS else "Other"


def clean_mode(value):
    return value if value in SHIPMENT_MODES else "Unknown"


def make_feature_row(quantity, lead_days, shipment_mode, incoterm,
                     past_orders, past_late, typical_qty, largest_qty,
                     typical_lead_days, population_rate):
    """Build the 7 model inputs for one (order, supplier) pair.

    order side    : quantity, lead_days (days until the buyer needs it), shipment_mode
    supplier side : incoterm, past_orders, past_late, typical_qty, largest_qty,
                    typical_lead_days  (the supplier's track record before this order)
    """
    past_orders = past_orders or 0
    past_late = past_late or 0
    return {
        "log_lead_ratio": _log_ratio(lead_days, typical_lead_days),
        "log_qty_vs_typical": _log_ratio(quantity, typical_qty),
        "log_qty_vs_largest": _log_ratio(quantity, largest_qty),
        "supplier_log_past_orders": math.log1p(past_orders),
        "supplier_late_rate": smoothed_late_rate(past_orders, past_late, population_rate),
        "shipment_mode": clean_mode(shipment_mode),
        "incoterm": clean_incoterm(incoterm),
    }


def late_probability(bundle, frame):
    """P(late) for each row of `frame`, exactly as used for ranking.
    = trained model output, passed through the probability calibrator chosen during training (if any)."""
    raw = bundle["pipeline"].predict_proba(frame[bundle["feature_columns"]])[:, 1]
    cal = bundle.get("calibrator")
    if cal is None:
        return raw
    if bundle["calibration_method"] == "isotonic":
        return cal.predict(raw)
    return cal.predict_proba(raw.reshape(-1, 1))[:, 1]        # "sigmoid" (Platt scaling)
