"""
matching.py - ML-based supplier matching.

HOW A MATCH RUN WORKS
  1. HARD FILTERS drop suppliers that physically cannot do the job
     (process, material, capacity, minimum order, tolerance).
  2. For every remaining supplier we build the 7 model inputs for the (requirement, supplier) pair.
  3. The TRAINED model predicts P(late delivery), calibrated on validation data. On-time likelihood = 1 - P(late).
  4. Suppliers are ranked by that model output. There is NO hand-written weighted score.
  5. An explanation is produced with a "what-if" check on the model (see explain()).
"""
import json
from datetime import date
from pathlib import Path

import joblib
import pandas as pd

from database import DELIVERY_MODES, distance_km
from features import FEATURE_COLUMNS, FEATURE_GROUPS, late_probability, make_feature_row

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "supplier_model.joblib"
METRICS_PATH = BASE / "outputs" / "metrics.json"

# The model is loaded ONCE when the server starts - it is never retrained by the web app.
try:
    bundle = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
except Exception as error:   # e.g. saved with a different scikit-learn version
    print(f"WARNING: could not load {MODEL_PATH.name} ({error}). Run:  python train_model.py")
    bundle = None
metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None


def model_ready():
    return bundle is not None


# ------------------------------------------------------------------ step 1: hard filters
def check_eligibility(req, m):
    """Return None if the supplier is eligible, otherwise the reason it is excluded."""
    if req["process"] not in m["processes"]:
        return "process"
    if req["material"] not in m["materials"]:
        return "material"
    if req["quantity"] > m["capacity"]:
        return "capacity"
    if req["quantity"] < m["minimum_order"]:
        return "minimum_order"
    if req.get("tolerance_mm") and m.get("best_tolerance_mm") and m["best_tolerance_mm"] > req["tolerance_mm"]:
        return "tolerance"   # supplier's best achievable tolerance is looser than required
    return None


# ------------------------------------------------------------------ step 2: features for each pair
def feature_frame(req, suppliers, lead_days):
    rows = [make_feature_row(
        quantity=req["quantity"], lead_days=lead_days,
        shipment_mode=DELIVERY_MODES.get(req["delivery_mode"], "Unknown"),
        incoterm=m["incoterm"], past_orders=m["past_orders"], past_late=m["past_late_orders"],
        typical_qty=m["typical_order_qty"], largest_qty=m["largest_order_qty"],
        typical_lead_days=m["lead_time_days"], population_rate=bundle["population_late_rate"])
        for m in suppliers]
    return pd.DataFrame(rows)[FEATURE_COLUMNS]


# ------------------------------------------------------------------ step 5: explanation
def explain(frame, p_late):
    """'What-if' explanation, one supplier per row.

    For each factor group we replace that group's inputs by REFERENCE values (the typical value in the
    training data), ask the same model again, and see how the on-time likelihood changes.
        effect = P(on-time) with the real values  -  P(on-time) with reference values
    effect > 0  -> this factor is helping the supplier compared with a typical order
    effect < 0  -> this factor is hurting it
    It is a statement about THE MODEL's behaviour for this input, not proof of real-world causation.
    """
    ref = bundle["reference_values"]
    effects = {}
    for group, cols in FEATURE_GROUPS.items():
        altered = frame.copy()
        for c in cols:
            altered[c] = ref[c]
        p_late_ref = late_probability(bundle, altered)
        effects[group] = p_late_ref - p_late          # on-time(real) - on-time(reference)
    return effects


def describe(group, row, req, m, lead_days):
    """Plain-language detail line built from the actual numbers used by the model."""
    pop = bundle["population_late_rate"]
    if group == "Supplier track record":
        if not m["past_orders"]:
            return "No order history recorded, so the model has no track record to rely on."
        return (f"{m['past_orders']} past orders, {m['past_late_orders']} late. Adjusted late rate "
                f"{row['supplier_late_rate']:.1%} (training average {pop:.1%}).")
    if group.startswith("Order size"):
        if m["typical_order_qty"] and m["largest_order_qty"]:
            return (f"Your quantity is {req['quantity'] / m['typical_order_qty']:.1f}x this supplier's typical order "
                    f"and {req['quantity'] / m['largest_order_qty']:.2f}x its largest recorded order.")
        return "No typical or largest order size recorded for this supplier."
    if group.startswith("Deadline"):
        return (f"You need it in {lead_days} days; this supplier's typical lead time is {m['lead_time_days']} days "
                f"({lead_days / m['lead_time_days']:.1f}x).")
    if group == "Transport mode":
        return f"Delivery by {req['delivery_mode'].lower()} ({row['shipment_mode']} in the training data)."
    return f"Supplier delivery terms: {m['incoterm']}."


def evidence_level(past_orders):
    """How much track record the model could see. The model does NOT lower its score for new suppliers
    (in the training data, suppliers with little history were rarely late), so we show this warning instead."""
    if not past_orders:
        return {"level": "none", "text": "No order history - prediction rests on order and delivery inputs only"}
    if past_orders < 20:
        return {"level": "limited", "text": f"Limited history ({past_orders} orders) - treat the score with caution"}
    return {"level": "established", "text": f"Established history ({past_orders} orders)"}


# ------------------------------------------------------------------ steps 2-4: run a match
def suitability_label(p_late):
    bands = bundle["risk_bands"]
    if p_late < bands["moderate_above_p_late"]:
        return "Strong"
    if p_late < bands["weak_above_p_late"]:
        return "Moderate"
    return "Weak"


def rank_suppliers(req, manufacturers, today=None):
    """req and manufacturers are plain dicts. Returns the ranked list plus exclusion counts."""
    if not model_ready():
        raise RuntimeError("No trained model found. Run:  python train_model.py")
    today = today or date.today()
    lead_days = (date.fromisoformat(req["deadline"]) - today).days
    if lead_days < 1:
        raise ValueError("The deadline has already passed. Edit the requirement with a future date.")

    excluded = {"process": 0, "material": 0, "capacity": 0, "minimum_order": 0, "tolerance": 0}
    eligible = []
    for m in manufacturers:
        reason = check_eligibility(req, m)
        if reason:
            excluded[reason] += 1
        else:
            eligible.append(m)
    summary = {"suppliers_considered": len(manufacturers), "eligible": len(eligible), "excluded": excluded,
               "lead_days": lead_days, "model": bundle["model_name"], "model_version": bundle["version"]}
    if not eligible:
        return {"summary": summary, "results": []}

    frame = feature_frame(req, eligible, lead_days)
    p_late = late_probability(bundle, frame)          # <-- the trained (and calibrated) model decides
    effects = explain(frame, p_late)

    results = []
    for i, m in enumerate(eligible):
        row = frame.iloc[i]
        factors = [{"factor": g, "effect_points": round(float(effects[g][i]) * 100, 2),
                    "detail": describe(g, row, req, m, lead_days)} for g in FEATURE_GROUPS]
        factors.sort(key=lambda f: -abs(f["effect_points"]))
        results.append({
            "manufacturer": m,
            "late_probability": float(p_late[i]),
            "on_time_probability": float(1 - p_late[i]),
            "suitability": suitability_label(p_late[i]),
            "distance_km": distance_km(req.get("location"), m.get("location")),
            "capacity_headroom": round(m["capacity"] / req["quantity"], 1),
            "evidence": evidence_level(m["past_orders"]),
            "factors": factors,
        })
    # Rank by the model: lowest predicted late probability first (ties broken by id so order is stable)
    results.sort(key=lambda r: (r["late_probability"], r["manufacturer"]["id"]))
    for rank, r in enumerate(results, start=1):
        r["rank"] = rank
    return {"summary": summary, "results": results}
