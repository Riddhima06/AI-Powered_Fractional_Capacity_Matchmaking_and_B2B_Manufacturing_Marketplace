"""
Automated tests. Run from the project folder:   python -m pytest -q

They use a temporary database (the real one is never touched) and the REAL trained model.
"""
import os
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["FORGEMATCH_DB"] = str(Path(tempfile.mkdtemp()) / "test.db")

import app as forge          # noqa: E402  (must come after the env var)
import matching              # noqa: E402
import train_model           # noqa: E402
from features import FEATURE_COLUMNS, late_probability  # noqa: E402

PW = "demo1234"


def future(days):
    return (date.today() + timedelta(days=days)).isoformat()


def requirement_payload(**over):
    p = {"product": "Gearbox housing", "category": "Automotive", "process": "CNC Machining", "material": "Aluminium",
         "quantity": 500, "tolerance_mm": 0.05, "deadline": future(30), "location": "Pune", "delivery_mode": "Road"}
    p.update(over)
    return p


@pytest.fixture()
def client():
    forge.app.config["TESTING"] = True
    return forge.app.test_client()


def login(client, email, password=PW):
    r = client.post("/api/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.get_json()
    return r.get_json()["user"]


def new_client():
    return forge.app.test_client()


# ---------------------------------------------------------------- model + data pipeline
def test_model_bundle_loads_and_predicts():
    assert matching.model_ready()
    frame = pd.DataFrame([{"log_lead_ratio": 0.2, "log_qty_vs_typical": 0.0, "log_qty_vs_largest": -1.0,
                           "supplier_log_past_orders": 4.0, "supplier_late_rate": 0.03,
                           "shipment_mode": "Truck", "incoterm": "EXW"}])[FEATURE_COLUMNS]
    p = matching.bundle["pipeline"].predict_proba(frame)[0, 1]
    assert 0 <= p <= 1


def test_history_features_do_not_leak_the_future():
    """An order may only use supplier history from orders ALREADY DELIVERED before its own PO date."""
    d = pd.Timestamp
    dd = pd.DataFrame({
        "order_id": [1, 2, 3], "vendor": ["A"] * 3, "fulfill_via": ["Direct Drop"] * 3,
        "po": [d("2010-01-01"), d("2010-01-05"), d("2010-02-01")],
        "sched": [d("2010-01-10"), d("2010-01-20"), d("2010-03-01")],
        "deliv": [d("2010-01-15"), d("2010-01-19"), d("2010-02-25")],   # order 1 is delivered late (15 > 10)
        "qty": [100.0, 200.0, 300.0], "shipment_mode": ["Air"] * 3, "incoterm": ["EXW"] * 3, "product_group": ["ARV"] * 3})
    dd["late"] = (dd["deliv"] > dd["sched"]).astype(int)
    dd["lead_days"] = (dd["sched"] - dd["po"]).dt.days
    data = train_model.build_modelling_table(dd, {})
    by_id = data.set_index("order_id")
    assert by_id.loc[1, "past_orders"] == 0                      # nothing before the first order
    assert by_id.loc[2, "past_orders"] == 0                      # order 1 not delivered yet on Jan 5
    assert by_id.loc[3, "past_orders"] == 2                      # both earlier orders delivered by Feb 1
    assert by_id.loc[3, "past_late"] == 1 and by_id.loc[3, "largest_qty"] == 200


def test_split_is_chronological_in_saved_data():
    prepared = pd.read_csv(Path(forge.BASE) / "data" / "supplier_orders_prepared.csv", parse_dates=["po"])
    assert prepared["po"].is_monotonic_increasing


# ---------------------------------------------------------------- auth + validation
def test_register_login_and_duplicate_email(client):
    r = client.post("/api/auth/register", json={"name": "Asha", "email": "asha@example.com", "password": "longenough1", "role": "BUYER"})
    assert r.status_code == 201 and r.get_json()["user"]["role"] == "BUYER"
    dup = new_client().post("/api/auth/register", json={"name": "Asha", "email": "ASHA@example.com", "password": "longenough1", "role": "BUYER"})
    assert dup.status_code == 409
    assert new_client().post("/api/auth/login", json={"email": "asha@example.com", "password": "wrongpass"}).status_code == 401


def test_register_validation_errors(client):
    r = client.post("/api/auth/register", json={"name": "", "email": "bad", "password": "x", "role": "ADMIN"})
    assert r.status_code == 400
    assert {"name", "email", "password", "role"} <= set(r.get_json()["fields"])


def test_protected_routes_need_login_and_correct_role(client):
    assert client.get("/api/requirements").status_code == 401
    login(client, "buyer@demo.com")
    assert client.get("/api/rfqs").status_code == 200
    assert client.put("/api/manufacturers/me", json={}).status_code == 403   # buyer cannot edit a company profile
    other = new_client(); login(other, "supplier01@demo.com")
    assert other.post("/api/requirements", json=requirement_payload()).status_code == 403


def test_requirement_validation(client):
    login(client, "buyer@demo.com")
    bad = client.post("/api/requirements", json=requirement_payload(quantity=0, deadline=future(-3), process="Magic"))
    assert bad.status_code == 400
    assert {"quantity", "deadline", "process"} <= set(bad.get_json()["fields"])


def test_requirements_are_private_to_their_buyer(client):
    login(client, "buyer@demo.com")
    rid = client.post("/api/requirements", json=requirement_payload()).get_json()["requirement"]["id"]
    other = new_client(); login(other, "buyer2@demo.com")
    assert other.get(f"/api/requirements/{rid}").status_code == 404
    assert other.post(f"/api/requirements/{rid}/match").status_code == 404


# ---------------------------------------------------------------- ML matching
def test_matching_uses_the_trained_model_and_hard_filters(client):
    login(client, "buyer@demo.com")
    req = client.post("/api/requirements", json=requirement_payload()).get_json()["requirement"]
    r = client.post(f"/api/requirements/{req['id']}/match")
    assert r.status_code == 200
    out = r.get_json()
    results = out["results"]
    assert len(results) >= 5 and out["summary"]["eligible"] == len(results)

    # 1. every result passes the hard filters
    for x in results:
        m = x["manufacturer"]
        assert "CNC Machining" in m["processes"] and "Aluminium" in m["materials"]
        assert m["minimum_order"] <= 500 <= m["capacity"]
    # 2. ranks are 1..n and follow the model's on-time probability (highest first)
    assert [x["rank"] for x in results] == list(range(1, len(results) + 1))
    probs = [x["on_time_probability"] for x in results]
    assert probs == sorted(probs, reverse=True)
    # 3. the numbers really come from the saved model: recompute them independently
    suppliers = {m["id"]: m for m in (forge.db.manufacturer_to_dict(row) for row in
                 forge.db.connect(forge.app.config["DATABASE"]).execute("SELECT * FROM manufacturers"))}
    chosen = [suppliers[x["manufacturer"]["id"]] for x in results]
    full_req = client.get(f"/api/requirements/{req['id']}").get_json()["requirement"]
    frame = matching.feature_frame(full_req, chosen, out["summary"]["lead_days"])
    expected = 1 - late_probability(matching.bundle, frame)
    assert np.allclose(expected, probs)
    # 4. explanations exist for all five factor groups
    assert len(results[0]["factors"]) == 5


def test_changing_the_order_changes_the_model_output(client):
    login(client, "buyer@demo.com")
    a = client.post("/api/requirements", json=requirement_payload(quantity=300, delivery_mode="Road")).get_json()["requirement"]["id"]
    b = client.post("/api/requirements", json=requirement_payload(quantity=6000, delivery_mode="Sea", deadline=future(10))).get_json()["requirement"]["id"]
    pa = {x["manufacturer"]["id"]: x["on_time_probability"] for x in client.post(f"/api/requirements/{a}/match").get_json()["results"]}
    pb = {x["manufacturer"]["id"]: x["on_time_probability"] for x in client.post(f"/api/requirements/{b}/match").get_json()["results"]}
    common = set(pa) & set(pb)
    assert common and any(abs(pa[i] - pb[i]) > 1e-6 for i in common)


def test_hard_filters_exclude_incompatible_suppliers(client):
    login(client, "buyer@demo.com")
    rid = client.post("/api/requirements", json=requirement_payload(process="Forging", material="Cast Iron", quantity=250, tolerance_mm=None)).get_json()["requirement"]["id"]
    found = [x["manufacturer"] for x in client.post(f"/api/requirements/{rid}/match").get_json()["results"]]
    assert found and all("Forging" in m["processes"] and "Cast Iron" in m["materials"] for m in found)
    huge = client.post("/api/requirements", json=requirement_payload(quantity=9_000_000)).get_json()["requirement"]["id"]
    out = client.post(f"/api/requirements/{huge}/match").get_json()
    assert out["results"] == [] and out["summary"]["excluded"]["capacity"] > 0


def test_stored_matches_can_be_read_back(client):
    login(client, "buyer@demo.com")
    rid = client.post("/api/requirements", json=requirement_payload()).get_json()["requirement"]["id"]
    assert client.get(f"/api/requirements/{rid}/matches").status_code == 404      # not matched yet
    first = client.post(f"/api/requirements/{rid}/match").get_json()["results"]
    again = client.get(f"/api/requirements/{rid}/matches").get_json()["results"]
    assert [x["manufacturer"]["id"] for x in first] == [x["manufacturer"]["id"] for x in again]


# ---------------------------------------------------------------- RFQ + quotation workflow
def test_full_rfq_and_quotation_workflow():
    buyer = new_client(); login(buyer, "buyer@demo.com")
    rid = buyer.post("/api/requirements", json=requirement_payload()).get_json()["requirement"]["id"]
    top = buyer.post(f"/api/requirements/{rid}/match").get_json()["results"][:3]
    rfq_ids = []
    for x in top:
        r = buyer.post("/api/rfqs", json={"requirement_id": rid, "manufacturer_id": x["manufacturer"]["id"], "message": "Please quote."})
        assert r.status_code == 201
        rfq_ids.append(r.get_json()["rfq"]["id"])
    dup = buyer.post("/api/rfqs", json={"requirement_id": rid, "manufacturer_id": top[0]["manufacturer"]["id"]})
    assert dup.status_code == 409

    # each manufacturer logs in and sees ONLY its RFQ
    emails = {}
    conn = forge.db.connect(forge.app.config["DATABASE"])
    for x in top:
        emails[x["manufacturer"]["id"]] = conn.execute(
            "SELECT u.email FROM users u JOIN manufacturers m ON m.user_id=u.id WHERE m.id=?", (x["manufacturer"]["id"],)).fetchone()[0]
    prices = [90000, 80000, 95000]
    for x, rfq_id, price in zip(top, rfq_ids, prices):
        mc = new_client(); login(mc, emails[x["manufacturer"]["id"]])
        mine = mc.get("/api/rfqs").get_json()["rfqs"]
        assert [r["id"] for r in mine] == [rfq_id]
        assert mc.post(f"/api/rfqs/{rfq_id}/quotes", json={"price": 0, "delivery_days": 10, "available_capacity": 5}).status_code == 400
        ok = mc.post(f"/api/rfqs/{rfq_id}/quotes", json={"price": price, "delivery_days": 15, "available_capacity": 2000, "notes": "ok"})
        assert ok.status_code == 201 and ok.get_json()["rfq"]["status"] == "QUOTED"
        if price == 95000:   # this one withdraws, then quotes again
            qid = ok.get_json()["rfq"]["quote"]["id"]
            assert mc.patch(f"/api/quotes/{qid}/status", json={"status": "WITHDRAWN"}).get_json()["rfq"]["status"] == "SENT"
            assert mc.post(f"/api/rfqs/{rfq_id}/quotes", json={"price": 85000, "delivery_days": 12, "available_capacity": 2000}).status_code == 201

    # buyer compares: server sorts, flags cheapest
    cmp_price = buyer.get(f"/api/requirements/{rid}/quotes?sort=price").get_json()
    sorted_prices = [q["quote"]["price"] for q in cmp_price["quotes"]]
    assert sorted_prices == sorted(sorted_prices) and len(sorted_prices) == 3
    assert cmp_price["quotes"][0]["quote"]["price"] == 80000 and cmp_price["flags"]["cheapest"] == cmp_price["quotes"][0]["id"]
    assert all(q["ml"] for q in cmp_price["quotes"])                    # quotes carry the ML score

    # a manufacturer cannot decide its own quote; the buyer cannot withdraw
    best = cmp_price["quotes"][0]
    mc = new_client(); login(mc, emails[best["manufacturer"]["id"]])
    assert mc.patch(f"/api/quotes/{best['quote']['id']}/status", json={"status": "ACCEPTED"}).status_code == 403
    assert buyer.patch(f"/api/quotes/{best['quote']['id']}/status", json={"status": "WITHDRAWN"}).status_code == 403

    # reject one quote, accept another: the accepted RFQ is ACCEPTED and the others are CLOSED
    second = cmp_price["quotes"][1]
    assert buyer.patch(f"/api/quotes/{second['quote']['id']}/status", json={"status": "REJECTED"}).get_json()["rfq"]["status"] == "REJECTED"
    acc = buyer.patch(f"/api/quotes/{best['quote']['id']}/status", json={"status": "ACCEPTED"}).get_json()["rfq"]
    assert acc["status"] == "ACCEPTED" and acc["quote"]["status"] == "ACCEPTED"
    final = {r["id"]: r["status"] for r in buyer.get("/api/rfqs", query_string={"requirement_id": rid}).get_json()["rfqs"]}
    assert sorted(final.values()) == ["ACCEPTED", "CLOSED", "REJECTED"]
    # deciding twice is refused, and no new RFQ may be sent once a quote is accepted
    assert buyer.patch(f"/api/quotes/{best['quote']['id']}/status", json={"status": "REJECTED"}).status_code == 409
    other_mid = [m["id"] for m in buyer.get("/api/manufacturers").get_json()["manufacturers"] if m["id"] not in emails][0]
    assert buyer.post("/api/rfqs", json={"requirement_id": rid, "manufacturer_id": other_mid}).status_code == 409


def test_unrelated_users_cannot_see_an_rfq():
    buyer = new_client(); login(buyer, "buyer@demo.com")
    rid = buyer.post("/api/requirements", json=requirement_payload()).get_json()["requirement"]["id"]
    mid = buyer.post(f"/api/requirements/{rid}/match").get_json()["results"][0]["manufacturer"]["id"]
    rfq_id = buyer.post("/api/rfqs", json={"requirement_id": rid, "manufacturer_id": mid}).get_json()["rfq"]["id"]
    stranger = new_client(); login(stranger, "buyer2@demo.com")
    assert stranger.get(f"/api/rfqs/{rfq_id}").status_code == 404
    uninvolved = new_client(); login(uninvolved, "supplier10@demo.com")          # a supplier that never received this RFQ
    assert uninvolved.get(f"/api/rfqs/{rfq_id}").status_code == 404
    assert uninvolved.post(f"/api/rfqs/{rfq_id}/quotes", json={"price": 1, "delivery_days": 1, "available_capacity": 1}).status_code == 404


# ---------------------------------------------------------------- manufacturer profile, stats, model page
def test_manufacturer_registers_and_saves_profile():
    c = new_client()
    r = c.post("/api/auth/register", json={"name": "Ravi", "email": "ravi@shop.in", "password": "longenough1",
                                            "role": "MANUFACTURER", "company_name": "Ravi Machining"})
    assert r.status_code == 201
    profile = {"company_name": "Ravi Machining", "location": "Mathura", "processes": ["CNC Machining"], "materials": ["Aluminium"],
               "machines": "VMC, Lathe", "certifications": ["ISO 9001"], "capacity": 2000, "minimum_order": 10,
               "lead_time_days": 12, "incoterm": "EXW", "past_orders": 0, "past_late_orders": 0, "about": "Small shop"}
    bad = c.put("/api/manufacturers/me", json={**profile, "minimum_order": 5000})
    assert bad.status_code == 400 and "minimum_order" in bad.get_json()["fields"]
    ok = c.put("/api/manufacturers/me", json=profile)
    assert ok.status_code == 200 and ok.get_json()["manufacturer"]["machines"] == ["VMC", "Lathe"]
    # the new supplier now shows up in matching for a buyer (cold start: no history)
    b = new_client(); login(b, "buyer@demo.com")
    rid = b.post("/api/requirements", json=requirement_payload(location="Mathura", quantity=100)).get_json()["requirement"]["id"]
    res = b.post(f"/api/requirements/{rid}/match").get_json()["results"]
    mine = [x for x in res if x["manufacturer"]["company_name"] == "Ravi Machining"]
    assert mine and mine[0]["evidence"]["level"] == "none"


def test_stats_and_model_endpoints_report_real_numbers(client):
    s = client.get("/api/stats").get_json()
    assert s["suppliers"] >= 10 and s["processes_supported"] == 9 and s["model"]["name"]
    assert s["demo_suppliers"] + s["registered_suppliers"] == s["suppliers"]
    m = client.get("/api/model").get_json()
    assert m["dataset"]["modelling_rows"] == m["split"]["development_rows"] + m["split"]["test_rows"]
    assert set(m["models"]) >= {"Logistic Regression", "Random Forest", "Gradient Boosting"} and m["best_model"] in m["models"]
    best_cv = max(v["cv_pr_auc"] for v in m["models"].values())
    assert m["models"][m["best_model"]]["cv_pr_auc"] == best_cv        # selected by CV, not by test score


def test_pages_render_and_require_login(client):
    assert client.get("/").status_code == 200 and client.get("/model").status_code == 200
    assert client.get("/requirement").status_code == 302                  # redirected to login
    login(client, "buyer@demo.com")
    for path in ("/requirement", "/rfqs", "/supplier/1", "/suppliers"):
        assert client.get(path).status_code == 200
    assert client.get("/profile").status_code == 403                      # buyers have no company profile


# ================================================================= improved ML pipeline (version 2)
import json  # noqa: E402

METRICS = json.loads((Path(forge.BASE) / "outputs" / "metrics.json").read_text())


def test_saved_model_is_the_one_described_in_metrics():
    b = matching.bundle
    assert b["version"] == METRICS["model_version"] and b["model_name"] == METRICS["best_model"]
    assert b["calibration_method"] == METRICS["calibration"]["method"]


def test_calibrated_probabilities_are_valid_and_keep_the_ranking():
    prepared = pd.read_csv(Path(forge.BASE) / "data" / "supplier_orders_prepared.csv")
    frame = prepared.tail(300)[FEATURE_COLUMNS]
    raw = matching.bundle["pipeline"].predict_proba(frame)[:, 1]
    cal = late_probability(matching.bundle, frame)
    assert ((cal >= 0) & (cal <= 1)).all()
    assert pd.Series(raw).corr(pd.Series(cal), method="spearman") > 0.99       # calibration must not reshuffle suppliers


def test_reported_test_metrics_are_internally_consistent():
    """Recompute precision/recall/accuracy from each stored confusion matrix."""
    n_test, n_late = METRICS["split"]["test_rows"], METRICS["split"]["test_late"]
    for name, op in METRICS["operating_points"].items():
        t = op["test"]
        (tn, fp), (fn, tp) = t["confusion_matrix"]
        assert tn + fp + fn + tp == n_test and fn + tp == n_late, name
        assert t["flagged_as_late"] == tp + fp
        assert t["precision"] == pytest.approx(tp / (tp + fp) if tp + fp else 0.0)
        assert t["recall"] == pytest.approx(tp / n_late)
        assert t["accuracy"] == pytest.approx((tp + tn) / n_test)


def test_precision_claim_is_honest():
    """The 80% target may only be reported as met if a supported operating point really reaches it on test data."""
    pt = METRICS["precision_target"]
    qualifying = [o["test"] for o in METRICS["operating_points"].values()
                  if o["test"]["precision"] >= 0.8 and o["test"]["flagged_as_late"] >= pt["min_flagged_orders"]]
    assert pt["met_on_test"] == bool(qualifying)


def test_thresholds_were_chosen_on_validation_not_test():
    for name in ("f1_optimal", "high_precision"):
        op = METRICS["operating_points"][name]
        assert "validation_precision" in op and op["validation_flagged"] >= METRICS["precision_target"]["min_flagged_orders"]
    # the test period is strictly after the development period
    sp = METRICS["split"]
    assert sp["development_period"][1] <= sp["test_period"][0]


def test_model_selected_by_cross_validation_only():
    best_cv = max(v["cv_pr_auc"] for v in METRICS["models"].values())
    assert METRICS["models"][METRICS["best_model"]]["cv_pr_auc"] == best_cv


def test_threshold_selection_finds_80_percent_only_when_it_exists():
    rng = np.random.default_rng(0)
    # (a) data where a high-confidence region really is >= 80% late -> target must be reachable
    y = np.r_[np.ones(40), np.zeros(460)]
    s = np.r_[rng.uniform(.8, 1, 36), rng.uniform(0, .4, 4), rng.uniform(.8, 1, 5), rng.uniform(0, .6, 455)]
    pts, summary, _ = train_model.choose_operating_points(s, y)
    assert summary["validation_target_reachable"] and "target_80_precision" in pts
    # (b) pure noise -> the target must be reported as NOT reachable, never forced
    y2 = (rng.random(600) < .06).astype(int)
    pts2, summary2, _ = train_model.choose_operating_points(rng.random(600), y2)
    assert not summary2["validation_target_reachable"] and "target_80_precision" not in pts2


def test_before_after_uses_the_saved_v1_result():
    saved = json.loads((Path(forge.BASE) / "data" / "baseline_v1_metrics.json").read_text())
    assert METRICS["before"]["precision"] == saved["models"]["Random Forest"]["test"]["precision"]


def test_precision_ceiling_analysis_is_present():
    ceiling = json.loads((Path(forge.BASE) / "outputs" / "precision_ceiling.json").read_text())
    assert set(ceiling["A_deployable_features"]) >= {"Random Forest", "LightGBM", "XGBoost"}
    assert client_json("/api/model")["precision_ceiling"]["D_po_clustering"]["late_orders"] > 0


def client_json(path):
    return forge.app.test_client().get(path).get_json()


# ================================================================= sample-data policy
import database as dbm  # noqa: E402


def test_demo_profiles_are_internally_consistent():
    conn = dbm.connect(forge.app.config["DATABASE"])
    rows = [dbm.manufacturer_to_dict(r) for r in conn.execute("SELECT * FROM manufacturers WHERE is_demo=1")]
    assert 8 <= len(rows) <= 12                       # a handful of samples, not a fake marketplace
    names = [r["company_name"] for r in rows]
    assert len(set(names)) == len(names)
    for m in rows:
        assert set(m["processes"]) <= set(dbm.PROCESSES) and set(m["materials"]) <= set(dbm.MATERIALS)
        assert set(m["certifications"]) <= set(dbm.CERTIFICATIONS) and m["location"] in dbm.CITIES
        assert m["minimum_order"] <= m["capacity"] and 0 <= m["past_late_orders"] <= m["past_orders"]
        if m["typical_order_qty"]:
            assert m["minimum_order"] <= m["typical_order_qty"] <= m["largest_order_qty"] <= m["capacity"], m["company_name"]
        if m["past_orders"]:
            assert "anonymised" in m["track_record_note"]          # the origin of the history is always disclosed
        assert not m["about"]                                      # no generated company blurbs
        if "ISO 13485" in m["certifications"]:
            assert {"Injection Molding", "CNC Machining"} & set(m["processes"])
        if "Welding & Fabrication" in m["processes"] or "Forging" in m["processes"]:
            assert m["best_tolerance_mm"] >= 0.05                  # coarse processes do not claim micron tolerances


def test_seeding_is_idempotent_and_migrates_old_demo_data(tmp_path):
    path = tmp_path / "seed.db"
    for _ in range(3):
        dbm.init_db(path)                                          # restarting must never duplicate anything
    conn = dbm.connect(path)
    assert conn.execute("SELECT COUNT(*) FROM manufacturers").fetchone()[0] == len(dbm.DEMO_SUPPLIERS)
    assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == len(dbm.DEMO_SUPPLIERS) + len(dbm.DEMO_BUYERS)
    # simulate a database from an older version: stale demo supplier + old version flag
    conn.execute("UPDATE meta SET value='1' WHERE key='demo_version'")
    conn.execute("INSERT INTO manufacturers (company_name,is_demo,created_at) VALUES ('Old Fictional Co',1,'x')")
    conn.commit(); conn.close()
    dbm.init_db(path)
    conn = dbm.connect(path)
    assert conn.execute("SELECT COUNT(*) FROM manufacturers WHERE company_name='Old Fictional Co'").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM manufacturers").fetchone()[0] == len(dbm.DEMO_SUPPLIERS)


def test_real_registrations_survive_demo_removal(tmp_path):
    path = tmp_path / "keep.db"
    dbm.init_db(path)
    conn = dbm.connect(path)
    uid = conn.execute("INSERT INTO users (name,email,password_hash,role,created_at) VALUES ('R','r@shop.in','x','MANUFACTURER','x')").lastrowid
    conn.execute("INSERT INTO manufacturers (user_id,company_name,is_demo,created_at) VALUES (?, 'Real Shop', 0, 'x')", (uid,))
    conn.commit()
    assert dbm.remove_demo_data(conn) == len(dbm.DEMO_SUPPLIERS)
    assert [r[0] for r in conn.execute("SELECT company_name FROM manufacturers")] == ["Real Shop"]


def test_platform_can_start_empty_and_matching_handles_it(tmp_path, monkeypatch):
    monkeypatch.setenv("FORGEMATCH_NO_DEMO", "1")
    path = tmp_path / "empty.db"
    dbm.init_db(path)
    conn = dbm.connect(path)
    assert conn.execute("SELECT COUNT(*) FROM manufacturers").fetchone()[0] == 0
    out = matching.rank_suppliers({"process": "CNC Machining", "material": "Aluminium", "quantity": 10, "tolerance_mm": None,
                                   "deadline": future(20), "delivery_mode": "Road", "location": "Delhi"}, [])
    assert out["results"] == [] and out["summary"]["eligible"] == 0
