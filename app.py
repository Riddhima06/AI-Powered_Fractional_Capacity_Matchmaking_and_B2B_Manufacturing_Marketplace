"""
app.py - ForgeMatch Flask backend.

Run:  python app.py      then open http://127.0.0.1:5000

The ML model is trained once by train_model.py. This file only LOADS it (through matching.py).
Sections: setup | validation helpers | auth | requirements + matching | manufacturers | RFQs + quotes | stats | pages
"""
import json
import os
import re
import secrets
import sqlite3
from datetime import date, timedelta
from functools import wraps
from pathlib import Path

from flask import Flask, g, jsonify, redirect, render_template, request, send_from_directory, session
from werkzeug.exceptions import HTTPException, NotFound
from werkzeug.security import check_password_hash, generate_password_hash

import database as db
import matching

BASE = Path(__file__).parent

# ------------------------------------------------------------------ setup
app = Flask(__name__)
app.config["DATABASE"] = str(db.DB_PATH)
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"   # basic CSRF protection for the cookie session
app.json.sort_keys = False                       # keep dictionaries in the order they were written

# Secret key for signing the login cookie: from the environment, else generated once and kept in a local file.
_key_file = BASE / "database" / "secret.key"
if "FORGEMATCH_SECRET" in os.environ:
    app.secret_key = os.environ["FORGEMATCH_SECRET"]
else:
    _key_file.parent.mkdir(exist_ok=True)
    if not _key_file.exists():
        _key_file.write_text(secrets.token_hex(32))
    app.secret_key = _key_file.read_text().strip()


def get_db():
    if "db" not in g:
        g.db = db.connect(app.config["DATABASE"])
    return g.db


@app.teardown_appcontext
def close_db(_):
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def init_database():
    db.init_db(app.config["DATABASE"])


# ------------------------------------------------------------------ validation helpers
class ValidationError(Exception):
    def __init__(self, fields):
        self.fields = fields


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def body():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValidationError({"_": "Send a JSON object."})
    return data


class Checker:
    """Collects field errors so the user sees ALL problems at once."""
    def __init__(self, data):
        self.data, self.errors, self.clean = data, {}, {}

    def text(self, key, label, max_len=200, required=True, min_len=1):
        v = self.data.get(key)
        v = v.strip() if isinstance(v, str) else ("" if v is None else str(v).strip())
        if not v:
            if required:
                self.errors[key] = f"{label} is required."
            self.clean[key] = ""
        elif len(v) < min_len or len(v) > max_len:
            self.errors[key] = f"{label} must be {min_len}-{max_len} characters."
        else:
            self.clean[key] = v
        return self.clean.get(key)

    def number(self, key, label, lo, hi, required=True, integer=True):
        v = self.data.get(key)
        if v in (None, ""):
            if required:
                self.errors[key] = f"{label} is required."
            self.clean[key] = None
            return None
        try:
            n = float(v)
            if integer and n != int(n):
                raise ValueError
            n = int(n) if integer else n
        except (TypeError, ValueError):
            self.errors[key] = f"{label} must be a {'whole ' if integer else ''}number."
            return None
        if not lo <= n <= hi:
            self.errors[key] = f"{label} must be between {lo} and {hi}."
            return None
        self.clean[key] = n
        return n

    def choice(self, key, label, options, required=True):
        v = self.data.get(key)
        if v in (None, ""):
            if required:
                self.errors[key] = f"{label} is required."
            self.clean[key] = None
        elif v not in options:
            self.errors[key] = f"{label} must be one of: {', '.join(options)}."
        else:
            self.clean[key] = v
        return self.clean.get(key)

    def choices(self, key, label, options, min_items=0):
        v = self.data.get(key) or []
        if not isinstance(v, list) or any(not isinstance(i, str) for i in v):
            self.errors[key] = f"{label} must be a list."
        elif len(set(v)) < min_items:
            self.errors[key] = f"Select at least {min_items} for {label.lower()}."
        elif options and any(i not in options for i in v):
            self.errors[key] = f"{label} contains an unsupported value."
        else:
            self.clean[key] = sorted(set(v))

    def free_list(self, key, label, max_items=20, max_len=60):
        v = self.data.get(key) or []
        if isinstance(v, str):
            v = [i.strip() for i in v.split(",")]
        if not isinstance(v, list) or any(not isinstance(i, str) for i in v):
            self.errors[key] = f"{label} must be a list."
            return
        v = [i.strip() for i in v if i.strip()]
        if len(v) > max_items or any(len(i) > max_len for i in v):
            self.errors[key] = f"{label}: at most {max_items} items of {max_len} characters."
        else:
            self.clean[key] = v

    def date(self, key, label, earliest, latest):
        v = self.data.get(key)
        try:
            d = date.fromisoformat(str(v))
        except ValueError:
            self.errors[key] = f"{label} must be a valid date (YYYY-MM-DD)."
            return
        if d < earliest:
            self.errors[key] = f"{label} must be {earliest.isoformat()} or later."
        elif d > latest:
            self.errors[key] = f"{label} is too far in the future."
        else:
            self.clean[key] = d.isoformat()

    def done(self):
        if self.errors:
            raise ValidationError(self.errors)
        return self.clean


@app.errorhandler(ValidationError)
def handle_validation(e):
    return jsonify({"error": "Please fix the highlighted fields.", "fields": e.fields}), 400


@app.errorhandler(404)
def handle_404(e):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Not found."}), 404
    return render_template("error.html", code=404, message="That page does not exist."), 404


@app.errorhandler(405)
def handle_405(e):
    return jsonify({"error": "Method not allowed."}), 405


@app.errorhandler(Exception)
def handle_unexpected(e):
    if isinstance(e, HTTPException):                    # let Flask's own 4xx/5xx responses through
        return e
    if isinstance(e, ValueError) and request.path.startswith("/api/"):   # business-rule problems raised on purpose
        return jsonify({"error": str(e)}), 400
    if request.path.startswith("/api/"):
        app.logger.exception(e)
        return jsonify({"error": "Something went wrong on the server."}), 500
    raise e


# ------------------------------------------------------------------ auth
def current_user():
    uid = session.get("user_id")
    if not uid:
        return None
    row = get_db().execute("SELECT id,name,email,role FROM users WHERE id=?", (uid,)).fetchone()
    return dict(row) if row else None


def api_login_required(role=None):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*a, **kw):
            user = current_user()
            if not user:
                return jsonify({"error": "Please sign in."}), 401
            if role and user["role"] != role:
                return jsonify({"error": f"This action is only for {role.lower()} accounts."}), 403
            g.user = user
            return fn(*a, **kw)
        return wrapper
    return decorator


def my_manufacturer():
    row = get_db().execute("SELECT * FROM manufacturers WHERE user_id=?", (g.user["id"],)).fetchone()
    return db.manufacturer_to_dict(row) if row else None


@app.post("/api/auth/register")
def register():
    c = Checker(body())
    c.text("name", "Name", 80)
    email = c.text("email", "Email", 120)
    if email and not EMAIL_RE.match(email):
        c.errors["email"] = "Enter a valid email address."
    pw = c.data.get("password")
    if not isinstance(pw, str) or len(pw) < 8 or len(pw) > 100:
        c.errors["password"] = "Password must be 8-100 characters."
    c.choice("role", "Role", ["BUYER", "MANUFACTURER"])
    c.text("company_name", "Company name", 120, required=c.data.get("role") == "MANUFACTURER")
    v = c.done()
    conn = get_db()
    if conn.execute("SELECT 1 FROM users WHERE email=?", (v["email"].lower(),)).fetchone():
        return jsonify({"error": "An account with this email already exists.", "fields": {"email": "Already registered."}}), 409
    uid = conn.execute("INSERT INTO users (name,email,password_hash,role,created_at) VALUES (?,?,?,?,?)",
                       (v["name"], v["email"].lower(), generate_password_hash(pw, method="pbkdf2:sha256"),
                        v["role"], db.now())).lastrowid
    if v["role"] == "MANUFACTURER":      # empty profile, completed on the Company Profile page
        conn.execute("INSERT INTO manufacturers (user_id,company_name,created_at) VALUES (?,?,?)",
                     (uid, v["company_name"], db.now()))
    conn.commit()
    session["user_id"] = uid
    return jsonify({"user": current_user()}), 201


@app.post("/api/auth/login")
def login():
    data = body()
    email, pw = str(data.get("email", "")).strip().lower(), data.get("password") or ""
    row = get_db().execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
    if not row or not check_password_hash(row["password_hash"], pw):
        return jsonify({"error": "Email or password is incorrect."}), 401
    session["user_id"] = row["id"]
    return jsonify({"user": current_user()})


@app.post("/api/auth/logout")
def logout():
    session.clear()
    return jsonify({"ok": True})


@app.get("/api/auth/me")
def me():
    return jsonify({"user": current_user()})


@app.get("/api/meta")
def meta():
    return jsonify({"processes": db.PROCESSES, "materials": db.MATERIALS, "categories": db.CATEGORIES,
                    "certifications": db.CERTIFICATIONS, "delivery_modes": list(db.DELIVERY_MODES),
                    "incoterms": db.INCOTERMS, "cities": sorted(db.CITIES)})


# ------------------------------------------------------------------ requirements
def requirement_or_404(rid):
    row = get_db().execute("SELECT * FROM requirements WHERE id=? AND buyer_id=?", (rid, g.user["id"])).fetchone()
    if not row:
        raise NotFound()
    return dict(row)


@app.post("/api/requirements")
@api_login_required("BUYER")
def create_requirement():
    c = Checker(body())
    c.text("product", "Product / component", 120)
    c.choice("category", "Category", db.CATEGORIES, required=False)
    c.choice("process", "Manufacturing process", db.PROCESSES)
    c.choice("material", "Material", db.MATERIALS)
    c.number("quantity", "Quantity", 1, 10_000_000)
    c.number("tolerance_mm", "Tolerance (mm)", 0.001, 10, required=False, integer=False)
    c.date("deadline", "Deadline", date.today() + timedelta(days=1), date.today() + timedelta(days=730))
    c.choice("location", "Delivery location", sorted(db.CITIES))
    c.choice("delivery_mode", "Delivery mode", list(db.DELIVERY_MODES))
    c.text("notes", "Notes", 500, required=False)
    v = c.done()
    conn = get_db()
    rid = conn.execute(
        """INSERT INTO requirements (buyer_id,product,category,process,material,quantity,tolerance_mm,deadline,
           location,delivery_mode,notes,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (g.user["id"], v["product"], v["category"], v["process"], v["material"], v["quantity"], v["tolerance_mm"],
         v["deadline"], v["location"], v["delivery_mode"], v["notes"], db.now())).lastrowid
    conn.commit()
    return jsonify({"requirement": requirement_or_404(rid)}), 201


@app.get("/api/requirements")
@api_login_required("BUYER")
def list_requirements():
    rows = get_db().execute(
        """SELECT r.*, (SELECT COUNT(*) FROM rfqs WHERE requirement_id=r.id) AS rfq_count
           FROM requirements r WHERE buyer_id=? ORDER BY r.id DESC""", (g.user["id"],)).fetchall()
    return jsonify({"requirements": [dict(r) for r in rows]})


@app.get("/api/requirements/<int:rid>")
@api_login_required("BUYER")
def get_requirement(rid):
    return jsonify({"requirement": requirement_or_404(rid)})


@app.delete("/api/requirements/<int:rid>")
@api_login_required("BUYER")
def delete_requirement(rid):
    requirement_or_404(rid)
    conn = get_db()
    if conn.execute("SELECT 1 FROM rfqs WHERE requirement_id=?", (rid,)).fetchone():
        return jsonify({"error": "This requirement already has RFQs and cannot be deleted."}), 409
    conn.execute("DELETE FROM matches WHERE requirement_id=?", (rid,))
    conn.execute("DELETE FROM requirements WHERE id=?", (rid,))
    conn.commit()
    return jsonify({"ok": True})


# ------------------------------------------------------------------ ML matching
def public_manufacturer(m):
    """Profile fields that buyers may see (no account / email details)."""
    return {k: m[k] for k in ("id", "company_name", "location", "processes", "materials", "machines", "certifications",
                              "capacity", "minimum_order", "lead_time_days", "best_tolerance_mm", "incoterm",
                              "past_orders", "past_late_orders", "typical_order_qty", "largest_order_qty",
                              "about", "is_demo", "track_record_note")}


def rfq_status_map(rid):
    rows = get_db().execute("SELECT manufacturer_id,status,id FROM rfqs WHERE requirement_id=?", (rid,)).fetchall()
    return {r["manufacturer_id"]: {"id": r["id"], "status": r["status"]} for r in rows}


@app.post("/api/requirements/<int:rid>/match")
@api_login_required("BUYER")
def run_match(rid):
    """Run the ML matching, save the ranked results, return them."""
    req = requirement_or_404(rid)
    if not matching.model_ready():
        return jsonify({"error": "The ML model has not been trained yet. Run: python train_model.py"}), 503
    conn = get_db()
    suppliers = [db.manufacturer_to_dict(r) for r in conn.execute("SELECT * FROM manufacturers WHERE processes != '[]'")]
    outcome = matching.rank_suppliers(req, suppliers)
    stamp = db.now()
    conn.execute("DELETE FROM matches WHERE requirement_id=?", (rid,))
    for r in outcome["results"]:
        detail = {k: r[k] for k in ("factors", "distance_km", "capacity_headroom", "evidence")}
        conn.execute(
            """INSERT INTO matches (requirement_id,manufacturer_id,rank,on_time_probability,late_probability,suitability,
               explanation,lead_days_used,model_version,created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (rid, r["manufacturer"]["id"], r["rank"], r["on_time_probability"], r["late_probability"], r["suitability"],
             json.dumps(detail), outcome["summary"]["lead_days"], outcome["summary"]["model_version"], stamp))
    conn.execute("UPDATE requirements SET last_matched_at=?, last_match_count=?, last_match_summary=? WHERE id=?",
                 (stamp, len(outcome["results"]), json.dumps(outcome["summary"]), rid))
    conn.commit()
    return stored_matches(rid)          # re-read the requirement so the new summary is included


def stored_matches(rid, req=None):
    req = req or requirement_or_404(rid)
    conn = get_db()
    rows = conn.execute(
        """SELECT m.*, f.* , m.id AS match_id, m.manufacturer_id AS mid FROM matches m
           JOIN manufacturers f ON f.id = m.manufacturer_id WHERE m.requirement_id=? ORDER BY m.rank""", (rid,)).fetchall()
    rfqs = rfq_status_map(rid)
    results = []
    for r in rows:
        d = db.manufacturer_to_dict(r)
        detail = json.loads(r["explanation"])
        results.append({"rank": r["rank"], "manufacturer": public_manufacturer({**d, "id": r["mid"]}),
                        "on_time_probability": r["on_time_probability"], "late_probability": r["late_probability"],
                        "suitability": r["suitability"], "rfq": rfqs.get(r["mid"]), **detail})
    summary = json.loads(req["last_match_summary"]) if req.get("last_match_summary") else None
    return jsonify({"requirement": req, "summary": summary, "matched_at": req.get("last_matched_at"),
                    "results": results,
                    "model": {"name": matching.bundle["model_name"], "version": matching.bundle["version"],
                              "population_late_rate": matching.bundle["population_late_rate"],
                              "risk_bands": matching.bundle["risk_bands"]}})


@app.get("/api/requirements/<int:rid>/matches")
@api_login_required("BUYER")
def get_matches(rid):
    req = requirement_or_404(rid)
    if not req["last_matched_at"]:
        return jsonify({"error": "No matching has been run for this requirement yet."}), 404
    return stored_matches(rid, req)


# ------------------------------------------------------------------ manufacturers
@app.get("/api/manufacturers")
@api_login_required()
def list_manufacturers():
    rows = get_db().execute("SELECT * FROM manufacturers WHERE processes != '[]' ORDER BY company_name").fetchall()
    return jsonify({"manufacturers": [public_manufacturer(db.manufacturer_to_dict(r)) for r in rows]})


@app.get("/api/manufacturers/me")
@api_login_required("MANUFACTURER")
def get_my_profile():
    return jsonify({"manufacturer": my_manufacturer()})


@app.put("/api/manufacturers/me")
@api_login_required("MANUFACTURER")
def save_my_profile():
    c = Checker(body())
    c.text("company_name", "Company name", 120)
    c.choice("location", "City", sorted(db.CITIES))
    c.choices("processes", "Processes", db.PROCESSES, min_items=1)
    c.choices("materials", "Materials", db.MATERIALS, min_items=1)
    c.free_list("machines", "Machines")
    c.free_list("certifications", "Certifications", max_items=12)
    cap = c.number("capacity", "Monthly capacity", 1, 100_000_000)
    c.number("minimum_order", "Minimum order quantity", 1, 100_000_000)
    c.number("lead_time_days", "Typical lead time (days)", 1, 365)
    c.number("best_tolerance_mm", "Best tolerance (mm)", 0.001, 10, required=False, integer=False)
    c.choice("incoterm", "Delivery terms", db.INCOTERMS)
    past = c.number("past_orders", "Past orders", 0, 10_000_000, required=False) or 0
    late = c.number("past_late_orders", "Past late orders", 0, 10_000_000, required=False) or 0
    typ = c.number("typical_order_qty", "Typical order size", 1, 100_000_000, required=False)
    big = c.number("largest_order_qty", "Largest order delivered", 1, 100_000_000, required=False)
    c.text("about", "About", 600, required=False)
    if c.clean.get("minimum_order") and cap and c.clean["minimum_order"] > cap:
        c.errors["minimum_order"] = "Minimum order cannot exceed monthly capacity."
    if late > past:
        c.errors["past_late_orders"] = "Late orders cannot exceed past orders."
    if typ and big and typ > big:
        c.errors["typical_order_qty"] = "Typical order size cannot exceed the largest order."
    v = c.done()
    v["past_orders"], v["past_late_orders"] = past, late
    lat, lon = db.CITIES[v["location"]]
    conn = get_db()
    conn.execute(
        """UPDATE manufacturers SET company_name=?,location=?,latitude=?,longitude=?,processes=?,materials=?,machines=?,
           certifications=?,capacity=?,minimum_order=?,lead_time_days=?,best_tolerance_mm=?,incoterm=?,past_orders=?,
           past_late_orders=?,typical_order_qty=?,largest_order_qty=?,about=? WHERE user_id=?""",
        (v["company_name"], v["location"], lat, lon, json.dumps(v["processes"]), json.dumps(v["materials"]),
         json.dumps(v["machines"]), json.dumps(v["certifications"]), v["capacity"], v["minimum_order"],
         v["lead_time_days"], v["best_tolerance_mm"], v["incoterm"], past, late, typ, big, v["about"], g.user["id"]))
    conn.commit()
    return jsonify({"manufacturer": my_manufacturer()})


@app.get("/api/manufacturers/<int:mid>")
@api_login_required()
def get_manufacturer(mid):
    row = get_db().execute("SELECT * FROM manufacturers WHERE id=?", (mid,)).fetchone()
    if not row:
        return jsonify({"error": "Manufacturer not found."}), 404
    return jsonify({"manufacturer": public_manufacturer(db.manufacturer_to_dict(row))})


# ------------------------------------------------------------------ RFQs and quotes
def rfq_row_to_dict(r):
    d = dict(r)
    quote = None
    if d.get("quote_id"):
        quote = {"id": d["quote_id"], "price": d["price"], "delivery_days": d["delivery_days"],
                 "available_capacity": d["available_capacity"], "notes": d["quote_notes"],
                 "status": d["quote_status"], "created_at": d["quote_created"]}
    return {"id": d["id"], "status": d["status"], "message": d["message"], "created_at": d["created_at"],
            "requirement": {"id": d["requirement_id"], "product": d["product"], "process": d["process"],
                            "material": d["material"], "quantity": d["quantity"], "tolerance_mm": d["tolerance_mm"],
                            "deadline": d["deadline"], "location": d["req_location"], "notes": d["req_notes"],
                            "delivery_mode": d["delivery_mode"]},
            "manufacturer": {"id": d["manufacturer_id"], "company_name": d["company_name"], "location": d["m_location"]},
            "buyer": d.get("buyer_name"), "quote": quote,
            "ml": {"rank": d["rank"], "on_time_probability": d["on_time_probability"],
                   "suitability": d["suitability"]} if d.get("rank") else None}


# Latest quote per RFQ that is not withdrawn (a withdrawn quote means the RFQ is open again)
RFQ_SELECT = """
SELECT f.*, r.product, r.process, r.material, r.quantity, r.tolerance_mm, r.deadline, r.location AS req_location,
       r.notes AS req_notes, r.delivery_mode, u.name AS buyer_name,
       m.company_name, m.location AS m_location,
       q.id AS quote_id, q.price, q.delivery_days, q.available_capacity, q.notes AS quote_notes,
       q.status AS quote_status, q.created_at AS quote_created,
       mt.rank, mt.on_time_probability, mt.suitability
FROM rfqs f
JOIN requirements r ON r.id = f.requirement_id
JOIN users u ON u.id = r.buyer_id
JOIN manufacturers m ON m.id = f.manufacturer_id
LEFT JOIN quotes q ON q.id = (SELECT MAX(id) FROM quotes WHERE rfq_id = f.id AND status != 'WITHDRAWN')
LEFT JOIN matches mt ON mt.requirement_id = f.requirement_id AND mt.manufacturer_id = f.manufacturer_id
"""


@app.post("/api/rfqs")
@api_login_required("BUYER")
def create_rfq():
    c = Checker(body())
    c.number("requirement_id", "Requirement", 1, 10**9)
    c.number("manufacturer_id", "Manufacturer", 1, 10**9)
    c.text("message", "Message", 500, required=False)
    v = c.done()
    req = requirement_or_404(v["requirement_id"])
    conn = get_db()
    if not conn.execute("SELECT 1 FROM manufacturers WHERE id=?", (v["manufacturer_id"],)).fetchone():
        return jsonify({"error": "Manufacturer not found."}), 404
    if conn.execute("SELECT 1 FROM rfqs WHERE requirement_id=? AND status='ACCEPTED'", (req["id"],)).fetchone():
        return jsonify({"error": "A quote was already accepted for this requirement."}), 409
    try:
        rfq_id = conn.execute("INSERT INTO rfqs (requirement_id,manufacturer_id,message,created_at) VALUES (?,?,?,?)",
                              (req["id"], v["manufacturer_id"], v["message"], db.now())).lastrowid
    except sqlite3.IntegrityError:
        return jsonify({"error": "You have already sent an RFQ to this manufacturer for this requirement."}), 409
    conn.commit()
    return jsonify({"rfq": rfq_row_to_dict(conn.execute(RFQ_SELECT + " WHERE f.id=?", (rfq_id,)).fetchone())}), 201


@app.get("/api/rfqs")
@api_login_required()
def list_rfqs():
    conn = get_db()
    if g.user["role"] == "BUYER":
        sql, args = RFQ_SELECT + " WHERE r.buyer_id=?", [g.user["id"]]
        if request.args.get("requirement_id", type=int):
            sql += " AND f.requirement_id=?"
            args.append(request.args.get("requirement_id", type=int))
    else:
        sql, args = RFQ_SELECT + " WHERE m.user_id=?", [g.user["id"]]
    rows = conn.execute(sql + " ORDER BY f.id DESC", args).fetchall()
    return jsonify({"rfqs": [rfq_row_to_dict(r) for r in rows]})


def visible_rfq(rfq_id):
    """An RFQ is visible to the buyer who owns the requirement and to the manufacturer it was sent to."""
    row = get_db().execute(RFQ_SELECT + " WHERE f.id=?", (rfq_id,)).fetchone()
    if not row:
        return None
    owner = get_db().execute("SELECT buyer_id FROM requirements WHERE id=?", (row["requirement_id"],)).fetchone()["buyer_id"]
    mfr_user = get_db().execute("SELECT user_id FROM manufacturers WHERE id=?", (row["manufacturer_id"],)).fetchone()["user_id"]
    return row if g.user["id"] in (owner, mfr_user) else None


@app.get("/api/rfqs/<int:rfq_id>")
@api_login_required()
def get_rfq(rfq_id):
    row = visible_rfq(rfq_id)
    if not row:
        return jsonify({"error": "RFQ not found."}), 404
    return jsonify({"rfq": rfq_row_to_dict(row)})


@app.post("/api/rfqs/<int:rfq_id>/quotes")
@api_login_required("MANUFACTURER")
def submit_quote(rfq_id):
    row = visible_rfq(rfq_id)
    if not row or my_manufacturer()["id"] != row["manufacturer_id"]:
        return jsonify({"error": "RFQ not found."}), 404
    if row["status"] != "SENT":
        return jsonify({"error": f"This RFQ is {row['status'].lower()} and cannot receive a new quotation."}), 409
    c = Checker(body())
    c.number("price", "Total price (INR)", 1, 10**10, integer=False)
    c.number("delivery_days", "Delivery time (days)", 1, 730)
    c.number("available_capacity", "Available capacity", 0, 100_000_000)
    c.text("notes", "Notes", 500, required=False)
    v = c.done()
    conn = get_db()
    conn.execute("INSERT INTO quotes (rfq_id,price,delivery_days,available_capacity,notes,created_at) VALUES (?,?,?,?,?,?)",
                 (rfq_id, v["price"], v["delivery_days"], v["available_capacity"], v["notes"], db.now()))
    conn.execute("UPDATE rfqs SET status='QUOTED' WHERE id=?", (rfq_id,))
    conn.commit()
    return jsonify({"rfq": rfq_row_to_dict(conn.execute(RFQ_SELECT + " WHERE f.id=?", (rfq_id,)).fetchone())}), 201


@app.patch("/api/quotes/<int:qid>/status")
@api_login_required()
def update_quote_status(qid):
    """Buyer: ACCEPTED or REJECTED.  Manufacturer: WITHDRAWN."""
    new_status = body().get("status")
    conn = get_db()
    q = conn.execute("SELECT * FROM quotes WHERE id=?", (qid,)).fetchone()
    rfq = visible_rfq(q["rfq_id"]) if q else None
    if not q or not rfq:
        return jsonify({"error": "Quotation not found."}), 404
    is_buyer = g.user["role"] == "BUYER"
    allowed = ["ACCEPTED", "REJECTED"] if is_buyer else ["WITHDRAWN"]
    if new_status not in allowed:
        return jsonify({"error": f"You can only set the status to: {', '.join(allowed)}."}), 403
    if q["status"] != "SUBMITTED" or rfq["status"] != "QUOTED":
        return jsonify({"error": f"This quotation is already {q['status'].lower()}."}), 409

    conn.execute("UPDATE quotes SET status=? WHERE id=?", (new_status, qid))
    if new_status == "ACCEPTED":
        conn.execute("UPDATE rfqs SET status='ACCEPTED' WHERE id=?", (rfq["id"],))
        # every other RFQ for the same requirement is closed, and its open quote is rejected
        others = [r["id"] for r in conn.execute(
            "SELECT id FROM rfqs WHERE requirement_id=? AND id != ? AND status IN ('SENT','QUOTED')", (rfq["requirement_id"], rfq["id"]))]
        for oid in others:
            conn.execute("UPDATE rfqs SET status='CLOSED' WHERE id=?", (oid,))
            conn.execute("UPDATE quotes SET status='REJECTED' WHERE rfq_id=? AND status='SUBMITTED'", (oid,))
    elif new_status == "REJECTED":
        conn.execute("UPDATE rfqs SET status='REJECTED' WHERE id=?", (rfq["id"],))
    else:  # WITHDRAWN -> the RFQ is open again so the manufacturer can send a new quote
        conn.execute("UPDATE rfqs SET status='SENT' WHERE id=?", (rfq["id"],))
    conn.commit()
    return jsonify({"rfq": rfq_row_to_dict(conn.execute(RFQ_SELECT + " WHERE f.id=?", (rfq["id"],)).fetchone())})


@app.get("/api/requirements/<int:rid>/quotes")
@api_login_required("BUYER")
def compare_quotes(rid):
    """All RFQs for one requirement, with quotes, sorted on the server: ?sort=price|delivery|score"""
    req = requirement_or_404(rid)
    rows = get_db().execute(RFQ_SELECT + " WHERE f.requirement_id=?", (rid,)).fetchall()
    items = [rfq_row_to_dict(r) for r in rows]
    quoted = [i for i in items if i["quote"] and i["quote"]["status"] in ("SUBMITTED", "ACCEPTED")]
    keys = {"price": lambda i: i["quote"]["price"], "delivery": lambda i: i["quote"]["delivery_days"],
            "score": lambda i: -(i["ml"]["on_time_probability"] if i["ml"] else 0)}
    sort = request.args.get("sort", "price")
    quoted.sort(key=keys.get(sort, keys["price"]))
    flags = {}

    def unique_best(items_, key, name):
        """Flag the best quote only if it is strictly better than all others (no badge for ties)."""
        if len(items_) > 1:
            ordered = sorted(items_, key=key)
            if key(ordered[0]) < key(ordered[1]):
                flags[name] = ordered[0]["id"]
    unique_best(quoted, keys["price"], "cheapest")
    unique_best(quoted, keys["delivery"], "fastest")
    unique_best([i for i in quoted if i["ml"]], keys["score"], "highest_ml_score")
    waiting = [i for i in items if i not in quoted]
    return jsonify({"requirement": req, "quotes": quoted, "waiting": waiting, "flags": flags, "sort": sort})


# ------------------------------------------------------------------ dashboard + model info
@app.get("/api/stats")
def stats():
    conn = get_db()
    one = lambda sql, *a: conn.execute(sql, a).fetchone()[0]
    procs = set()
    for r in conn.execute("SELECT processes FROM manufacturers"):
        procs.update(json.loads(r[0]))
    listed = one("SELECT COUNT(*) FROM manufacturers WHERE processes != '[]'")
    demo = one("SELECT COUNT(*) FROM manufacturers WHERE processes != '[]' AND is_demo=1")
    out = {"suppliers": listed, "demo_suppliers": demo, "registered_suppliers": listed - demo,
           "processes_supported": len(procs),
           "requirements": one("SELECT COUNT(*) FROM requirements"),
           "match_runs": one("SELECT COUNT(*) FROM requirements WHERE last_matched_at IS NOT NULL"),
           "supplier_predictions": one("SELECT COUNT(*) FROM matches"),
           "rfqs": one("SELECT COUNT(*) FROM rfqs"), "quotes": one("SELECT COUNT(*) FROM quotes")}
    m = matching.metrics
    out["model"] = ({"name": m["best_model"], "task": m["task"], "training_rows": m["dataset"]["modelling_rows"],
                     "roc_auc": m["test_metrics_best"]["roc_auc"], "pr_auc": m["test_metrics_best"]["pr_auc"],
                     "precision": m["test_metrics_best"]["precision"], "recall": m["test_metrics_best"]["recall"],
                     "trained_at": m["trained_at"]} if m else None)
    user = current_user()
    out["recent"] = {"requirements": [], "matching": [], "rfqs": []}
    if user and user["role"] == "BUYER":
        out["recent"]["requirements"] = [dict(r) for r in conn.execute(
            "SELECT id,product,process,material,quantity,deadline,created_at FROM requirements WHERE buyer_id=? ORDER BY id DESC LIMIT 5", (user["id"],))]
        out["recent"]["matching"] = [dict(r) for r in conn.execute(
            """SELECT id,product,last_matched_at,last_match_count FROM requirements
               WHERE buyer_id=? AND last_matched_at IS NOT NULL ORDER BY last_matched_at DESC LIMIT 5""", (user["id"],))]
    if user and user["role"] == "MANUFACTURER":
        mrow = conn.execute("SELECT id FROM manufacturers WHERE user_id=?", (user["id"],)).fetchone()
        if mrow:
            out["recent"]["rfqs"] = [dict(r) for r in conn.execute(
                """SELECT f.id,f.status,f.created_at,r.product,r.quantity FROM rfqs f JOIN requirements r ON r.id=f.requirement_id
                   WHERE f.manufacturer_id=? ORDER BY f.id DESC LIMIT 5""", (mrow["id"],))]
    return jsonify(out)


@app.get("/api/model")
def model_info():
    if not matching.metrics:
        return jsonify({"error": "No metrics found. Run: python train_model.py"}), 404
    ceiling = BASE / "outputs" / "precision_ceiling.json"
    extra = {"precision_ceiling": json.loads(ceiling.read_text())} if ceiling.exists() else {}
    return jsonify({**matching.metrics, **extra})


@app.get("/outputs/<path:name>")
def output_file(name):
    if not name.lower().endswith(".png"):
        return jsonify({"error": "Not found."}), 404
    return send_from_directory(BASE / "outputs", name)


# ------------------------------------------------------------------ pages (HTML is rendered by templates)
@app.context_processor
def inject_context():
    demo_accounts = get_db().execute("SELECT COUNT(*) FROM users WHERE email LIKE '%@demo.com'").fetchone()[0]
    return {"user": current_user(), "demo_accounts": demo_accounts}


def page(template, role=None, **kw):
    user = current_user()
    if not user:
        return redirect("/login")
    if role and user["role"] != role:
        return render_template("error.html", code=403, message=f"This page is for {role.lower()} accounts."), 403
    return render_template(template, **kw)


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/login")
def login_page():
    return redirect("/") if current_user() else render_template("auth.html")


@app.get("/requirement")
def requirement_page():
    return page("requirement.html", "BUYER")


@app.get("/matches/<int:rid>")
def matches_page(rid):
    return page("matches.html", "BUYER", rid=rid)


@app.get("/suppliers")
def suppliers_page():
    return page("suppliers.html")


@app.get("/supplier/<int:mid>")
def supplier_page(mid):
    return page("supplier.html", mid=mid)


@app.get("/profile")
def profile_page():
    return page("profile.html", "MANUFACTURER")


@app.get("/rfqs")
def rfqs_page():
    return page("rfq.html")


@app.get("/model")
def model_page():
    return render_template("model.html")


init_database()

if __name__ == "__main__":
    app.run(debug=True, port=5000)
