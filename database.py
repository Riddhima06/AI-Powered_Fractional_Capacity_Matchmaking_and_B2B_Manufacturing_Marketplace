"""
database.py - SQLite schema, small helpers, reference lists and demo seed data.

We use Python's built-in sqlite3 module with plain SQL so the code is easy to read.
Tables: users, manufacturers, requirements, matches, rfqs, quotes.
"""
import json
import math
import os
import sqlite3
from datetime import datetime
from pathlib import Path

from werkzeug.security import generate_password_hash

BASE = Path(__file__).parent
DB_PATH = Path(os.environ.get("FORGEMATCH_DB", BASE / "database" / "forgematch.db"))

# ------------------------------------------------------------------ reference lists (used for validation + forms)
PROCESSES = ["CNC Machining", "Injection Molding", "Sheet Metal Fabrication", "Die Casting", "Forging",
             "Laser Cutting", "Stamping", "Welding & Fabrication", "3D Printing"]
MATERIALS = ["Aluminium", "Mild Steel", "Stainless Steel", "Cast Iron", "Copper", "Brass", "Titanium",
             "ABS", "Nylon", "Polycarbonate", "Polypropylene"]
CATEGORIES = ["Automotive", "Aerospace", "Electronics", "Industrial machinery", "Medical devices",
              "Consumer products", "Energy", "Other"]
CERTIFICATIONS = ["ISO 9001", "ISO 14001", "IATF 16949", "AS9100", "ISO 13485", "ISO 45001"]
# user-facing label -> value the model was trained on
DELIVERY_MODES = {"Road": "Truck", "Air": "Air", "Sea": "Ocean"}
INCOTERMS = ["EXW", "FCA", "CIP", "DDP", "Other"]
CITIES = {  # name: (latitude, longitude)
    "Delhi": (28.6139, 77.2090), "Mumbai": (19.0760, 72.8777), "Pune": (18.5204, 73.8567),
    "Bengaluru": (12.9716, 77.5946), "Chennai": (13.0827, 80.2707), "Hyderabad": (17.3850, 78.4867),
    "Ahmedabad": (23.0225, 72.5714), "Kolkata": (22.5726, 88.3639), "Jaipur": (26.9124, 75.7873),
    "Coimbatore": (11.0168, 76.9558), "Meerut": (28.9845, 77.7064), "Ludhiana": (30.9010, 75.8573),
    "Mathura": (27.4924, 77.6737), "Noida": (28.5355, 77.3910), "Gurugram": (28.4595, 77.0266),
    "Faridabad": (28.4089, 77.3178), "Agra": (27.1767, 78.0081), "Kanpur": (26.4499, 80.3319),
    "Rajkot": (22.3039, 70.8022), "Nashik": (19.9975, 73.7898), "Vadodara": (22.3072, 73.1812),
}

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('BUYER', 'MANUFACTURER')),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS manufacturers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER UNIQUE REFERENCES users(id),
    company_name TEXT NOT NULL,
    location TEXT, latitude REAL, longitude REAL,
    processes TEXT NOT NULL DEFAULT '[]',        -- JSON lists
    materials TEXT NOT NULL DEFAULT '[]',
    machines TEXT NOT NULL DEFAULT '[]',
    certifications TEXT NOT NULL DEFAULT '[]',
    capacity INTEGER NOT NULL DEFAULT 0,         -- units per month (hard filter)
    minimum_order INTEGER NOT NULL DEFAULT 1,    -- minimum order quantity (hard filter)
    lead_time_days INTEGER NOT NULL DEFAULT 30,  -- typical lead time (model input)
    best_tolerance_mm REAL,                      -- tightest tolerance supplier can hold (hard filter if given)
    incoterm TEXT NOT NULL DEFAULT 'EXW',        -- delivery terms offered (model input)
    past_orders INTEGER NOT NULL DEFAULT 0,      -- track record (model input)
    past_late_orders INTEGER NOT NULL DEFAULT 0,
    typical_order_qty INTEGER,                   -- track record (model input, optional)
    largest_order_qty INTEGER,
    about TEXT DEFAULT '',
    is_demo INTEGER NOT NULL DEFAULT 0,
    track_record_note TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS requirements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    buyer_id INTEGER NOT NULL REFERENCES users(id),
    product TEXT NOT NULL, category TEXT,
    process TEXT NOT NULL, material TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    tolerance_mm REAL,
    deadline TEXT NOT NULL,                      -- date the buyer needs the parts (YYYY-MM-DD)
    location TEXT, delivery_mode TEXT NOT NULL DEFAULT 'Road',
    notes TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    last_matched_at TEXT, last_match_count INTEGER,
    last_match_summary TEXT                      -- JSON: eligible/excluded counts of the last match run
);
CREATE TABLE IF NOT EXISTS matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    requirement_id INTEGER NOT NULL REFERENCES requirements(id) ON DELETE CASCADE,
    manufacturer_id INTEGER NOT NULL REFERENCES manufacturers(id),
    rank INTEGER NOT NULL,
    on_time_probability REAL NOT NULL,           -- model output: 1 - P(late)
    late_probability REAL NOT NULL,
    suitability TEXT NOT NULL,
    explanation TEXT NOT NULL,                   -- JSON: what-if factors
    lead_days_used INTEGER, model_version TEXT, created_at TEXT NOT NULL,
    UNIQUE (requirement_id, manufacturer_id)
);
CREATE TABLE IF NOT EXISTS rfqs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    requirement_id INTEGER NOT NULL REFERENCES requirements(id) ON DELETE CASCADE,
    manufacturer_id INTEGER NOT NULL REFERENCES manufacturers(id),
    status TEXT NOT NULL DEFAULT 'SENT' CHECK (status IN ('SENT','QUOTED','ACCEPTED','REJECTED','CLOSED')),
    message TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE (requirement_id, manufacturer_id)
);
CREATE TABLE IF NOT EXISTS quotes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rfq_id INTEGER NOT NULL REFERENCES rfqs(id) ON DELETE CASCADE,
    price REAL NOT NULL CHECK (price > 0),       -- total price in INR
    delivery_days INTEGER NOT NULL CHECK (delivery_days > 0),
    available_capacity INTEGER NOT NULL CHECK (available_capacity >= 0),
    notes TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'SUBMITTED' CHECK (status IN ('SUBMITTED','ACCEPTED','REJECTED','WITHDRAWN')),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_req_buyer ON requirements(buyer_id);
CREATE INDEX IF NOT EXISTS idx_rfq_req ON rfqs(requirement_id);
CREATE INDEX IF NOT EXISTS idx_quote_rfq ON quotes(rfq_id);
"""


def now():
    return datetime.now().isoformat(timespec="seconds")


def connect(path=None):
    conn = sqlite3.connect(str(path or DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def distance_km(city_a, city_b):
    """Great-circle (Haversine) distance between two known cities, or None if either is unknown."""
    if city_a not in CITIES or city_b not in CITIES:
        return None
    (la1, lo1), (la2, lo2) = CITIES[city_a], CITIES[city_b]
    p1, p2 = math.radians(la1), math.radians(la2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return round(6371 * 2 * math.asin(math.sqrt(a)))


def manufacturer_to_dict(row):
    """sqlite Row -> plain dict, decoding the JSON list columns."""
    d = dict(row)
    for key in ("processes", "materials", "machines", "certifications"):
        d[key] = json.loads(d[key] or "[]")
    return d


# ------------------------------------------------------------------ demo (sample) data
# SAMPLE DATA POLICY
#  * There is NO public registry of real manufacturers with verified capabilities, so none is bundled.
#  * The 10 profiles below are SAMPLE PROFILES for demonstrating the workflow. They are not real companies,
#    carry no contact details, and every screen marks them "Demo".
#  * Names are plain descriptors (city + speciality), not brand names.
#  * Capabilities are hand-checked to be consistent: tolerance fits the machines, certifications fit the work,
#    minimum order <= typical order <= largest order <= monthly capacity.
#  * Order histories (number of past orders and how many were late) are copied from REAL, anonymised suppliers of
#    similar size in the public SCMS dataset (see data/vendor_track_records.json). Two profiles have no history.
DEMO_PASSWORD = "demo1234"
DEMO_VERSION = "2"
DEMO_BUYERS = [("Demo Buyer", "buyer@demo.com"), ("Second Demo Buyer", "buyer2@demo.com")]

# name, city, processes, materials, machines, certifications, capacity/month, min order, lead days,
# best tolerance mm, incoterm, typical order, largest order, reference supplier id (None = no history)
DEMO_SUPPLIERS = [
    ("Meerut CNC & Laser Shop", "Meerut", ["CNC Machining", "Laser Cutting"], ["Aluminium", "Mild Steel", "Stainless Steel"],
     ["Vertical machining centres", "CNC lathes", "Fibre laser cutter"], ["ISO 9001"], 6000, 25, 14, 0.02, "EXW", 400, 2500, "SCMS-V13"),
    ("Pune 5-Axis Machining Shop", "Pune", ["CNC Machining"], ["Aluminium", "Titanium", "Stainless Steel"],
     ["5-axis machining centre", "CMM inspection"], ["ISO 9001", "AS9100"], 2500, 10, 28, 0.01, "DDP", 150, 800, "SCMS-V18"),
    ("Ludhiana Forging & Die Casting Unit", "Ludhiana", ["Forging", "Die Casting"], ["Mild Steel", "Aluminium", "Cast Iron"],
     ["Forging press", "Cold-chamber die-casting machine"], ["ISO 9001", "ISO 14001"], 20000, 200, 25, 0.1, "EXW", 2000, 10000, "SCMS-V09"),
    ("Coimbatore Turned Parts Works", "Coimbatore", ["CNC Machining", "Stamping"], ["Aluminium", "Brass", "Mild Steel"],
     ["CNC turning centres", "Mechanical press"], ["ISO 9001", "IATF 16949"], 12000, 100, 18, 0.03, "FCA", 1200, 6000, "SCMS-V11"),
    ("Bengaluru Injection Moulding Unit", "Bengaluru", ["Injection Molding", "3D Printing"], ["ABS", "Nylon", "Polycarbonate", "Polypropylene"],
     ["Injection moulding presses", "SLS printer"], ["ISO 9001", "ISO 13485"], 50000, 500, 21, 0.05, "DDP", 5000, 25000, "SCMS-V16"),
    ("Ahmedabad Sheet Metal & Fabrication Shop", "Ahmedabad", ["Sheet Metal Fabrication", "Laser Cutting", "Welding & Fabrication"],
     ["Mild Steel", "Stainless Steel", "Aluminium"], ["CNC press brake", "Fibre laser cutter", "MIG/TIG welding cells"], ["ISO 9001"],
     5000, 20, 12, 0.1, "EXW", 300, 1500, "SCMS-V21"),
    ("Chennai Die Casting Foundry", "Chennai", ["Die Casting", "CNC Machining"], ["Aluminium", "Cast Iron"],
     ["Die-casting machines", "Vertical machining centres"], ["ISO 9001", "IATF 16949", "ISO 14001"], 30000, 300, 30, 0.05, "EXW", 3000, 12000, "SCMS-V23"),
    ("Jaipur Brass & Copper Components Works", "Jaipur", ["CNC Machining", "Stamping"], ["Brass", "Copper", "Aluminium"],
     ["CNC lathes", "Stamping press"], ["ISO 9001"], 9000, 100, 20, 0.05, "EXW", 800, 4000, "SCMS-V28"),
    ("Delhi Prototype Machining Studio", "Delhi", ["CNC Machining", "3D Printing"], ["Aluminium", "ABS", "Nylon"],
     ["Vertical machining centre", "FDM printers"], [], 1500, 1, 7, 0.05, "EXW", None, None, None),
    ("Noida Enclosure Fabrication Unit", "Noida", ["Sheet Metal Fabrication", "Stamping", "Laser Cutting"], ["Aluminium", "Mild Steel", "Stainless Steel"],
     ["Turret punch press", "Fibre laser cutter"], [], 8000, 50, 10, 0.1, "FCA", None, None, None),
]


def _get_meta(conn, key):
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def _set_meta(conn, key, value):
    conn.execute("INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))


def remove_demo_data(conn):
    """Delete every demo supplier + demo account and anything attached to them. Returns how many suppliers were removed."""
    ids = [r[0] for r in conn.execute("SELECT id FROM manufacturers WHERE is_demo=1")]
    users = [r[0] for r in conn.execute("SELECT user_id FROM manufacturers WHERE is_demo=1 AND user_id IS NOT NULL")]
    for mid in ids:
        conn.execute("DELETE FROM quotes WHERE rfq_id IN (SELECT id FROM rfqs WHERE manufacturer_id=?)", (mid,))
        conn.execute("DELETE FROM rfqs WHERE manufacturer_id=?", (mid,))
        conn.execute("DELETE FROM matches WHERE manufacturer_id=?", (mid,))
        conn.execute("DELETE FROM manufacturers WHERE id=?", (mid,))
    for uid in users:
        conn.execute("DELETE FROM users WHERE id=?", (uid,))
    # saved rankings that referenced demo suppliers are stale: make buyers re-run matching
    conn.execute("UPDATE requirements SET last_matched_at=NULL, last_match_count=NULL, last_match_summary=NULL")
    conn.commit()
    return len(ids)


def add_demo_data(conn):
    """Insert the sample profiles. Safe to call twice: existing demo accounts are skipped, never duplicated."""
    records = {r["id"]: r for r in json.loads((BASE / "data" / "vendor_track_records.json").read_text())}
    pw = generate_password_hash(DEMO_PASSWORD, method="pbkdf2:sha256")
    for name, email in DEMO_BUYERS:
        if not conn.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
            conn.execute("INSERT INTO users (name,email,password_hash,role,created_at) VALUES (?,?,?,?,?)", (name, email, pw, "BUYER", now()))
    added = 0
    for number, (name, city, procs, mats, machines, certs, cap, min_order, lead, tol, incoterm, typical, largest, ref) in enumerate(DEMO_SUPPLIERS, start=1):
        email = f"supplier{number:02d}@demo.com"
        if conn.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
            continue
        uid = conn.execute("INSERT INTO users (name,email,password_hash,role,created_at) VALUES (?,?,?,?,?)",
                           (name, email, pw, "MANUFACTURER", now())).lastrowid
        past, late, note = 0, 0, "Sample profile with no order history (new supplier)."
        if ref:
            r = records[ref]
            past, late = r["past_orders"], r["past_late"]
            note = (f"Sample profile. Its order history ({past} orders, {late} delivered late) is copied from a real, anonymised "
                    f"supplier ({ref}) in the public SCMS dataset. It is not a record of any real company.")
        lat, lon = CITIES[city]
        conn.execute(
            """INSERT INTO manufacturers (user_id,company_name,location,latitude,longitude,processes,materials,machines,
               certifications,capacity,minimum_order,lead_time_days,best_tolerance_mm,incoterm,past_orders,past_late_orders,
               typical_order_qty,largest_order_qty,about,is_demo,track_record_note,created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'',1,?,?)""",
            (uid, name, city, lat, lon, json.dumps(procs), json.dumps(mats), json.dumps(machines), json.dumps(certs),
             cap, min_order, lead, tol, incoterm, past, late, typical, largest, note, now()))
        added += 1
    conn.commit()
    return added


def init_db(path=None):
    """Create tables; install sample profiles once per DEMO_VERSION (never on every start, never twice).
    Set FORGEMATCH_NO_DEMO=1 to start with an empty platform."""
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = connect(path)
    conn.executescript(SCHEMA)
    if _get_meta(conn, "demo_version") != DEMO_VERSION:
        remove_demo_data(conn)                      # replaces sample data from older versions of this project
        if os.environ.get("FORGEMATCH_NO_DEMO") != "1":
            add_demo_data(conn)
        _set_meta(conn, "demo_version", DEMO_VERSION)
        conn.commit()
    conn.close()
