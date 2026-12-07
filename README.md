# ForgeMatch - ML-Ranked Manufacturing Supplier Matchmaking 

Deployed on render : https://forgematch.onrender.com/

ForgeMatch connects **buyers** who need a part manufactured with **manufacturers** who can make it. A buyer describes the part (process, material, quantity, tolerance, deadline, location). ForgeMatch removes suppliers that cannot do the job, then **ranks the rest with a trained machine-learning model** that predicts delivery risk, and explains each ranking. Buyers send RFQs, manufacturers reply with quotations, and buyers compare and accept or reject them.

Python · Flask · SQLite · scikit-learn · plain HTML/CSS/JavaScript.

![Ranked suppliers](docs/05_matches.png)

---

## 0. Read this first: what version 2 achieved, and what it did not

| Goal | Outcome |
|---|---|
| **Precision ≥ 80% for late deliveries on an untouched test set** | **Not achieved, and not achievable with the available data.** Best supported test precision: **22-24%** (95% CI about 12-38%). Section 4 explains why, with reproducible evidence. I did not alter the test set or the evaluation to appear to meet it. |
| Improve the ML pipeline | Done and documented (5 algorithm families, imbalance handling, calibration, validation-based thresholds, bootstrap intervals, paired feature ablation). **The measured improvement is small and within statistical uncertainty.** |
| Remove the artificial look of the data | Done (section 2): 24 invented brand-style suppliers replaced by 10 clearly-labelled sample profiles, versioned and idempotent seeding, a removal command, empty states, and a real supplier directory. |
| ML model at the core of the app | Yes. Every ranking comes from the saved model; tests recompute the scores independently. |
| Everything verified | 30 automated tests + a scripted real-browser run (section 8). |

### Before and after (same chronological test set: 851 orders, 35 late)

| Metric (positive class = late) | Before (v1) | After: F1-optimal threshold | After: riskiest-5% alert budget |
|---|---|---|---|
| **Precision** | 0.189 | **0.221** (95% CI 0.127-0.327) | **0.238** (0.116-0.380) |
| Recall | 0.514 | 0.429 | 0.286 |
| F1 | 0.277 | 0.291 | 0.260 |
| Accuracy | 0.890 | 0.914 | 0.933 |
| ROC-AUC | 0.717 | 0.732 (0.644-0.817) | 0.732 |
| PR-AUC | 0.169 | 0.153 (0.090-0.264) | 0.153 |
| Brier score (lower is better) | 0.0374 | 0.0378 | 0.0378 |
| Orders flagged as late | 95 | 68 | 42 |

**Honest reading:** precision rose about 3 points while recall fell 9 points and PR-AUC fell 1.6 points. Every difference is well inside the confidence intervals (only 35 late orders exist in the test set), so version 2 did **not** produce a statistically meaningful improvement. *Accuracy is not precision:* 96% of test orders are on time, so a model that never predicts "late" is 96% accurate.

---

## 1. The ML problem

> For an order and a supplier, what is the probability that the supplier delivers it **late**?

* Binary classification; **positive class = late** (delivered after the scheduled date).
* **Precision** = of the orders the model flags as late, the share that really were late. **Recall** = of the truly late orders, the share it flags.
* ForgeMatch ranks eligible suppliers by on-time likelihood = 1 − P(late), where P(late) is the calibrated model output.

### Dataset
**USAID SCMS Delivery History Dataset**: 10,324 real procurement orders (2006-2015). Source: https://data.usaid.gov/HIV-AIDS/Supply-Chain-Shipment-Pricing-Dataset/a3rc-nmf6 (CSV: `https://data.usaid.gov/api/views/a3rc-nmf6/rows.csv?accessType=DOWNLOAD`). The copy in `data/scms_delivery_history.csv` (md5 `75ada24f6df3870fda5fde6a2e24cdad`) is byte-identical in three GitHub repositories; the official portal was not reachable from my build environment, so please compare it with the official download. It is published by USAID as open government data; I found no formal license text, so check the portal's terms before redistributing.

| Step | Rows |
|---|---|
| Raw orders (0 exact duplicates) | 10,324 |
| Removed: shipped from SCMS's own warehouse (no supplier choice) | 5,404 |
| Removed: PO date not captured | 328 |
| Removed: scheduled date before PO date (impossible lead time) | 338 |
| **Modelling rows** (68 suppliers) | **4,254**: 3,999 on time, **255 late (6.0%)** |

Missing values: Shipment Mode (48 rows) becomes "Unknown"; first-time orders with no supplier history (109) get the median plus a "was missing" flag.

### Is the data right for manufacturing? (investigated)
**Only partly.** It is health-commodity procurement, so:
* It has no process, material or tolerance columns, and I did not invent any. Those stay **hard filters**.
* The 7 features are domain-neutral (order size vs. what a supplier has handled, deadline vs. its typical lead time, track record, transport mode, delivery terms) and are computed identically for a ForgeMatch requirement. **Whether their effects transfer to manufacturing is untested**, because no manufacturing outcome data was available.
* **Search for a better dataset:** the public supplier-delivery datasets I could find on GitHub describe themselves as synthetic or fictional ("synthetic data", "reproducible synthetic data", portfolio projects). Training on them would only recover the generator's own rules, so I did not use them. The Olist e-commerce data is real but covers retail marketplace sellers, not manufacturers, and was not evaluated. I did not fabricate manufacturing outcomes.
* **The model supports:** comparing suppliers by general delivery-risk factors. **It does not support:** confident predictions that a specific order will be late, or absolute on-time guarantees.

### Features (7, defined once in `features.py` and shared by training and the app)
| Feature | Meaning |
|---|---|
| `log_lead_ratio` | ln(days until deadline ÷ supplier's typical lead time) |
| `log_qty_vs_typical` | ln(quantity ÷ supplier's typical order size) |
| `log_qty_vs_largest` | ln(quantity ÷ largest order the supplier has delivered) |
| `supplier_log_past_orders` | ln(1 + past orders) |
| `supplier_late_rate` | past late share, smoothed toward the average |
| `shipment_mode` | Air / Truck / Ocean / Unknown (the requirement's delivery mode) |
| `incoterm` | EXW / FCA / CIP / DDP / Other (the supplier's delivery terms) |

**No leakage:** a supplier's history for an order uses only orders already *delivered* before that order's PO date (unit-tested). The split is chronological: oldest 80% = development (3,403 orders, 220 late, Apr 2006 - Apr 2014); newest 20% = test (851 orders, 35 late, Apr 2014 - Aug 2015). No date feature; no freight or weight (only known after shipping).

## 2. Realistic data and application behaviour

**Audit findings in version 1:** 24 invented brand-style companies; reference histories pasted onto them with implausible order-size shapes (largest order up to 416× typical) and some "perfect" records (0 late of 326 orders); a seeding rule tied to "table is empty".

**Now:**
* There is **no public registry of real manufacturers with verified capabilities**, so none is bundled and none is invented as "real".
* **10 sample profiles** (not 24), each marked **Demo** on every screen, with plain descriptive names (`<City> <speciality>`), no contact details, and **no generated company blurbs** (the description is left empty).
* **Hand-checked consistency**, enforced by tests: minimum order ≤ typical order ≤ largest order ≤ monthly capacity; certifications fit the work (ISO 13485 only with moulding or machining); coarse processes such as forging or welding never claim tight tolerances; processes, materials and certifications come from fixed lists.
* **The only borrowed data is order history**, and only the real counts (orders, late orders) of anonymised SCMS suppliers of similar size (12-175 orders, 1-14% late). Each profile states this. Two profiles have no history, to show the new-supplier case.
* **No seeded requirements, RFQs, quotes, reviews or statistics.** Dashboard counts come from the database and separate demo from registered suppliers.
* **Seeding is versioned and idempotent** (`meta.demo_version`): restarting never duplicates records; databases from version 1 are migrated automatically (old sample suppliers removed, new ones installed). Start empty with `FORGEMATCH_NO_DEMO=1`, or remove the samples with `python seed_demo.py --remove` (real registrations are never touched; unit-tested).
* New **Supplier directory** (search, process / material / city / certification filters, sorting, demo toggle) and **empty states** for no suppliers, no matches, no RFQs and no quotes.
* Buttons, forms and filters were exercised in the browser run; success messages appear only after the server confirms.

## 3. Training pipeline (`train_model.py`)

1. **Feature ablation** (paired across 5 time-series folds, reference Random Forest). Removing "supplier track record" lowers CV PR-AUC by 0.052 and "order size" by 0.056 (worse in 4 of 5 and 5 of 5 folds, SE ≈ 0.03). Removing "transport mode" or "deadline" appeared to help slightly (+0.016, +0.013) but within noise (SE 0.015 and 0.013; better in only 3 of 5 and 2 of 5 folds), so **all 7 features are kept**. A candidate "recent lateness (last 10 orders)" feature was worse in all 5 folds and was **not adopted**.
2. **Five algorithm families tuned** (grids of 6-16 combinations) with class-imbalance options (`class_weight`, `scale_pos_weight`), selected by **cross-validated PR-AUC** on development data only:

| Model | CV PR-AUC (mean ± sd) | CV ROC-AUC | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.175 ± 0.084 | 0.690 | 0.150 | 0.840 |
| **Random Forest (selected)** (balanced_subsample, depth 6, leaf 5) | **0.224 ± 0.101** | 0.724 | 0.153 | 0.732 |
| Gradient Boosting | 0.189 ± 0.095 | 0.688 | 0.101 | 0.743 |
| LightGBM | 0.212 ± 0.111 | 0.691 | 0.087 | 0.720 |
| XGBoost | 0.214 ± 0.121 | 0.698 | 0.112 | 0.727 |
| *Baseline: always predict on time* | | | 0.041 | 0.500 |
| *Baseline: rule using only the supplier's past late rate (no ML)* | | | 0.092 | 0.731 |

   CatBoost was not used (heavy dependency, no expected benefit on 7 tabular features). The top models are within one standard deviation of each other, so the choice is not statistically clear-cut; Logistic Regression has the highest *test* ROC-AUC, but selection followed the rule fixed beforehand. Test numbers in this table are raw model output and were not used to choose.
3. **Probability calibration** was chosen on validation (out-of-fold) predictions by forward-chaining Brier score: none 0.1005, **sigmoid 0.0663**, isotonic 0.0665. The class-weighted forest's raw probabilities are far too high, so a sigmoid calibrator is applied inside the saved model (`features.late_probability`). After calibration the test Brier score is 0.0378, the same as version 1 (0.0374).
4. **Thresholds are chosen only on validation predictions.** Three operating points, evaluated once on the test set:

| Operating point | Threshold | Validation precision (flagged) | Test flagged | **Test precision** (95% CI) | Test recall | F1 | Accuracy | TN, FP, FN, TP |
|---|---|---|---|---|---|---|---|---|
| F1-optimal | 0.160 | 25% (248) | 68 | **22.1%** (12.7-32.7%) | 42.9% | 0.291 | 91.4% | 763, 53, 20, 15 |
| Highest validation precision (≥ 25 flagged) | 0.279 | 29% (41) | 0 | undefined | 0% | 0 | 95.9% | 816, 0, 35, 0 |
| Alert budget: riskiest 5% (fixed in advance) | 0.177 | n/a | 42 | **23.8%** (11.6-38.0%) | 28.6% | 0.260 | 93.3% | 784, 32, 25, 10 |

   **Process note:** I first allowed thresholds supported by only 10 validation orders; that threshold flagged zero test orders, so I raised the minimum to 25. It did not change the outcome (still zero flagged), but it was a change made after seeing a test result, and I am disclosing it.
5. **The final model is evaluated on the test set once.** Model, calibrator and thresholds are saved in `models/supplier_model.joblib`; metrics and charts are written to `outputs/`. Training is deterministic (re-running reproduced identical numbers).

**Ranking check on the test set:** the riskiest 5% of orders were late 23.8% of the time (base rate 4.1%), the riskiest 10% 18.8%, the safest half 3.1%; the riskiest 20% contained 54% of all late orders. **Permutation importance (test):** supplier late rate 0.056 > order size vs. largest order 0.029 > Incoterm 0.020 > deadline vs. lead time 0.015 > transport mode 0.014 > quantity vs. typical order 0.012 > supplier experience -0.027 (shuffling it *improved* the score, so it is not reliably useful on the newest period).

## 4. Why 80% precision is not reachable

`python analysis_precision_ceiling.py` (development data only, out-of-fold predictions; output `outputs/precision_ceiling.json`, also shown on the ML model page). Precision among the 25 / 50 / 100 highest-ranked orders:

| Experiment | Top 25 | Top 50 | Top 100 |
|---|---|---|---|
| Logistic Regression / Random Forest / Gradient Boosting / LightGBM / XGBoost on the 7 deployable features | 32 / 28 / 20 / 32 / 24 % | 26 / 30 / 16 / 30 / 20 % | 18 / 23 / 27 / 22 / 22 % |
| Random Forest + number of lines on the same PO (**ForgeMatch cannot know this**) | 48% | 46% | 31% |
| Random Forest + order value, unit price, country, product group, manufacturing site, PO lines (**not portable to manufacturing**) | 40% | 44% | 32% |
| Random Forest, stricter target "late by 7+ / 14+ / 30+ days" | n/a | 26 / 16 / 8 % | n/a |

(LightGBM with PO-line information reached 52 / 50 / 34%, the best result of any experiment.)

* **Late orders are shipment-level events:** 242 of 255 late orders sit on purchase orders with several lines, which are delayed together. Nothing known at ordering time tells which shipments slip.
* **Five tuned algorithm families plateau at the same level.** None approaches 80% on any support-controlled measure.
* **Extra information helps only a little**, even information ForgeMatch could never have (best top-50 precision 50%).
* **High-confidence predictions do not transfer across time:** validation predictions reached 38% late probability, but in the test period the maximum was 21%, because the late rate fell from 7.3% (validation) to 4.1% (test) and supplier behaviour changed.
* A threshold can always be pushed high enough to show high precision on a handful of orders, but that is a statistical accident, not a reliable model. I report only operating points with real support (≥ 25 validation orders) and show test results with confidence intervals.
* **What would be needed:** real manufacturing purchase-order histories with promised and actual delivery dates (thousands of late events), plus shipment-level and capacity-load information.

## 5. How supplier matching works (`matching.py`)
1. **Hard filters:** process, material, capacity ≥ quantity, minimum order ≤ quantity, and (if both are given) the supplier's best tolerance ≤ the required tolerance.
2. The 7 features are built for each remaining (requirement, supplier) pair.
3. The saved model plus calibrator produce P(late); suppliers are **sorted by it**. There is no hand-written weighted score.
4. Suitability bands come from the model's numbers: *Strong* below the training average late rate (6.5%), *Weak* above the F1-optimal threshold (16.0%), otherwise *Moderate*.
5. Results are stored in `matches` and displayed; JavaScript only reorders or filters what the backend returned.

**Explainability:** "Why this rank?" re-runs the same saved model five times, each time replacing one group of inputs with typical training values, and shows the change in on-time likelihood. It describes the model's behaviour, not proven causes. **Known weakness:** in the training data, suppliers with little history were rarely late, so new suppliers are not penalised; the results screen shows an evidence warning instead of silently adjusting scores.

## 6. System design
`app.py` (routes, auth, validation, RFQ and quote logic) · `database.py` (schema, sample data) · `matching.py` · `features.py` · `train_model.py` · `analysis_precision_ceiling.py` · `seed_demo.py` · `templates/` · `static/` · `tests/test_app.py`.

* **Database (SQLite):** `users`, `manufacturers`, `requirements`, `matches`, `rfqs`, `quotes`, `meta`; foreign keys, UNIQUE (one RFQ per requirement + supplier), CHECK constraints.
* **Auth:** PBKDF2-SHA256 password hashes, signed session cookie (SameSite=Lax), BUYER / MANUFACTURER roles on every API route, ownership checks.
* **RFQ rules:** `SENT` → quote → `QUOTED` → buyer accepts (`ACCEPTED`; other open RFQs for the requirement become `CLOSED` and their open quotes `REJECTED`) or rejects (`REJECTED`); a manufacturer may withdraw a quote (the RFQ returns to `SENT`).
* **API:** `/api/auth/*`, `/api/meta`, `/api/stats`, `/api/model`, `/api/requirements[/<id>[/match|/matches|/quotes]]`, `/api/manufacturers[/<id>|/me]`, `/api/rfqs[/<id>[/quotes]]`, `PATCH /api/quotes/<id>/status`. Pages: `/`, `/login`, `/requirement`, `/matches/<id>`, `/suppliers`, `/supplier/<id>`, `/profile`, `/rfqs`, `/model`.

## 7. Installation (Windows + VS Code)
Python 3.11+ (3.12 tested). In the VS Code terminal (PowerShell), inside the `ForgeMatch` folder:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt          # enough to run the app
python app.py                                       # open http://127.0.0.1:5000
```
If PowerShell blocks activation: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

To retrain, rerun the precision analysis, or run the tests:
```powershell
python -m pip install -r requirements-train.txt
python train_model.py                  # a few minutes, CPU only
python analysis_precision_ceiling.py   # about 3 minutes
python -m pytest -q
```
The database is created on first run (`database/forgematch.db`; delete it to reset). If the model cannot be loaded (different scikit-learn version), run `python train_model.py` once.

**Sample accounts** (password `demo1234`, present only while sample data is installed): buyer `buyer@demo.com` (also `buyer2@demo.com`); manufacturers `supplier01@demo.com` ... `supplier10@demo.com`. Remove them with `python seed_demo.py --remove`.

## 8. What I verified
* **30 automated tests pass** (`python -m pytest -q`): leakage check; model loading and calibration; scores recomputed independently from the saved model; stored confusion matrices consistent with precision, recall and accuracy; the "80% met" claim can only be true if a supported operating point really reaches it; thresholds chosen on validation and the test period strictly after development; model chosen by cross-validation only; the threshold search finds 80% only when it exists (synthetic check); sample-data consistency, idempotent seeding, migration from old data, safe removal, empty platform; hard filters, ranking order, the full buyer and manufacturer RFQ and quote workflow, authorisation, validation.
* **Scripted real-browser run (Chromium/Playwright):** login, validation errors, requirement creation, ML ranking, sort/filter, comparison, 3 RFQs, 3 manufacturer quotes, quote comparison and acceptance, directory filters and empty states, the ML model page, and a 390 px mobile layout with no horizontal overflow. The only console errors were two expected ones (the deliberate empty-form 400 and the first-visit 404 before the first match run).
* **Not tested:** Windows itself, browsers other than Chromium, concurrent users.

## 9. Limitations
* Trained on another industry's data (2006-2015) and unvalidated on manufacturing outcomes.
* Late-order precision is about 22-24%: useful for relative comparison, not for confident individual predictions.
* Only 255 late orders (35 in the test set); the choice among the top models is not statistically clear, and the improvement over version 1 is within noise.
* Supplier track records on profiles are self-reported and unverified; nothing updates them from completed ForgeMatch orders yet.
* Location and tolerance are not model inputs (no equivalent in the data).
* Prototype security: no rate limiting, email verification or HTTPS; set `FORGEMATCH_SECRET` and use a production server before any deployment.

## 10. Future scope
Record real outcomes of accepted ForgeMatch orders and retrain on them (the one change that could substantially improve precision); verify supplier credentials; add process-specific features once manufacturing data exists; PO and shipment-level features; notifications and messaging; migrations and a production database.



