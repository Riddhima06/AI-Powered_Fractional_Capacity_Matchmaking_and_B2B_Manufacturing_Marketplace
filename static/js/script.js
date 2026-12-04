/* ForgeMatch - front-end logic (vanilla JavaScript, no frameworks).
   IMPORTANT: this file never calculates supplier rankings or scores. It only asks the backend
   (which runs the trained ML model) and displays the answer.
   Sections: 1 helpers | 2 shared UI | 3 home | 4 auth | 5 requirement | 6 matches | 7 supplier + directory | 8 profile | 9 RFQs | 10 model page */

// ============================================================ 1. helpers
const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
const inr = (n) => "₹" + Number(n).toLocaleString("en-IN", { maximumFractionDigits: 0 });
const num = (n) => Number(n).toLocaleString("en-IN");
const fmtDate = (s) => (s ? new Date(s).toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" }) : "-");
const fmtDateTime = (s) => (s ? new Date(s).toLocaleString("en-GB", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" }) : "-");

async function api(path, { method = "GET", body } = {}) {
  const res = await fetch(path, {
    method, credentials: "same-origin",
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  let data = {};
  try { data = await res.json(); } catch (_) { /* non-JSON error page */ }
  if (!res.ok) {
    if (res.status === 401 && !location.pathname.startsWith("/login")) { location.href = "/login"; }
    const err = new Error(data.error || "Request failed.");
    err.status = res.status; err.fields = data.fields || {};
    throw err;
  }
  return data;
}

function toast(message, type = "") {
  const el = document.createElement("div");
  el.className = "toast " + type; el.textContent = message;
  $("#toasts").append(el);
  setTimeout(() => el.remove(), 4200);
}

function fillSelect(select, options, placeholder) {
  select.innerHTML = (placeholder ? `<option value="">${esc(placeholder)}</option>` : "") +
    options.map((o) => `<option value="${esc(o)}">${esc(o)}</option>`).join("");
}

function clearErrors(form) {
  $$(".field.invalid", form).forEach((f) => f.classList.remove("invalid"));
  $$(".field-error", form).forEach((e) => (e.textContent = ""));
  const fe = $(".form-error", form); if (fe) { fe.classList.add("hidden"); fe.textContent = ""; }
}

function showErrors(form, err) {
  clearErrors(form);
  for (const [name, msg] of Object.entries(err.fields || {})) {
    const input = form.elements[name];
    const field = input ? input.closest(".field") : $(`[data-for="${name}"]`, form)?.closest(".field");
    if (field) { field.classList.add("invalid"); const e = $(".field-error", field); if (e) e.textContent = msg; }
  }
  const fe = $(".form-error", form);
  if (fe) { fe.textContent = err.message; fe.classList.remove("hidden"); }
  $(".invalid", form)?.scrollIntoView({ block: "center", behavior: "smooth" });
}

async function withBusy(button, fn) {
  const label = button.innerHTML; button.disabled = true; button.innerHTML = '<span class="spinner"></span> Working...';
  try { return await fn(); } finally { button.disabled = false; button.innerHTML = label; }
}

function openModal(title, bodyHtml, { wide = false, footer = "" } = {}) {
  const back = document.createElement("div");
  back.className = "modal-back";
  back.innerHTML = `<div class="modal ${wide ? "wide" : ""}" role="dialog" aria-modal="true" aria-label="${esc(title)}">
    <div class="modal-head"><h3>${esc(title)}</h3><button class="x" aria-label="Close">&times;</button></div>
    <div class="modal-body">${bodyHtml}</div>${footer ? `<div class="modal-foot">${footer}</div>` : ""}</div>`;
  const close = () => back.remove();
  back.addEventListener("click", (e) => { if (e.target === back) close(); });
  $(".x", back).addEventListener("click", close);
  document.addEventListener("keydown", function onKey(e) { if (e.key === "Escape") { close(); document.removeEventListener("keydown", onKey); } });
  document.body.append(back);
  return { el: back, close };
}

const badge = (text, cls) => `<span class="badge b-${esc(cls || text)}">${esc(text)}</span>`;
const tags = (list, cls = "") => (list && list.length ? `<div class="tags">${list.map((t) => `<span class="tag ${cls}">${esc(t)}</span>`).join("")}</div>` : '<span class="muted">None listed</span>');

// ============================================================ 2. shared UI
$("#logout-btn")?.addEventListener("click", async () => { await api("/api/auth/logout", { method: "POST" }); location.href = "/"; });
$("#menu-toggle")?.addEventListener("click", () => $("#topbar").classList.toggle("open"));

const page = document.body.dataset.page;
const role = document.body.dataset.role;
const pages = { home: initHome, suppliers: initSuppliers, auth: initAuth, requirement: initRequirement, matches: initMatches, supplier: initSupplier, profile: initProfile, rfq: initRfq, model: initModel };
if (pages[page]) pages[page]().catch((e) => { console.error(e); toast(e.message || "Something went wrong.", "error"); });

// ============================================================ 3. home / dashboard
async function initHome() {
  const s = await api("/api/stats");
  $("#statbar").innerHTML = [
    [s.suppliers, s.demo_suppliers ? `Suppliers listed (${s.demo_suppliers} demo)` : "Suppliers listed"], [s.processes_supported, "Processes supported"], [s.requirements, "Requirements submitted"],
    [s.match_runs, "Matching runs"], [s.supplier_predictions, "Supplier predictions made"], [s.rfqs, "RFQs sent"],
  ].map(([n, l]) => `<div class="stat"><b>${num(n)}</b><span>${l}</span></div>`).join("");

  const m = s.model;
  $("#model-card").innerHTML = m ? `<h3>Model in use</h3><dl>
      <dt>Algorithm</dt><dd>${esc(m.name)}</dd><dt>Trained on</dt><dd>${num(m.training_rows)} real orders</dd>
      <dt>Test ROC-AUC</dt><dd>${m.roc_auc.toFixed(3)}</dd><dt>Test PR-AUC</dt><dd>${m.pr_auc.toFixed(3)}</dd><dt>Late-order precision / recall</dt><dd>${pct(m.precision, 0)} / ${pct(m.recall, 0)}</dd>
      <dt>Trained</dt><dd>${fmtDate(m.trained_at)}</dd></dl>
      <div class="foot">Predicts the chance an order is delivered late. <a href="/model" style="color:#6fdbe8">See data, metrics and limits</a></div>`
    : `<h3>No model yet</h3><p class="small">Run <code>python train_model.py</code> first.</p>`;

  $("#hero-cta").innerHTML = role === "BUYER"
    ? '<a class="btn btn-primary btn-lg" href="/requirement">New requirement</a><a class="btn btn-ghost-dark btn-lg" href="/rfqs">RFQs &amp; quotes</a>'
    : role === "MANUFACTURER"
      ? '<a class="btn btn-primary btn-lg" href="/profile">Edit company profile</a><a class="btn btn-ghost-dark btn-lg" href="/rfqs">Incoming RFQs</a>'
      : '<a class="btn btn-primary btn-lg" href="/login">Sign in or register</a><a class="btn btn-ghost-dark btn-lg" href="/model">How the model works</a>';

  const list = (items, empty, render) => (items.length ? `<ul class="list-plain">${items.map(render).join("")}</ul>` : `<div class="empty small">${empty}</div>`);
  const r = s.recent;
  if (role === "BUYER") {
    $("#recent").innerHTML =
      `<div class="panel"><h2>Recent requirements</h2>${list(r.requirements, 'None yet. <a href="/requirement">Create one</a>.',
        (x) => `<li><span><a href="/matches/${x.id}">${esc(x.product)}</a><br><span class="muted small">${esc(x.process)} · ${esc(x.material)} · ${num(x.quantity)} units</span></span><span class="muted small nowrap">${fmtDate(x.created_at)}</span></li>`)}</div>
       <div class="panel"><h2>Recent matching activity</h2>${list(r.matching, "No matching run yet.",
        (x) => `<li><span><a href="/matches/${x.id}">${esc(x.product)}</a><br><span class="muted small">${x.last_match_count} eligible suppliers ranked</span></span><span class="muted small nowrap">${fmtDateTime(x.last_matched_at)}</span></li>`)}</div>`;
  } else if (role === "MANUFACTURER") {
    $("#recent").innerHTML = `<div class="panel"><h2>Recent RFQs</h2>${list(r.rfqs, "No RFQs received yet.",
      (x) => `<li><span>${esc(x.product)}<br><span class="muted small">${num(x.quantity)} units · ${fmtDate(x.created_at)}</span></span>${badge(x.status)}</li>`)}</div>
      <div class="panel"><h2>Keep your profile current</h2><p class="muted">Order size, lead time and track record feed the ML model. <a href="/profile">Update profile</a></p></div>`;
  } else {
    $("#recent").innerHTML = s.suppliers
      ? `<div class="panel"><h2>Get started</h2><p class="muted">Create a buyer account to describe a part and see suppliers ranked, or a manufacturer account to list your capabilities.</p><a class="btn btn-dark" href="/login">Sign in or register</a></div>
         <div class="panel"><h2>About the ranking</h2><p class="muted">Rankings come from a model trained on public procurement records. Its measured accuracy and limits are on the <a href="/model">ML model</a> page.</p></div>`
      : `<div class="panel empty" style="grid-column:1/-1"><h3>No suppliers have registered yet</h3><p>Manufacturers can <a href="/login">create an account</a> and complete a company profile. Buyers will see them in the directory and in match results.</p></div>`;
  }
}

// ============================================================ 4. auth
async function initAuth() {
  const login = $("#login-form"), reg = $("#register-form");
  $$("[data-tab]").forEach((b) => b.addEventListener("click", () => {
    $$("[data-tab]").forEach((x) => x.classList.toggle("active", x === b));
    login.classList.toggle("hidden", b.dataset.tab !== "login"); reg.classList.toggle("hidden", b.dataset.tab !== "register");
  }));
  $$("[data-demo]").forEach((b) => b.addEventListener("click", () => { login.email.value = b.dataset.demo; login.password.value = "demo1234"; }));
  $$('input[name="role"]', reg).forEach((r) => r.addEventListener("change", () => $("#company-field").classList.toggle("hidden", reg.role.value !== "MANUFACTURER")));

  login.addEventListener("submit", async (e) => {
    e.preventDefault(); clearErrors(login);
    try { await withBusy($("button[type=submit]", login), () => api("/api/auth/login", { method: "POST", body: { email: login.email.value, password: login.password.value } })); location.href = "/"; }
    catch (err) { showErrors(login, err); }
  });
  reg.addEventListener("submit", async (e) => {
    e.preventDefault(); clearErrors(reg);
    const body = { role: reg.role.value, name: reg.name.value, email: reg.email.value, password: reg.password.value, company_name: reg.company_name.value };
    try {
      await withBusy($("button[type=submit]", reg), () => api("/api/auth/register", { method: "POST", body }));
      location.href = body.role === "MANUFACTURER" ? "/profile" : "/requirement";
    } catch (err) { showErrors(reg, err); }
  });
}

// ============================================================ 5. requirement
async function initRequirement() {
  const meta = await api("/api/meta");
  const form = $("#req-form");
  fillSelect(form.process, meta.processes, "Select process"); fillSelect(form.material, meta.materials, "Select material");
  fillSelect(form.delivery_mode, meta.delivery_modes); fillSelect(form.location, meta.cities, "Select city");
  fillSelect(form.category, meta.categories, "Select category");
  form.location.value = "Delhi";
  const tomorrow = new Date(Date.now() + 864e5).toISOString().slice(0, 10);
  form.deadline.min = tomorrow;
  form.deadline.addEventListener("input", () => {
    const days = Math.round((new Date(form.deadline.value) - new Date(new Date().toISOString().slice(0, 10))) / 864e5);
    $("#lead-hint").textContent = form.deadline.value && days > 0 ? `Lead time: ${days} days from today. This is a model input.` : "Pick a future date to see the lead time.";
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault(); clearErrors(form);
    const body = Object.fromEntries(new FormData(form).entries());
    try {
      const { requirement } = await withBusy($("button[type=submit]", form), () => api("/api/requirements", { method: "POST", body }));
      location.href = `/matches/${requirement.id}`;
    } catch (err) { showErrors(form, err); }
  });

  async function loadList() {
    const { requirements } = await api("/api/requirements");
    $("#req-list").innerHTML = requirements.length ? `<div class="table-scroll"><table><thead><tr><th>Component</th><th>Spec</th><th>Needed by</th><th></th></tr></thead><tbody>` +
      requirements.map((r) => `<tr><td><b>${esc(r.product)}</b><br><span class="muted small">${fmtDate(r.created_at)}</span></td>
        <td class="small">${esc(r.process)}<br>${esc(r.material)} · ${num(r.quantity)}</td><td class="small nowrap">${fmtDate(r.deadline)}</td>
        <td class="right nowrap"><a class="btn btn-dark btn-sm" href="/matches/${r.id}">${r.last_matched_at ? "View matches" : "Find"}</a>
        ${r.rfq_count ? "" : `<button class="btn btn-ghost btn-sm" data-del="${r.id}" aria-label="Delete requirement">Delete</button>`}</td></tr>`).join("") + "</tbody></table></div>"
      : '<div class="empty"><h3>No requirements yet</h3><p>Fill in the form to find your first suppliers.</p></div>';
    $$("[data-del]").forEach((b) => b.addEventListener("click", async () => {
      if (!confirm("Delete this requirement and its saved matches?")) return;
      try { await api(`/api/requirements/${b.dataset.del}`, { method: "DELETE" }); toast("Requirement deleted", "success"); loadList(); } catch (err) { toast(err.message, "error"); }
    }));
  }
  await loadList();
}

// ============================================================ 6. matches (ML-ranked suppliers)
async function initMatches() {
  const rid = $("[data-rid]").dataset.rid;
  const st = { data: null, picked: new Set() };

  async function load(rerun = false) {
    $("#match-list").innerHTML = '<div class="panel"><div class="row"><div class="spinner"></div> Running the trained model on eligible suppliers...</div></div>';
    try {
      st.data = rerun ? await api(`/api/requirements/${rid}/match`, { method: "POST" }) : await api(`/api/requirements/${rid}/matches`).catch(async (e) => {
        if (e.status === 404) return api(`/api/requirements/${rid}/match`, { method: "POST" }); throw e; });
    } catch (e) { $("#match-list").innerHTML = `<div class="panel empty"><h3>Could not run matching</h3><p>${esc(e.message)}</p><a class="btn btn-dark" href="/requirement">Back to requirements</a></div>`; return; }
    st.picked.clear(); setup(); render();
  }

  function setup() {
    const { requirement: r, summary: s } = st.data;
    $("#req-chips").innerHTML = [r.product, r.process, r.material, `${num(r.quantity)} units`, r.tolerance_mm ? `±${r.tolerance_mm} mm` : null,
      `Needed by ${fmtDate(r.deadline)}`, `Deliver to ${r.location} by ${r.delivery_mode.toLowerCase()}`].filter(Boolean).map((t) => `<span class="tag">${esc(t)}</span>`).join("");
    const ex = s ? s.excluded : {};
    const exTotal = Object.values(ex).reduce((a, b) => a + b, 0);
    const labels = { process: "lack the process", material: "lack the material", capacity: "capacity too low", minimum_order: "minimum order too high", tolerance: "cannot hold the tolerance" };
    const exText = Object.entries(ex).filter(([, n]) => n).map(([k, n]) => `${n} ${labels[k]}`).join(", ");
    $("#match-summary").innerHTML = `<div class="panel stack"><div class="grid cols-3">
        <div><b style="font-size:1.6rem">${s ? s.suppliers_considered : "-"}</b><div class="muted small">suppliers considered</div></div>
        <div><b style="font-size:1.6rem">${exTotal}</b><div class="muted small">removed by hard filters${exText ? ": " + esc(exText) : ""}</div></div>
        <div><b style="font-size:1.6rem">${st.data.results.length}</b><div class="muted small">ranked by the ${esc(st.data.model.name)} model</div></div></div>
      <div class="notice"><b>How to read the score.</b> "On-time likelihood" is the model's estimate that this supplier delivers this order by the scheduled date (1 minus the predicted late probability, calibrated on validation data). It is learned from procurement data in a different industry and the model's late-order precision is low (see the ML model page), so use it to compare suppliers with each other, not as a guarantee. Ranking uses only this model output. Model ${esc(st.data.model.version)}, run ${fmtDateTime(st.data.matched_at)}.</div></div>`;
    const certs = [...new Set(st.data.results.flatMap((x) => x.manufacturer.certifications))].sort();
    fillSelect($("#f-cert"), certs, "Any");
    $("#toolbar").classList.toggle("hidden", !st.data.results.length);
    $("#rfq-link").href = `/rfqs?rid=${rid}`;
  }

  function visibleResults() {
    let list = [...st.data.results];
    const fit = $("#f-fit").value, dist = parseFloat($("#f-dist").value), cert = $("#f-cert").value;
    if (fit === "Strong") list = list.filter((x) => x.suitability === "Strong");
    if (fit === "Moderate") list = list.filter((x) => x.suitability !== "Weak");
    if (!isNaN(dist)) list = list.filter((x) => x.distance_km !== null && x.distance_km <= dist);
    if (cert) list = list.filter((x) => x.manufacturer.certifications.includes(cert));
    const sorts = { rank: (a, b) => a.rank - b.rank, distance: (a, b) => (a.distance_km ?? 1e9) - (b.distance_km ?? 1e9),
      lead: (a, b) => a.manufacturer.lead_time_days - b.manufacturer.lead_time_days, headroom: (a, b) => b.capacity_headroom - a.capacity_headroom,
      name: (a, b) => a.manufacturer.company_name.localeCompare(b.manufacturer.company_name) };
    return list.sort(sorts[$("#sort").value]);   // display sort only; the rank number comes from the backend
  }

  function meterHtml(r) {
    const bands = st.data.model.risk_bands, scale = bands.weak_above_p_late * 2;
    const at = (p) => Math.min(100, (p / scale) * 100);
    return `<div class="meter ${r.suitability.toLowerCase()}" role="img" aria-label="Predicted late risk ${pct(r.late_probability)}">
      <div class="fill" style="width:${Math.max(3, at(r.late_probability))}%"></div>
      <div class="tick" style="left:${at(bands.moderate_above_p_late)}%"><i>typical</i></div>
      <div class="tick" style="left:${at(bands.weak_above_p_late)}%"><i>high risk</i></div></div>`;
  }

  function factorsHtml(r, scaleMax) {
    return r.factors.map((f) => {
      const e = f.effect_points, w = Math.min(50, (Math.abs(e) / scaleMax) * 50);
      const label = Math.abs(e) < 0.05 ? "no change" : `${e > 0 ? "+" : ""}${e.toFixed(1)} pts`;
      const bar = Math.abs(e) < 0.05 ? "" : `<div class="bar ${e > 0 ? "pos" : "neg"}" style="width:${w}%"></div>`;
      const valPos = e >= 0 ? `left:calc(50% + ${w}% + 6px)` : `right:calc(50% + ${w}% + 6px)`;
      return `<div class="factor"><div><b>${esc(f.factor)}</b></div><div class="diverge">${bar}<span class="val" style="${valPos}">${label}</span></div><div class="detail">${esc(f.detail)}</div></div>`;
    }).join("");
  }

  function render() {
    const list = visibleResults();
    const scaleMax = Math.max(1, ...st.data.results.flatMap((r) => r.factors.map((f) => Math.abs(f.effect_points))));
    $("#shown-count").textContent = `Showing ${list.length} of ${st.data.results.length}`;
    if (!st.data.results.length) {
      const s = st.data.summary;
      $("#match-list").innerHTML = `<div class="panel empty"><h3>No supplier passes the hard filters</h3><p>${s ? s.suppliers_considered : 0} suppliers were checked. Try a different process or material, a smaller quantity, or a looser tolerance.</p><a class="btn btn-dark" href="/requirement">Change requirement</a></div>`; return;
    }
    if (!list.length) { $("#match-list").innerHTML = '<div class="panel empty"><h3>No supplier matches these filters</h3><p>Loosen the filters above.</p></div>'; return; }
    $("#match-list").innerHTML = list.map((r) => {
      const m = r.manufacturer, rfq = r.rfq;
      const open = st.open === m.id;
      return `<article class="match ${r.rank === 1 ? "is-top" : ""} ${open ? "open" : ""}" data-mid="${m.id}">
        <div class="match-main">
          <div class="rank" title="Rank by the ML model">${r.rank}</div>
          <div><h3><a href="/supplier/${m.id}">${esc(m.company_name)}</a> ${m.is_demo ? '<span class="badge b-demo" title="Sample profile, not a real company">Demo</span>' : ""}</h3>
            <div class="muted small">${esc(m.location)}${r.distance_km !== null ? ` · ${num(r.distance_km)} km from delivery city` : ""}</div>
            <div class="facts"><span>Capacity <b>${num(m.capacity)}</b>/mo (${r.capacity_headroom}x)</span><span>Lead time <b>${m.lead_time_days} d</b></span><span>Min order <b>${num(m.minimum_order)}</b></span></div>
            <div class="tags" style="margin-top:8px">${m.certifications.map((c) => `<span class="tag accent">${esc(c)}</span>`).join("")}</div></div>
          <div><div class="ontime"><b>${pct(r.on_time_probability)}</b><span>predicted on-time</span> ${badge(r.suitability + " fit", r.suitability.toLowerCase())}</div>
            ${meterHtml(r)}<div class="meter-cap">Predicted late risk ${pct(r.late_probability)} (lower is better)</div>
            <div class="evidence ${r.evidence.level}">${esc(r.evidence.text)}</div></div>
          <div class="match-side">
            ${rfq ? `<div class="row spread"><span class="small muted">RFQ</span>${badge(rfq.status)}</div><a class="btn btn-ghost btn-sm" href="/rfqs?rid=${rid}">View in RFQs</a>`
              : `<button class="btn btn-primary btn-sm" data-rfq="${m.id}">Send RFQ</button>`}
            <div class="row"><button class="btn btn-ghost btn-sm" data-why="${m.id}">${open ? "Hide" : "Why this rank?"}</button></div>
            <label class="pick"><input type="checkbox" data-pick="${m.id}" ${st.picked.has(m.id) ? "checked" : ""}> Compare</label></div>
        </div>
        <div class="why"><h4>Why the model scored this supplier this way</h4>
          <p class="sub">Each row re-runs the same model with one factor replaced by a typical value from the training data. Green bars show factors that raise this supplier's on-time likelihood versus a typical order, red bars lower it. This describes the model's behaviour, not proven cause and effect.</p>
          ${factorsHtml(r, scaleMax)}</div></article>`;
    }).join("");
    updateCompareBar();
  }

  function updateCompareBar() {
    $("#compare-bar").classList.toggle("hidden", st.picked.size < 1);
    $("#compare-count").textContent = `${st.picked.size} selected (2-4 to compare)`;
    $("#compare-go").disabled = st.picked.size < 2;
  }

  $("#match-list").addEventListener("click", (e) => {
    const why = e.target.closest("[data-why]"), rfq = e.target.closest("[data-rfq]");
    if (why) { const id = +why.dataset.why; st.open = st.open === id ? null : id; render(); }
    if (rfq) openRfqModal(+rfq.dataset.rfq);
  });
  $("#match-list").addEventListener("change", (e) => {
    const p = e.target.closest("[data-pick]"); if (!p) return;
    const id = +p.dataset.pick;
    if (p.checked && st.picked.size >= 4) { p.checked = false; toast("You can compare up to 4 suppliers.", "error"); return; }
    p.checked ? st.picked.add(id) : st.picked.delete(id); updateCompareBar();
  });
  ["#sort", "#f-fit", "#f-dist", "#f-cert"].forEach((s) => $(s).addEventListener("input", render));
  $("#rematch-btn").addEventListener("click", (e) => withBusy(e.currentTarget, () => load(true)));
  $("#compare-clear").addEventListener("click", () => { st.picked.clear(); render(); });
  $("#compare-go").addEventListener("click", openCompare);

  function openRfqModal(mid) {
    const r = st.data.results.find((x) => x.manufacturer.id === mid);
    const modal = openModal(`Send RFQ to ${r.manufacturer.company_name}`,
      `<p class="muted">The supplier receives your requirement (${esc(st.data.requirement.product)}, ${num(st.data.requirement.quantity)} units, needed by ${fmtDate(st.data.requirement.deadline)}) and can reply with a quotation.</p>
       <div class="field"><label for="rfq-msg">Message (optional)</label><textarea id="rfq-msg" maxlength="500" placeholder="Drawings available on request, please include tooling cost."></textarea></div>`,
      { footer: '<button class="btn btn-ghost" data-close>Cancel</button><button class="btn btn-primary" id="rfq-send">Send RFQ</button>' });
    $("[data-close]", modal.el).addEventListener("click", modal.close);
    $("#rfq-send", modal.el).addEventListener("click", (e) => withBusy(e.currentTarget, async () => {
      try {
        const { rfq } = await api("/api/rfqs", { method: "POST", body: { requirement_id: +rid, manufacturer_id: mid, message: $("#rfq-msg", modal.el).value } });
        r.rfq = { id: rfq.id, status: rfq.status }; modal.close(); toast("RFQ sent", "success"); render();
      } catch (err) { toast(err.message, "error"); }
    }));
  }

  function openCompare() {
    const picks = st.data.results.filter((x) => st.picked.has(x.manufacturer.id));
    const best = (fn, dir) => { const vals = picks.map(fn); const t = dir === "max" ? Math.max(...vals) : Math.min(...vals); return picks.map((p) => fn(p) === t); };
    const rows = [
      ["ML rank", (p) => `#${p.rank}`, best((p) => p.rank, "min")],
      ["Predicted on-time likelihood", (p) => pct(p.on_time_probability), best((p) => p.on_time_probability, "max")],
      ["Suitability", (p) => p.suitability],
      ["Evidence", (p) => p.evidence.text],
      ["Location", (p) => `${p.manufacturer.location}${p.distance_km !== null ? ` (${num(p.distance_km)} km)` : ""}`, best((p) => p.distance_km ?? 1e9, "min")],
      ["Monthly capacity", (p) => `${num(p.manufacturer.capacity)} (${p.capacity_headroom}x your quantity)`, best((p) => p.manufacturer.capacity, "max")],
      ["Minimum order", (p) => num(p.manufacturer.minimum_order), best((p) => p.manufacturer.minimum_order, "min")],
      ["Typical lead time", (p) => p.manufacturer.lead_time_days + " days", best((p) => p.manufacturer.lead_time_days, "min")],
      ["Best tolerance", (p) => (p.manufacturer.best_tolerance_mm ? `±${p.manufacturer.best_tolerance_mm} mm` : "-"), best((p) => p.manufacturer.best_tolerance_mm ?? 1e9, "min")],
      ["Delivery terms", (p) => p.manufacturer.incoterm],
      ["Track record", (p) => (p.manufacturer.past_orders ? `${num(p.manufacturer.past_orders)} orders, ${p.manufacturer.past_late_orders} late` : "No history")],
      ["Certifications", (p) => p.manufacturer.certifications.join(", ") || "None"],
      ["Machines", (p) => p.manufacturer.machines.join(", ") || "-"],
    ];
    const head = picks.map((p) => `<th><a href="/supplier/${p.manufacturer.id}">${esc(p.manufacturer.company_name)}</a></th>`).join("");
    const body = rows.map(([label, fn, flags]) => `<tr><td>${label}</td>${picks.map((p, i) => `<td class="${flags && flags[i] && picks.length > 1 ? "best-cell" : ""}">${esc(fn(p))}</td>`).join("")}</tr>`).join("");
    openModal("Compare suppliers", `<div class="table-scroll"><table class="compare-table"><thead><tr><th></th>${head}</tr></thead><tbody>${body}</tbody></table></div><p class="muted small" style="margin-top:12px">Green cells mark the best value in each numeric row. Ranking itself is decided by the ML model, not by this table.</p>`, { wide: true });
  }

  await load();
}

// ============================================================ 7. supplier profile
async function initSupplier() {
  const mid = $("[data-mid]").dataset.mid;
  const { manufacturer: m } = await api(`/api/manufacturers/${mid}`);
  const rate = m.past_orders ? pct(m.past_late_orders / m.past_orders) : null;
  document.title = `${m.company_name} | ForgeMatch`;
  $("#supplier-body").innerHTML = `
    <div class="page-head"><div><h1>${esc(m.company_name)} ${m.is_demo ? '<span class="badge b-demo">Demo</span>' : ""}</h1><p>${esc(m.location)} · ${m.certifications.length ? esc(m.certifications.join(", ")) : "No certifications listed"}</p></div>
      <button class="btn btn-ghost" onclick="history.back()">Back</button></div>
    ${m.is_demo ? '<div class="notice warn" style="margin-bottom:20px"><b>Demo profile.</b> Sample data for demonstrating ForgeMatch. This is not a real company, and its capabilities and credentials are not verified.</div>' : ""}
    <div class="split"><div class="stack">
      <div class="panel"><h2>About</h2><p>${esc(m.about) || '<span class="muted">No company description provided.</span>'}</p></div>
      <div class="panel"><h2>Capabilities</h2><dl class="kv">
        <dt>Processes</dt><dd>${tags(m.processes, "accent")}</dd><dt>Materials</dt><dd>${tags(m.materials)}</dd>
        <dt>Machines</dt><dd>${tags(m.machines)}</dd><dt>Certifications</dt><dd>${tags(m.certifications)}</dd></dl></div></div>
      <div class="stack">
      <div class="panel"><h2>Capacity and terms</h2><dl class="kv">
        <dt>Monthly capacity</dt><dd>${num(m.capacity)} units</dd><dt>Minimum order</dt><dd>${num(m.minimum_order)} units</dd>
        <dt>Typical lead time</dt><dd>${m.lead_time_days} days</dd><dt>Best tolerance</dt><dd>${m.best_tolerance_mm ? "±" + m.best_tolerance_mm + " mm" : "Not stated"}</dd>
        <dt>Delivery terms</dt><dd>${esc(m.incoterm)}</dd></dl></div>
      <div class="panel"><h2>Track record (used by the model)</h2><dl class="kv">
        <dt>Past orders</dt><dd>${num(m.past_orders)}</dd><dt>Delivered late</dt><dd>${m.past_orders ? `${num(m.past_late_orders)} (${rate})` : "-"}</dd>
        <dt>Typical order size</dt><dd>${m.typical_order_qty ? num(m.typical_order_qty) : "-"}</dd><dt>Largest order</dt><dd>${m.largest_order_qty ? num(m.largest_order_qty) : "-"}</dd></dl>
        <p class="muted small" style="margin:12px 0 0">${esc(m.track_record_note || "Self-reported by the supplier and not independently verified.")}</p></div></div></div>`;
}

async function initSuppliers() {
  const [{ manufacturers: all }, meta] = await Promise.all([api("/api/manufacturers"), api("/api/meta")]);
  const certs = [...new Set(all.flatMap((m) => m.certifications))].sort();
  fillSelect($("#d-proc"), meta.processes, "Any process"); fillSelect($("#d-mat"), meta.materials, "Any material");
  fillSelect($("#d-city"), [...new Set(all.map((m) => m.location))].sort(), "Any city"); fillSelect($("#d-cert"), certs, "Any");
  if (!all.some((m) => m.is_demo)) $("#d-demo").closest("label").classList.add("hidden");

  function render() {
    const q = $("#d-q").value.trim().toLowerCase(), proc = $("#d-proc").value, mat = $("#d-mat").value, city = $("#d-city").value, cert = $("#d-cert").value;
    let list = all.filter((m) => (!q || m.company_name.toLowerCase().includes(q)) && (!proc || m.processes.includes(proc)) && (!mat || m.materials.includes(mat))
      && (!city || m.location === city) && (!cert || m.certifications.includes(cert)) && ($("#d-demo").checked || !m.is_demo));
    const sorts = { name: (a, b) => a.company_name.localeCompare(b.company_name), capacity: (a, b) => b.capacity - a.capacity, lead: (a, b) => a.lead_time_days - b.lead_time_days };
    list.sort(sorts[$("#d-sort").value]);
    $("#dir-count").textContent = `${list.length} of ${all.length} suppliers`;
    if (!all.length) { $("#dir-list").innerHTML = '<div class="panel empty" style="grid-column:1/-1"><h3>No suppliers yet</h3><p>Manufacturers appear here once they complete a company profile.</p></div>'; return; }
    if (!list.length) {
      const onlyDemo = !$("#d-demo").checked && all.every((m) => m.is_demo);
      $("#dir-list").innerHTML = onlyDemo
        ? '<div class="panel empty" style="grid-column:1/-1"><h3>No registered suppliers yet</h3><p>Only sample (demo) profiles exist right now, and they are hidden. Tick "Include demo profiles" to see them.</p></div>'
        : '<div class="panel empty" style="grid-column:1/-1"><h3>No supplier matches these filters</h3><p>Try removing a filter.</p></div>';
      return;
    }
    $("#dir-list").innerHTML = list.map((m) => `<article class="dir-card">
      <div><h3><a href="/supplier/${m.id}">${esc(m.company_name)}</a> ${m.is_demo ? '<span class="badge b-demo">Demo</span>' : ""}</h3><div class="muted small">${esc(m.location)}</div></div>
      ${tags(m.processes, "accent")}
      <div class="facts"><span>Capacity <b>${num(m.capacity)}</b>/mo</span><span>Min order <b>${num(m.minimum_order)}</b></span><span>Lead time <b>${m.lead_time_days} d</b></span>${m.best_tolerance_mm ? `<span>Tolerance <b>±${m.best_tolerance_mm} mm</b></span>` : ""}</div>
      <div class="small muted">${m.certifications.length ? esc(m.certifications.join(" · ")) : "No certifications listed"} · ${m.past_orders ? `${num(m.past_orders)} orders on record` : "New supplier, no order history"}</div></article>`).join("");
  }
  ["#d-q", "#d-proc", "#d-mat", "#d-city", "#d-cert", "#d-sort", "#d-demo"].forEach((id) => $(id).addEventListener("input", render));
  render();
}

// ============================================================ 8. manufacturer profile
async function initProfile() {
  const meta = await api("/api/meta");
  const form = $("#profile-form");
  fillSelect(form.location, meta.cities, "Select city"); fillSelect(form.incoterm, meta.incoterms);
  const checks = (el, list) => (el.innerHTML = list.map((o) => `<label class="check"><input type="checkbox" value="${esc(o)}"> ${esc(o)}</label>`).join(""));
  checks($("#processes"), meta.processes); checks($("#materials"), meta.materials);
  const { manufacturer: m } = await api("/api/manufacturers/me");
  $("#view-public").href = `/supplier/${m.id}`;
  for (const k of ["company_name", "location", "about", "capacity", "minimum_order", "lead_time_days", "best_tolerance_mm", "incoterm", "past_orders", "past_late_orders", "typical_order_qty", "largest_order_qty"]) {
    if (form.elements[k] && m[k] !== null && m[k] !== undefined) form.elements[k].value = m[k];
  }
  form.machines.value = m.machines.join(", "); form.certifications.value = m.certifications.join(", ");
  $$("#processes input").forEach((i) => (i.checked = m.processes.includes(i.value)));
  $$("#materials input").forEach((i) => (i.checked = m.materials.includes(i.value)));

  form.addEventListener("submit", async (e) => {
    e.preventDefault(); clearErrors(form);
    const body = Object.fromEntries(["company_name", "location", "about", "capacity", "minimum_order", "lead_time_days", "best_tolerance_mm", "incoterm", "past_orders", "past_late_orders", "typical_order_qty", "largest_order_qty", "machines", "certifications"].map((k) => [k, form.elements[k].value]));
    body.processes = $$("#processes input:checked").map((i) => i.value); body.materials = $$("#materials input:checked").map((i) => i.value);
    try { await withBusy($("button[type=submit]", form), () => api("/api/manufacturers/me", { method: "PUT", body })); toast("Profile saved", "success"); }
    catch (err) { showErrors(form, err); }
  });
}

// ============================================================ 9. RFQs and quotations
async function initRfq() {
  return role === "BUYER" ? buyerRfqs() : manufacturerRfqs();
}

async function buyerRfqs() {
  const { requirements } = await api("/api/requirements");
  $("#rfq-sub").textContent = "Compare the quotations you have received and choose a supplier.";
  if (!requirements.length) { $("#rfq-body").innerHTML = '<div class="panel empty"><h3>No requirements yet</h3><a class="btn btn-dark" href="/requirement">Create a requirement</a></div>'; return; }
  const wanted = new URLSearchParams(location.search).get("rid");
  const st = { rid: requirements.find((r) => String(r.id) === wanted)?.id || requirements[0].id, sort: "price" };
  $("#rfq-controls").innerHTML = `<div class="field"><label for="rq-pick">Requirement</label><select id="rq-pick">${requirements.map((r) => `<option value="${r.id}" ${r.id === st.rid ? "selected" : ""}>${esc(r.product)} (${esc(r.process)}, ${num(r.quantity)})</option>`).join("")}</select></div>
    <div class="field"><label for="rq-sort">Sort quotes by</label><select id="rq-sort"><option value="price">Lowest price</option><option value="delivery">Fastest delivery</option><option value="score">Highest ML on-time score</option></select></div>`;

  async function load() {
    const d = await api(`/api/requirements/${st.rid}/quotes?sort=${st.sort}`);
    const f = d.flags;
    const flagHtml = (i) => [f.cheapest === i.id && "Lowest price", f.fastest === i.id && "Fastest", f.highest_ml_score === i.id && "Best ML score"].filter(Boolean).map((t) => `<span class="flag">${t}</span>`).join("");
    const accepted = d.quotes.some((q) => q.status === "ACCEPTED");
    const quoteRows = d.quotes.map((i) => `<tr>
      <td><a href="/supplier/${i.manufacturer.id}"><b>${esc(i.manufacturer.company_name)}</b></a><div class="muted small">${esc(i.manufacturer.location)}</div><div class="quote-flags">${flagHtml(i)}</div></td>
      <td class="small">${i.ml ? `#${i.ml.rank} · ${pct(i.ml.on_time_probability)} on-time<br>${badge(i.ml.suitability + " fit", i.ml.suitability.toLowerCase())}` : '<span class="muted">Not matched</span>'}</td>
      <td class="num"><b>${inr(i.quote.price)}</b><div class="muted small">${inr(i.quote.price / d.requirement.quantity)} / unit</div></td>
      <td class="num">${i.quote.delivery_days} days</td><td class="num">${num(i.quote.available_capacity)}</td>
      <td class="small">${esc(i.quote.notes) || "-"}</td><td>${badge(i.quote.status)}</td>
      <td class="nowrap">${i.status === "QUOTED" && i.quote.status === "SUBMITTED" ? `<button class="btn btn-good btn-sm" data-accept="${i.quote.id}">Accept</button> <button class="btn btn-danger btn-sm" data-reject="${i.quote.id}">Reject</button>` : badge(i.status)}</td></tr>`).join("");
    $("#rfq-body").innerHTML = `<div class="stack">
      ${accepted ? '<div class="notice"><b>A quotation has been accepted.</b> Other RFQs for this requirement were closed.</div>' : ""}
      <div class="panel flush"><div class="panel-head"><h2>Quotations (${d.quotes.length})</h2><a class="btn btn-ghost btn-sm" href="/matches/${st.rid}">Back to ranked suppliers</a></div>
        ${d.quotes.length ? `<div class="table-scroll"><table><thead><tr><th>Supplier</th><th>ML score</th><th class="num">Total price</th><th class="num">Delivery</th><th class="num">Capacity</th><th>Notes</th><th>Quote</th><th>Decision</th></tr></thead><tbody>${quoteRows}</tbody></table></div>`
          : '<div class="empty"><h3>No quotations yet</h3><p>Send RFQs from the ranked supplier list. Quotes appear here when suppliers reply.</p></div>'}</div>
      ${d.waiting.length ? `<div class="panel flush"><div class="panel-head"><h2>RFQs without a quotation (${d.waiting.length})</h2></div><div class="table-scroll"><table><thead><tr><th>Supplier</th><th>Sent</th><th>Status</th></tr></thead><tbody>${d.waiting.map((i) => `<tr><td>${esc(i.manufacturer.company_name)}</td><td>${fmtDate(i.created_at)}</td><td>${badge(i.status)}</td></tr>`).join("")}</tbody></table></div></div>` : ""}</div>`;
    const decide = (attr, status) => $$(`[${attr}]`).forEach((b) => b.addEventListener("click", async () => {
      if (!confirm(status === "ACCEPTED" ? "Accept this quotation? All other open RFQs for this requirement will be closed." : "Reject this quotation?")) return;
      try { await api(`/api/quotes/${b.getAttribute(attr)}/status`, { method: "PATCH", body: { status } }); toast(`Quotation ${status.toLowerCase()}`, "success"); load(); } catch (e) { toast(e.message, "error"); }
    }));
    decide("data-accept", "ACCEPTED"); decide("data-reject", "REJECTED");
  }
  $("#rq-pick").addEventListener("change", (e) => { st.rid = +e.target.value; load(); });
  $("#rq-sort").addEventListener("change", (e) => { st.sort = e.target.value; load(); });
  await load();
}

async function manufacturerRfqs() {
  $("#rfq-title").textContent = "Incoming RFQs";
  $("#rfq-sub").textContent = "Review buyer requirements and send your quotation.";
  async function load() {
    const { rfqs } = await api("/api/rfqs");
    if (!rfqs.length) { $("#rfq-body").innerHTML = '<div class="panel empty"><h3>No RFQs yet</h3><p>Complete your company profile so buyers can find you in match results.</p><a class="btn btn-dark" href="/profile">Company profile</a></div>'; return; }
    $("#rfq-body").innerHTML = rfqs.map((r) => {
      const q = r.quote, rq = r.requirement;
      return `<div class="rfq-card"><div class="row spread"><div><h3 style="margin:0">${esc(rq.product)}</h3><div class="muted small">From ${esc(r.buyer)} · received ${fmtDate(r.created_at)}</div></div>${badge(r.status)}</div>
        <dl class="kv" style="margin:14px 0"><dt>Specification</dt><dd>${esc(rq.process)} · ${esc(rq.material)} · ${num(rq.quantity)} units${rq.tolerance_mm ? ` · ±${rq.tolerance_mm} mm` : ""}</dd>
        <dt>Needed by</dt><dd>${fmtDate(rq.deadline)} · deliver to ${esc(rq.location)} by ${esc(rq.delivery_mode.toLowerCase())}</dd>
        ${r.message ? `<dt>Buyer message</dt><dd>${esc(r.message)}</dd>` : ""}${rq.notes ? `<dt>Requirement notes</dt><dd>${esc(rq.notes)}</dd>` : ""}</dl>
        ${r.status === "SENT" ? `<form class="form-grid" data-quote-form="${r.id}" novalidate>
            <div class="field"><label>Total price (₹)</label><input name="price" type="number" min="1" step="any"><div class="field-error"></div></div>
            <div class="field"><label>Delivery time (days)</label><input name="delivery_days" type="number" min="1"><div class="field-error"></div></div>
            <div class="field"><label>Available capacity (units)</label><input name="available_capacity" type="number" min="0"><div class="field-error"></div></div>
            <div class="field"><label>Notes</label><input name="notes" maxlength="500"><div class="field-error"></div></div>
            <div class="form-error hidden full"></div><div><button class="btn btn-primary" type="submit">Submit quotation</button></div></form>`
          : q ? `<div class="notice"><b>Your quotation:</b> ${inr(q.price)} · ${q.delivery_days} days · capacity ${num(q.available_capacity)} ${badge(q.status)}</div>
              ${q.status === "SUBMITTED" && r.status === "QUOTED" ? `<div style="margin-top:10px"><button class="btn btn-ghost btn-sm" data-withdraw="${q.id}">Withdraw quotation</button></div>` : ""}` : ""}</div>`;
    }).join("");
    $$("[data-quote-form]").forEach((f) => f.addEventListener("submit", async (e) => {
      e.preventDefault(); clearErrors(f);
      try { await withBusy($("button", f), () => api(`/api/rfqs/${f.dataset.quoteForm}/quotes`, { method: "POST", body: Object.fromEntries(new FormData(f).entries()) })); toast("Quotation submitted", "success"); load(); }
      catch (err) { showErrors(f, err); }
    }));
    $$("[data-withdraw]").forEach((b) => b.addEventListener("click", async () => {
      if (!confirm("Withdraw this quotation? You can submit a new one afterwards.")) return;
      try { await api(`/api/quotes/${b.dataset.withdraw}/status`, { method: "PATCH", body: { status: "WITHDRAWN" } }); toast("Quotation withdrawn", "success"); load(); } catch (e) { toast(e.message, "error"); }
    }));
  }
  await load();
}

// ============================================================ 10. ML model page (all numbers come from outputs/*.json)
const FEATURE_INFO = {
  log_lead_ratio: ["Deadline vs typical lead time", "ln(days until you need it ÷ supplier's typical lead time). Below 0 means a tighter deadline than usual."],
  log_qty_vs_typical: ["Quantity vs typical order", "ln(your quantity ÷ the supplier's usual order size)."],
  log_qty_vs_largest: ["Quantity vs largest order", "ln(your quantity ÷ the largest order the supplier has delivered). Above 0 means bigger than anything done before."],
  supplier_log_past_orders: ["Supplier experience", "ln(1 + number of orders the supplier delivered before this one)."],
  supplier_late_rate: ["Supplier late rate", "Share of the supplier's earlier orders that were late, smoothed toward the average so small histories are not extreme."],
  shipment_mode: ["Transport mode", "Air, Truck (road), Ocean (sea) or Unknown."],
  incoterm: ["Delivery terms", "Incoterm of the order: EXW, FCA, CIP, DDP or Other."],
};

async function initModel() {
  const root = $("#model-root");
  let m;
  try { m = await api("/api/model"); } catch (e) { root.innerHTML = `<div class="panel empty"><h3>No trained model found</h3><p>${esc(e.message)}</p></div>`; return; }
  const d = m.dataset, sp = m.split, t = m.test_metrics_best, names = Object.keys(m.models), best = m.best_model, f3 = (x) => x.toFixed(3);
  const ci = (a, f = f3) => (a ? `${f(a[0])} to ${f(a[1])}` : "n/a");
  const op = m.operating_points, pt = m.precision_target, ss = m.score_shift, bf = m.before, pc = m.precision_ceiling;
  const lateShare = d.class_distribution.late / (d.class_distribution.late + d.class_distribution.on_time);
  const cmText = (c) => `TN ${c[0][0]} · FP ${c[0][1]} · FN ${c[1][0]} · TP ${c[1][1]}`;
  const delta = (a, b, higherBetter = true) => { const x = b - a; const good = higherBetter ? x > 0 : x < 0; return `<span class="${Math.abs(x) < 0.0005 ? "" : good ? "delta-up" : "delta-down"}">${x >= 0 ? "+" : ""}${x.toFixed(3)}</span>`; };
  const opRows = Object.entries(op).map(([k, o]) => { const x = o.test, label = { f1_optimal: "F1-optimal threshold", high_precision: "Highest-precision threshold (validation)", alert_top_5pct: "Alert budget: riskiest 5% of orders" }[k] || k;
    return `<tr><td><b>${label}</b><div class="muted small">${esc(o.rule)}</div></td><td class="num">${x.threshold.toFixed(3)}</td>
      <td class="num">${o.validation_precision !== undefined ? `${pct(o.validation_precision, 0)} (${o.validation_flagged} flagged)` : "-"}</td>
      <td class="num">${x.flagged_as_late}</td><td class="num"><b>${x.flagged_as_late ? pct(x.precision, 1) : "undefined"}</b><div class="muted small">95% CI ${x.precision_95ci ? pct(x.precision_95ci[0], 0) + " to " + pct(x.precision_95ci[1], 0) : "n/a"}</div></td>
      <td class="num">${pct(x.recall, 1)}</td><td class="num">${f3(x.f1)}</td><td class="num">${pct(x.accuracy, 1)}</td><td class="small nowrap">${cmText(x.confusion_matrix)}</td></tr>`; }).join("");

  root.innerHTML = `
    <div class="page-head"><div><h1>ML model: how supplier ranking works</h1><p>${esc(m.task)}</p></div><span class="muted small">Trained ${fmtDateTime(m.trained_at)} · version ${esc(m.model_version)}</span></div>
    <div class="tiles five">
      <div class="tile"><b>${esc(best)}</b><span>Selected model (calibrated: ${esc(m.calibration.method)})</span></div>
      <div class="tile"><b>${pct(t.precision, 1)}</b><span>Late-order precision, test (95% CI ${ci(op.f1_optimal.test.precision_95ci, (x) => pct(x, 0))})</span></div>
      <div class="tile"><b>${pct(t.recall, 1)}</b><span>Late-order recall, test</span></div>
      <div class="tile"><b>${f3(t.roc_auc)}</b><span>ROC-AUC, test (95% CI ${ci(t.roc_auc_95ci)})</span></div>
      <div class="tile"><b>${f3(t.pr_auc)}</b><span>PR-AUC, test vs ${f3(m.baselines["Always predict on-time (prevalence)"].pr_auc)} for guessing</span></div></div>

    <div class="panel"><h2>Precision target: 80% for late deliveries was not reached</h2>
      <p><b>Precision</b> here means: of the orders the model flags as <i>late</i>, the share that really were late. It is not accuracy. Accuracy is ${pct(t.accuracy, 1)} mainly because ${pct(1 - m.ranking_evaluation.base_late_rate, 0)} of test orders are on time.</p>
      <div class="notice warn"><b>Result.</b> On validation data the best precision with real support (at least ${pt.min_flagged_orders} flagged orders) was <b>${pct(pt.validation_max_precision, 0)}</b> (${pt.validation_max_precision_flagged} orders flagged). On the untouched test set the best usable operating point reached <b>${pct(Math.max(...Object.values(op).filter((o) => o.test.flagged_as_late >= pt.min_flagged_orders).map((o) => o.test.precision)), 0)}</b>. The 80% target was <b>not met</b>, and I did not alter the test data or the evaluation to appear to meet it.</div>
      <div class="table-scroll" style="margin-top:14px"><table><thead><tr><th>Operating point</th><th class="num">Threshold</th><th class="num">Validation precision</th><th class="num">Test orders flagged</th><th class="num">Test precision</th><th class="num">Test recall</th><th class="num">F1</th><th class="num">Accuracy</th><th>Confusion matrix (test)</th></tr></thead><tbody>${opRows}</tbody></table></div>
      <p class="muted small" style="margin:12px 0 0">Thresholds were chosen only on out-of-fold validation predictions. The test set has ${sp.test_late} late orders, so intervals are wide. The highest-precision threshold flags ${op.high_precision.test.flagged_as_late} test orders: the model's most confident validation predictions (up to ${pct(ss.validation_max_p_late, 0)} late probability) did not recur in the test period, where its maximum was ${pct(ss.test_max_p_late, 0)}.</p></div>

    ${pc ? `<div class="panel"><h2>Why this dataset cannot reach 80%</h2>
      <p class="muted">Reproducible with <code>analysis_precision_ceiling.py</code> (development data only; out-of-fold predictions). "Precision of the k riskiest" is the share of the k highest-ranked orders that were truly late.</p>
      <div class="table-scroll"><table><thead><tr><th>Experiment</th><th class="num">Top 25</th><th class="num">Top 50</th><th class="num">Top 100</th><th class="num">PR-AUC</th></tr></thead><tbody>
      ${Object.entries(pc.A_deployable_features).map(([n, r]) => `<tr><td>${esc(n)} <span class="muted small">(7 deployable features)</span></td><td class="num">${pct(r.precision_top_25, 0)}</td><td class="num">${pct(r.precision_top_50, 0)}</td><td class="num">${pct(r.precision_top_100, 0)}</td><td class="num">${f3(r.pr_auc)}</td></tr>`).join("")}
      ${Object.entries(pc.B_extra_information).filter(([k]) => !k.startsWith("7 ")).map(([k, v]) => { const r = v["Random Forest"]; return `<tr><td>Random Forest ${esc(k)}</td><td class="num">${pct(r.precision_top_25, 0)}</td><td class="num">${pct(r.precision_top_50, 0)}</td><td class="num">${pct(r.precision_top_100, 0)}</td><td class="num">${f3(r.pr_auc)}</td></tr>`; }).join("")}
      ${Object.entries(pc.C_stricter_late_definitions).filter(([k]) => !k.includes("current")).map(([k, r]) => `<tr><td>Random Forest, target = ${esc(k)} (${num(r.positives)} positives)</td><td class="num">${pct(r.precision_top_25, 0)}</td><td class="num">${pct(r.precision_top_50, 0)}</td><td class="num">${pct(r.precision_top_100, 0)}</td><td class="num">${f3(r.pr_auc)}</td></tr>`).join("")}</tbody></table></div>
      <ul style="margin:14px 0 0">
        <li><b>Late orders are shipment-level events.</b> ${num(pc.D_po_clustering.late_orders_in_multi_line_purchase_orders)} of ${num(pc.D_po_clustering.late_orders)} late orders sit on purchase orders with several lines, which are delayed together. Nothing known when ordering predicts which shipments slip.</li>
        <li><b>Five algorithm families, tuned, plateau at the same level.</b> No algorithm reaches 80% on any support-controlled measure.</li>
        <li><b>More information helps only a little.</b> Even features ForgeMatch cannot supply (PO line count, order value, country, product group) lift the top-50 precision to about ${pct(Math.max(...Object.entries(pc.B_extra_information).filter(([k]) => !k.startsWith("7 ")).flatMap(([, v]) => Object.values(v).map((r) => r.precision_top_50))), 0)}.</li>
        <li><b>Stricter definitions of "late" are harder, not easier.</b> Rarer events give the model even less to learn from.</li>
        <li><b>What would be needed:</b> real manufacturing purchase-order histories with promised and actual delivery dates (thousands of late events), ideally with supplier-reported capacity load, material availability and shipment-level information.</li></ul></div>` : ""}

    ${bf ? `<div class="panel"><h2>Before and after</h2><p class="muted">Same chronological test set (${sp.test_rows} orders, ${sp.test_late} late). "Before" is the saved result of the first version of this project.</p>
      <div class="grid cols-2"><div class="table-scroll"><table><thead><tr><th></th><th class="num">Before (v1)</th><th class="num">After: F1 threshold</th><th class="num">Change</th><th class="num">After: top 5% alerts</th></tr></thead><tbody>
      ${[["Precision (late)", "precision"], ["Recall (late)", "recall"], ["F1", "f1"], ["Accuracy", "accuracy"], ["ROC-AUC", "roc_auc"], ["PR-AUC", "pr_auc"]].map(([l, k]) => `<tr><td>${l}</td><td class="num">${f3(bf[k])}</td><td class="num">${f3(op.f1_optimal.test[k])}</td><td class="num">${delta(bf[k], op.f1_optimal.test[k])}</td><td class="num">${f3(op.alert_top_5pct.test[k])}</td></tr>`).join("")}
      <tr><td>Brier score (lower is better)</td><td class="num">${bf.brier.toFixed(4)}</td><td class="num">${op.f1_optimal.test.brier.toFixed(4)}</td><td class="num">${delta(bf.brier, op.f1_optimal.test.brier, false)}</td><td class="num">${op.alert_top_5pct.test.brier.toFixed(4)}</td></tr>
      <tr><td>Orders flagged</td><td class="num">${bf.flagged_as_late}</td><td class="num">${op.f1_optimal.test.flagged_as_late}</td><td></td><td class="num">${op.alert_top_5pct.test.flagged_as_late}</td></tr></tbody></table></div>
      <figure class="figure" style="margin:0"><img src="/outputs/before_after.png" alt="Before and after comparison"></figure></div>
      <p class="muted small" style="margin:12px 0 0">Changes are small relative to the uncertainty: the 95% interval for precision is ${ci(op.f1_optimal.test.precision_95ci, (x) => pct(x, 0))}, which includes the old value. The version-2 changes (class-imbalance options, 5 algorithm families, validation-based calibration and thresholds) therefore did <b>not</b> produce a statistically meaningful improvement. Calibration was needed because the class-weighted forest's raw probabilities are too high; after calibration the test Brier score is about the same as version 1.</p></div>` : ""}

    <div class="grid cols-2">
      <div class="panel"><h2>Dataset</h2><dl class="kv" style="grid-template-columns:140px 1fr">
        <dt>Name</dt><dd>${esc(d.name)}</dd><dt>Source</dt><dd><a href="${esc(d.portal_page)}" target="_blank" rel="noopener">USAID data portal</a> · <a href="${esc(d.source_url)}" target="_blank" rel="noopener">CSV download</a></dd>
        <dt>Copy in project</dt><dd class="small">data/scms_delivery_history.csv (md5 ${esc(d.md5)})</dd>
        <dt>Raw rows</dt><dd>${num(d.raw_rows)} orders, ${d.raw_columns} columns, ${d.exact_duplicate_rows} exact duplicates</dd>
        <dt>Removed</dt><dd class="small">${num(d.rows_from_rdc_warehouse_removed)} warehouse shipments (no supplier choice) · ${num(d.rows_without_po_date_removed)} without PO date · ${num(d.rows_with_nonpositive_lead_removed)} with impossible lead time</dd>
        <dt>Modelling rows</dt><dd>${num(d.modelling_rows)} orders from ${d.vendors_in_modelling_rows} suppliers</dd>
        <dt>Target</dt><dd><b>late</b> = delivered after the scheduled date (1), else 0. Late ${num(d.class_distribution.late)} (${pct(lateShare)}) · On time ${num(d.class_distribution.on_time)}</dd>
        <dt>Missing values</dt><dd class="small">Shipment mode missing in ${d.missing_shipment_mode} rows → "Unknown". Supplier history missing for ${d.rows_with_no_prior_supplier_history} first-time orders → median plus a "was missing" flag.</dd></dl></div>
      <div class="panel"><h2>Train / validation / test</h2><dl class="kv" style="grid-template-columns:140px 1fr">
        <dt>Method</dt><dd>${esc(sp.method)}</dd>
        <dt>Development</dt><dd>${num(sp.development_rows)} orders (${sp.development_late} late), ${fmtDate(sp.development_period[0])} to ${fmtDate(sp.development_period[1])}</dd>
        <dt>Validation</dt><dd>${m.cv_folds.length}-fold expanding-window time-series cross-validation inside the development set. Out-of-fold predictions choose calibration and thresholds.</dd>
        <dt>Test set</dt><dd>${num(sp.test_rows)} newest orders (${sp.test_late} late), ${fmtDate(sp.test_period[0])} to ${fmtDate(sp.test_period[1])}. Evaluated once, after every choice was fixed.</dd>
        <dt>No leakage</dt><dd class="small">A supplier's history for an order uses only orders already <i>delivered</i> before that order's PO date. No date or year is a feature.</dd></dl></div></div>

    <div class="grid cols-2">
      <div class="panel"><h2>Features (${m.features.length} inputs)</h2><div class="table-scroll"><table><thead><tr><th>Feature</th><th>Meaning</th></tr></thead><tbody>
        ${m.features.map((f) => `<tr><td><b>${esc(FEATURE_INFO[f]?.[0] || f)}</b><br><code>${esc(f)}</code></td><td class="small">${esc(FEATURE_INFO[f]?.[1] || "")}</td></tr>`).join("")}</tbody></table></div>
        <p class="muted small" style="margin:12px 0 0">Only inputs that ForgeMatch can compute for a real requirement and supplier profile, in the same way as in training.</p></div>
      <div class="panel"><h2>Feature ablation (paired across folds)</h2><div class="table-scroll"><table><thead><tr><th>Feature set</th><th class="num">CV PR-AUC</th><th class="num">vs full set</th></tr></thead><tbody>
        ${m.feature_ablation.map((a) => `<tr><td class="small">${esc(a.feature_set)}</td><td class="num">${f3(a.cv_pr_auc)}</td><td class="num small">${a.paired_diff_mean === undefined ? "-" : `${a.paired_diff_mean >= 0 ? "+" : ""}${a.paired_diff_mean.toFixed(3)} ± ${a.paired_diff_se.toFixed(3)} (${a.folds_better_than_full}/${m.cv_folds.length} folds better)`}</td></tr>`).join("")}</tbody></table></div>
        <p class="muted small" style="margin:12px 0 0">A feature group would be removed only if dropping it helped by more than two standard errors in most folds. None did, so all 7 are kept. Track record and order size clearly help; the "recent lateness" candidate was worse in every fold and was not adopted.</p></div></div>

    <div class="panel"><h2>Model comparison</h2>
      <p class="muted">Each algorithm was tuned over a small grid (including class-imbalance options) with time-series cross-validation on development data. Selection rule: ${esc(m.selection_rule)}. Test scores use raw model output, are shown for transparency and were <b>not</b> used to choose.${m.algorithms_not_run?.length ? ` Not run (library missing): ${esc(m.algorithms_not_run.join(", "))}.` : ""}</p>
      <div class="stack"><div class="chart-box"><canvas id="ch-compare"></canvas></div>
      <div class="table-scroll"><table><thead><tr><th>Model</th><th class="num">Grid tried</th><th class="num">CV PR-AUC</th><th class="num">CV ROC-AUC</th><th class="num">Test PR-AUC</th><th class="num">Test ROC-AUC</th></tr></thead><tbody>
        ${names.map((n) => { const r = m.models[n]; return `<tr><td><b>${esc(n)}</b> ${n === best ? badge("selected", "strong") : ""}<br><span class="muted small">${esc(JSON.stringify(r.best_params))}</span></td><td class="num">${r.combinations_tried}</td><td class="num">${f3(r.cv_pr_auc)} ± ${f3(r.cv_pr_auc_std)}</td><td class="num">${f3(r.cv_roc_auc)}</td><td class="num">${f3(r.test.pr_auc)}</td><td class="num">${f3(r.test.roc_auc)}</td></tr>`; }).join("")}
        ${Object.entries(m.baselines).map(([n, r]) => `<tr><td class="muted">Baseline: ${esc(n)}</td><td></td><td></td><td></td><td class="num muted">${f3(r.pr_auc)}</td><td class="num muted">${f3(r.roc_auc)}</td></tr>`).join("")}</tbody></table></div></div>
      <div class="notice warn" style="margin-top:14px">The cross-validation scores of several models are within one standard deviation of each other, so the choice between them is not statistically clear-cut. ${esc(best)} was chosen because the rule was fixed in advance.</div></div>

    <div class="grid cols-2">
      <div class="panel"><h2>Probability calibration</h2><p class="muted small">Class weighting makes the selected model's raw probabilities too high. A <b>${esc(m.calibration.method)}</b> calibrator was chosen on validation predictions by Brier score: ${Object.entries(m.calibration.validation_brier_by_method).map(([k, v]) => `${esc(k)} ${v.toFixed(4)}`).join(" · ")}. Test Brier score: ${t.brier.toFixed(4)}.</p><div class="chart-box"><canvas id="ch-cal"></canvas></div></div>
      <div class="panel"><h2>Feature importance</h2><p class="muted small">Permutation importance on the test set: drop in PR-AUC when one feature is shuffled (30 repeats).</p><div class="chart-box"><canvas id="ch-imp"></canvas></div></div></div>

    <div class="grid cols-2">
      <div class="panel"><h2>Confusion matrices (test)</h2><figure class="figure" style="margin:0"><img src="/outputs/confusion_matrix.png" alt="Confusion matrices"></figure></div>
      <div class="panel"><h2>Threshold selection (validation)</h2><figure class="figure" style="margin:0"><img src="/outputs/threshold_selection.png" alt="Precision and recall versus threshold on validation data"></figure></div></div>
    <div class="grid cols-2">
      <div class="panel"><h2>Precision-recall and ROC curves (test)</h2><figure class="figure" style="margin:0"><img src="/outputs/pr_roc_curves.png" alt="Precision-recall and ROC curves"></figure></div>
      <div class="panel"><h2>Late rate by transport mode</h2><div class="chart-box"><canvas id="ch-mode"></canvas></div></div></div>

    <div class="panel"><h2>From a requirement to a ranking</h2>
      <div class="pipeline"><span class="step">Buyer requirement</span><span class="arrow">→</span><span class="step">Hard filters (process, material, capacity, minimum order, tolerance)</span><span class="arrow">→</span>
      <span class="step ml">${esc(best)} predicts P(late), calibrated</span><span class="arrow">→</span><span class="step">Rank by on-time likelihood</span><span class="arrow">→</span><span class="step">What-if explanation</span></div>
      <p class="muted" style="margin:14px 0 0">The model is trained once offline and loaded by the server. There is no hand-written weighted score. "Why this rank?" re-runs the same saved model with one group of inputs replaced by typical training values and shows the change in on-time likelihood: a statement about the model, not a proven cause.</p></div>

    <div class="panel limits"><h2>What the model can and cannot support</h2><ul>
      <li><b>Different industry.</b> Trained on USAID health-commodity procurement (medicines and test kits), not CNC or moulding orders. It has not been validated on manufacturing outcomes. Process, material, capacity and tolerance fit are filters, not learned.</li>
      <li><b>Supported:</b> relative comparison of suppliers by general delivery-risk factors: order size against what the supplier has handled, track record, deadline against typical lead time, transport mode and delivery terms. The ranking check on test data: the riskiest 5% of orders were late ${pct(m.ranking_evaluation.precision_in_top_5pct_riskiest, 0)} of the time versus ${pct(m.ranking_evaluation.base_late_rate, 1)} overall.</li>
      <li><b>Not supported:</b> confident individual predictions that a specific order will be late (precision ${pct(t.precision, 0)}), or absolute on-time guarantees.</li>
      <li><b>New suppliers.</b> In the training data, suppliers with little history were rarely late, so the model does not penalise them; the results screen shows an evidence warning instead.</li>
      <li><b>Time shift.</b> The test period had a lower late rate (${pct(ss.test_late_rate, 1)}) than validation (${pct(ss.validation_late_rate, 1)}); performance on future data may differ.</li>
      <li><b>Few late orders.</b> ${d.class_distribution.late} late orders in total and ${sp.test_late} in the test set mean wide uncertainty.</li></ul></div>`;

  const C = { navy: "#0a1522", teal: "#14b1c2", orange: "#e8743b", grey: "#9aa7b8" };
  const base = { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "bottom" } } };
  new Chart($("#ch-compare"), { type: "bar", data: { labels: names, datasets: [
    { label: "Cross-validation PR-AUC", data: names.map((n) => m.models[n].cv_pr_auc), backgroundColor: C.navy },
    { label: "Test PR-AUC", data: names.map((n) => m.models[n].test.pr_auc), backgroundColor: C.teal }] },
    options: { ...base, scales: { y: { beginAtZero: true, title: { display: true, text: "PR-AUC (late deliveries)" } } } } });
  const imp = m.permutation_importance;
  new Chart($("#ch-imp"), { type: "bar", data: { labels: imp.map((i) => FEATURE_INFO[i.feature]?.[0] || i.feature), datasets: [{ label: "PR-AUC drop", data: imp.map((i) => i.mean), backgroundColor: C.teal }] },
    options: { ...base, indexAxis: "y", plugins: { legend: { display: false } } } });
  const cal = m.calibration_by_quintile, raw = m.calibration_by_quintile_raw;
  new Chart($("#ch-cal"), { type: "bar", data: { labels: cal.map((c) => `Q${c.quintile} (${c.orders})`), datasets: [
    { label: "Raw model output", data: raw.map((c) => c.mean_predicted_late * 100), backgroundColor: C.grey },
    { label: "Calibrated prediction", data: cal.map((c) => c.mean_predicted_late * 100), backgroundColor: C.navy },
    { label: "Actual late rate", data: cal.map((c) => c.actual_late_rate * 100), backgroundColor: C.orange }] },
    options: { ...base, scales: { y: { beginAtZero: true, title: { display: true, text: "% late (test quintiles, safest to riskiest)" } } } } });
  const modes = Object.entries(m.eda.by_shipment_mode);
  new Chart($("#ch-mode"), { type: "bar", data: { labels: modes.map(([k, v]) => `${k} (${v.orders})`), datasets: [{ label: "% of orders late", data: modes.map(([, v]) => v.late_rate * 100), backgroundColor: C.teal }] },
    options: { ...base, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, title: { display: true, text: "% late" } } } } });
}
