// VoxWarden dashboard. All text is rendered with textContent (never innerHTML) so that
// transcript content can never inject markup or script.
"use strict";

const $ = (s) => document.querySelector(s);
const PAGE = 50;
const state = { offset: 0, roffset: 0, policies: [] };

function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (k === "onclick") n.addEventListener("click", v);
    else if (k === "style") Object.assign(n.style, v); // CSSOM: allowed under the strict CSP (style attrs are not)
    else n.setAttribute(k, v);
  }
  for (const k of kids.flat()) {
    if (k === null || k === undefined || k === false) continue;
    n.appendChild(typeof k === "string" || typeof k === "number" ? document.createTextNode(String(k)) : k);
  }
  return n;
}
const clear = (n) => { while (n.firstChild) n.removeChild(n.firstChild); return n; };
const chip = (v, cls) => el("span", { class: `chip ${cls || v}` }, v);
const fmt = (x, d = 3) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));
const pct = (a, b) => (b ? ((100 * a) / b).toFixed(1) + "%" : "–");
const ts = (t) => (t ? new Date(t * 1000).toISOString().replace("T", " ").slice(0, 19) + "Z" : "–");

async function api(path) {
  const r = await fetch(path, { headers: { Accept: "application/json" } });
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

// ------------------------------------------------------------------ tabs
document.querySelectorAll(".tabs button").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + b.dataset.tab));
    if (b.dataset.tab === "calls") loadCalls();
    if (b.dataset.tab === "review") loadReview();
    if (b.dataset.tab === "policies") loadPolicies();
    if (b.dataset.tab === "system") loadSystem();
  })
);
function showTab(name) { document.querySelector(`.tabs button[data-tab="${name}"]`).click(); }

// ------------------------------------------------------------------ overview
async function loadOverview() {
  const d = await api("/api/summary");
  const s = d.summary || {};
  const v = s.verdicts || {};
  const total = d.n_reports;
  const perf = s.performance || {};
  const st = s.stats || {};
  const incomplete = (await api("/api/calls?flag=INCOMPLETE&limit=1")).total;
  clear($("#runinfo")).append(
    el("div", {}, `config ${s.config_hash || "–"} · model ${s.model_hash || "–"}`),
    el("div", {}, "audit chain ", d.audit && d.audit.ok ? el("span", { class: "ok" }, "verified") : el("span", { class: "bad" }, "FAILED"),
      ` · ${d.audit ? d.audit.records : 0} records`)
  );
  const kpis = [
    ["Calls audited", total.toLocaleString(), `${(perf.events || 0).toLocaleString()} events`],
    ["Violation", pct(v.VIOLATION || 0, total), `${(v.VIOLATION || 0).toLocaleString()} calls`],
    ["Needs review", pct(v.REVIEW || 0, total), `${(v.REVIEW || 0).toLocaleString()} calls`],
    ["Pass", pct(v.PASS || 0, total), `${(v.PASS || 0).toLocaleString()} calls`],
    ["Incomplete streams", incomplete.toLocaleString(), `${st.duplicates || 0} duplicates dropped`],
    ["Throughput", `${Math.round(perf.throughput_events_per_s || 0).toLocaleString()}/s`, `events · ${perf.wall_s || "–"}s wall`],
    ["Ingest latency p99", `${fmt(perf.ingest_latency_us && perf.ingest_latency_us.p99, 0)} µs`,
      `p50 ${fmt(perf.ingest_latency_us && perf.ingest_latency_us.p50, 0)} µs`],
  ];
  clear($("#kpis")).append(...kpis.map(([l, val, sub]) => el("div", { class: "kpi" }, el("div", { class: "l" }, l), el("div", { class: "v" }, val), el("div", { class: "s" }, sub))));

  const pols = await api("/api/policies");
  state.policies = pols;
  const max = Math.max(1, ...pols.map((p) => p.violations + p.reviews));
  clear($("#policybars")).append(...pols.map((p) =>
    el("div", { class: "row", title: `${p.policy_id} ${p.title}` },
      el("div", { class: "name" }, el("span", { class: "pol" }, p.policy_id), p.title),
      el("div", { class: "track", onclick: () => { $("#f-policy").value = p.policy_id; showTab("calls"); } },
        el("div", { class: "v", style: { width: `${(100 * p.violations) / max}%` } }),
        el("div", { class: "r", style: { width: `${(100 * p.reviews) / max}%` } })),
      el("div", { class: "n" }, `${p.violations} / ${p.reviews}`))));
  const sel = $("#f-policy");
  if (sel.options.length === 1) pols.forEach((p) => sel.append(el("option", { value: p.policy_id }, `${p.policy_id} · ${p.title}`)));

  clear($("#alerts")).append(...(d.recent_alerts || []).map((a) =>
    el("li", { onclick: () => { showTab("calls"); openCall(a.call_id, "#detail"); } },
      chip(a.severity), " ", el("span", { class: "pol" }, a.policy_id), a.message, " · ",
      el("span", { class: "mono" }, a.call_id), " seq ", String(a.seq))));
  if (!(d.recent_alerts || []).length) $("#alerts").append(el("li", {}, "No mid-call alerts."));
}

// ------------------------------------------------------------------ calls list
function callRow(r, target) {
  const tr = el("tr", { onclick: () => { document.querySelectorAll("tr.sel").forEach((x) => x.classList.remove("sel")); tr.classList.add("sel"); openCall(r.call_id, target); } },
    el("td", { class: "mono" }, r.call_id, el("div", { class: "pol" }, `${r.customer_id} · ${ts(r.start_ts)}`)),
    el("td", {}, chip(r.verdict), r.version > 1 ? el("div", { class: "pol" }, `v${r.version}`) : null),
    el("td", {}, fmt(r.risk_score, 2)),
    el("td", {}, ...r.policies.map((p) => el("span", { class: "pol" }, p))),
    el("td", {}, ...r.flags.map((f) => chip(f, "flag"))));
  return tr;
}

async function loadCalls() {
  const q = new URLSearchParams({ q: $("#f-q").value, verdict: $("#f-verdict").value, policy: $("#f-policy").value,
    flag: $("#f-flag").value, sort: $("#f-sort").value, offset: state.offset, limit: PAGE });
  const d = await api("/api/calls?" + q);
  clear($("#calls-body")).append(...d.rows.map((r) => callRow(r, "#detail")));
  $("#pageinfo").textContent = d.total ? `${state.offset + 1}–${Math.min(state.offset + PAGE, d.total)} of ${d.total.toLocaleString()}` : "no matching calls";
  $("#prev").disabled = state.offset === 0;
  $("#next").disabled = state.offset + PAGE >= d.total;
}
async function loadReview() {
  const d = await api(`/api/calls?verdict=REVIEW&sort=risk&limit=${PAGE}&offset=${state.roffset}`);
  clear($("#review-body")).append(...d.rows.map((r) => callRow(r, "#rdetail")));
  $("#rpageinfo").textContent = d.total ? `${state.roffset + 1}–${Math.min(state.roffset + PAGE, d.total)} of ${d.total}` : "queue empty";
  $("#rprev").disabled = state.roffset === 0;
  $("#rnext").disabled = state.roffset + PAGE >= d.total;
}
let debounce;
["#f-q", "#f-verdict", "#f-policy", "#f-flag", "#f-sort"].forEach((id) =>
  $(id).addEventListener("input", () => { clearTimeout(debounce); debounce = setTimeout(() => { state.offset = 0; loadCalls(); }, 200); }));
$("#prev").addEventListener("click", () => { state.offset = Math.max(0, state.offset - PAGE); loadCalls(); });
$("#next").addEventListener("click", () => { state.offset += PAGE; loadCalls(); });
$("#rprev").addEventListener("click", () => { state.roffset = Math.max(0, state.roffset - PAGE); loadReview(); });
$("#rnext").addEventListener("click", () => { state.roffset += PAGE; loadReview(); });

// ------------------------------------------------------------------ call detail
async function openCall(id, target) {
  const box = $(target);
  box.classList.remove("empty");
  clear(box).append(el("div", { class: "hint" }, "Loading…"));
  const d = await api("/api/calls/" + encodeURIComponent(id));
  const r = d.report;
  const bySeq = {};
  r.findings.forEach((f) => { if (f.seq !== null && f.source === "call") (bySeq[f.seq] = bySeq[f.seq] || []).push(f); });
  clear(box).append(
    el("div", { class: "dh" }, el("h3", {}, r.call_id), chip(r.verdict), el("span", {}, `risk ${fmt(r.risk_score, 2)}`),
      el("span", { class: "pol" }, `report v${r.version}${r.amended_by ? " (amended by " + r.amended_by + ")" : ""}`),
      ...r.data_quality.flags.map((f) => chip(f, "flag"))),
    el("div", { class: "meta" }, `customer ${r.customer_id} · started ${ts(r.meta.start_ts)} · ${r.meta.direction || "?"} · ` +
      `${r.data_quality.n_events} events · ${r.meta.agent_turns} agent / ${r.meta.customer_turns} customer turns · ` +
      `policy ${r.meta.policy_version} · config ${r.meta.config_hash} · model ${r.meta.model_hash}` +
      (r.data_quality.missing_seqs.length ? ` · missing seq ${r.data_quality.missing_seqs.join(",")}` : "")),
    el("h2", {}, `Findings (${r.findings.length})`),
    ...(r.findings.length ? r.findings.map((f) => el("div", { class: `finding ${f.verdict}`, onclick: () => flash(box, f.seq) },
      el("div", {}, chip(f.verdict), " ", chip(f.severity), " ", el("span", { class: "t" }, `${f.policy_id} · ${f.title}`)),
      el("div", { class: "m" }, f.message),
      f.snippet ? el("div", { class: "e" }, f.snippet) : null,
      el("div", { class: "k" }, `detector ${f.detector} · confidence ${fmt(f.confidence, 2)}` + (f.score !== undefined ? ` · score ${fmt(f.score, 3)}` : "") +
        ` · seq ${f.seq} · events ${f.event_ids.join(", ")}` + (f.raw_hmac ? ` · evidence HMAC ${f.raw_hmac.slice(0, 12)}…` : "") +
        (f.optout_call_id ? ` · opt-out in ${f.optout_call_id}` : "") + (f.window_call_ids ? ` · window: ${f.window_call_ids.join(", ")}` : ""))))
      : [el("div", { class: "hint" }, "No findings.")]),
    el("div", { class: "transcript" }, el("h2", {}, "Transcript (PII redacted)"),
      ...(d.transcript.length ? d.transcript.map((t) => {
        const hits = bySeq[t.seq] || [];
        const cls = t.type === "utterance" ? t.speaker : "sys";
        const hitcls = hits.some((h) => h.verdict === "VIOLATION") ? " hit" : hits.length ? " hitr" : "";
        return el("div", { class: `line ${cls}${hitcls}`, "data-seq": t.seq },
          el("span", { class: "sq" }, t.seq), el("span", { class: "sp" }, t.type === "utterance" ? t.speaker : t.type),
          el("span", {}, t.text),
          hits.length ? el("span", { class: "notes" }, hits.map((h) => `${h.policy_id} ${h.verdict}`).join(" · ")) : null);
      }) : [el("div", { class: "hint" }, "Transcript not available for this run.")])));
}
function flash(box, seq) {
  const n = box.querySelector(`.line[data-seq="${seq}"]`);
  if (!n) return;
  n.scrollIntoView({ block: "center", behavior: "smooth" });
  n.classList.add("flash");
  setTimeout(() => n.classList.remove("flash"), 1200);
}

// ------------------------------------------------------------------ policies
async function loadPolicies() {
  const pols = await api("/api/policies");
  clear($("#policies-body")).append(...pols.map((p) => {
    const m = p.metrics || {};
    const params = Object.entries(p.config || {}).filter(([k]) => k !== "enabled").map(([k, v]) => `${k}=${v}`).join(", ");
    return el("tr", {}, el("td", { class: "mono" }, p.policy_id), el("td", {}, p.title), el("td", {}, p.kind), el("td", {}, chip(p.severity)),
      el("td", { class: "mono" }, params || "–"), el("td", {}, p.violations), el("td", {}, p.reviews),
      el("td", {}, fmt(m.precision)), el("td", {}, fmt(m.recall)), el("td", {}, fmt(m.fpr)));
  }));
}

// ------------------------------------------------------------------ system
function kv(pairs) { return el("div", { class: "kv" }, ...pairs.flatMap(([k, v]) => [el("div", { class: "k" }, k), el("div", {}, v)])); }
async function loadSystem() {
  const d = await api("/api/system");
  const a = d.audit || {};
  clear($("#audit")).append(kv([["status", a.ok ? el("span", { class: "ok" }, "verified (hash chain intact)") : el("span", { class: "bad" }, "FAILED: " + (a.error || "missing"))],
    ["records", String(a.records || 0)], ["head hash", el("span", { class: "mono" }, (a.head || "").slice(0, 32) + "…")]]));
  const s = d.summary || {}, p = s.performance || {}, lat = p.ingest_latency_us || {};
  clear($("#perf")).append(kv([["events / calls", `${p.events} / ${p.calls}`], ["wall time", `${p.wall_s}s`],
    ["throughput", `${p.throughput_events_per_s} events/s · ${p.throughput_calls_per_s} calls/s`],
    ["ingest latency", `p50 ${lat.p50} µs · p95 ${lat.p95} µs · p99 ${lat.p99} µs · max ${lat.max} µs`],
    ["shards", String((p.shards || []).length)], ["environment", JSON.stringify(s.environment || {})]]));
  const b = d.benchmark;
  if (b) {
    clear($("#bench")).append(
      el("table", { class: "mini" }, el("thead", {}, el("tr", {}, ...["run", "wall s", "events/s", "calls/s", "p50 µs", "p99 µs", "peak RSS MB/shard"].map((h) => el("th", {}, h)))),
        el("tbody", {}, ...b.runs.map((r) => el("tr", {}, el("td", {}, r.label), el("td", {}, r.wall_s), el("td", {}, Math.round(r.events_per_s)), el("td", {}, Math.round(r.calls_per_s)),
          el("td", {}, r.ingest_latency_us.p50), el("td", {}, r.ingest_latency_us.p99), el("td", {}, String(Math.max(...r.peak_rss_mb_per_shard.map((x) => x || 0)))))))),
      kv([["calls / events", `${b.generation.calls.toLocaleString()} / ${b.generation.events_delivered.toLocaleString()}`],
        ["shard determinism", b.shard_determinism.all_equal ? el("span", { class: "ok" }, "identical reports for all shard counts") : el("span", { class: "bad" }, "MISMATCH")],
        ["host", `${b.environment.os} · ${b.environment.logical_cpus} CPUs · Python ${b.environment.python}`]]));
  } else {
    clear($("#bench")).append(el("div", { class: "hint" }, "No benchmark.json found. Run: python -m voxwarden bench"));
  }
  const codes = (s.dlq_codes) || {};
  clear($("#dlq")).append(kv(Object.entries(codes).map(([k, v]) => [k, String(v)])),
    el("div", { class: "hint" }, "Malformed and rejected events are never evaluated; they are counted here and written to the audit log."));
}

loadOverview().catch((e) => { document.body.prepend(el("div", { class: "synthetic-note" }, "Failed to load data: " + e.message)); });
