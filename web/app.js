// The page: this week's list, file upload, and one-notice check.

import { hasKeyword, ruleFor } from "./textprep.js";
import { NO, loadModel, scoreNotice } from "./model.js";

const MAX_TO_SCORE = 1000; // per upload, so the page stays responsive
const SHOW_DEVICE_FROM = 0.10; // below this, the "most likely device" means nothing
const NAMES = {
  SMARTPHONE: "Smartphone", TABLET: "Tablet", WEARABLE: "Wearable",
  MOBILE_SERVICE_BUNDLE: "Wireless service with devices", [NO]: "Not relevant",
};
const $ = id => document.getElementById(id);

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter(c => c !== null && c !== undefined));
  return node;
}

function percent(x) {
  return x < 0.01 ? "under 1%" : `${Math.round(x * 100)}%`;
}

function safeLink(url, text) {
  return /^https:\/\//i.test(url || "") ? el("a", { href: url, target: "_blank", rel: "noopener", textContent: text })
                                         : document.createTextNode(text);
}

// ---- Tabs ----
const TABS = ["list", "upload", "one"];
function show(name) {
  for (const t of TABS) {
    $(t).hidden = t !== name;
    $(`tab-${t}`).setAttribute("aria-selected", String(t === name));
  }
  if (name !== "list") loadModel().catch(() => {}); // start the download early
}
for (const t of TABS) $(`tab-${t}`).addEventListener("click", () => show(t));

// ---- Results table, shared by the list and the upload tab ----
function resultsTable(rows, columns) {
  const head = el("tr", {}, ...columns.map(c => el("th", { textContent: c.name })));
  const body = rows.map(r => el("tr", {}, ...columns.map(c => {
    const td = el("td", { className: c.className || "" });
    td.append(c.cell(r));
    return td;
  })));
  return el("div", { className: "wrap" }, el("table", {}, el("thead", {}, head), el("tbody", {}, ...body)));
}

const COLUMNS = [
  { name: "Score", className: "score", cell: r => percent(r.score) },
  { name: "Likely device", cell: r => (r.score >= SHOW_DEVICE_FROM ? NAMES[r.device] : "n/a") },
  { name: "Title", className: "title", cell: r => safeLink(r.link, r.title || "(no title)") },
  { name: "Agency", cell: r => r.agency || "" },
  { name: "Deadline", className: "nowrap", cell: r => r.deadline || "not given" },
];

function sections(container, rows, cutoff, extraNote = "") {
  container.replaceChildren();
  // The daily list says which section each notice is in; scores there are rounded.
  const isFlagged = r => (r.section ? r.section === "Flagged" : r.score >= cutoff);
  const flagged = rows.filter(isFlagged), look = rows.filter(r => !isFlagged(r));
  const parts = [
    ["Flagged by the model", "flag", flagged, "In testing, about 3 in 4 flagged notices were real opportunities."],
    ["Worth a quick look", "look", look, "These mention a mobile device but scored below the cutoff. Most are not " +
     "relevant, but the model missed about 1 in 3 real opportunities in testing."],
  ];
  for (const [title, cls, part, note] of parts) {
    container.append(el("h2", { className: cls, textContent: `${title} (${part.length})` }));
    container.append(el("p", { className: "muted", textContent: part.length ? note : "None this time." }));
    if (part.length) container.append(resultsTable(part, COLUMNS));
  }
  if (extraNote) container.append(el("p", { className: "muted", textContent: extraNote }));
}

// ---- This week's notices (made each morning by the project's scheduled job) ----
async function showList() {
  try {
    const r = await fetch("data/latest.json", { cache: "no-cache" });
    if (!r.ok) throw new Error(r.status);
    const list = await r.json();
    $("list-summary").textContent =
      `SAM.gov file of ${list.file_date}. ${list.open_notices.toLocaleString()} open notices were posted or ` +
      `updated in the ${list.days} days before it; ${list.with_keyword} mention a mobile device, and ` +
      `${list.rows.length} were scored after the rules removed ${list.removed_by_rules}.`;
    sections($("list-results"), list.rows, list.cutoff,
             "Deadlines are in UTC. Each title links to the notice on SAM.gov.");
  } catch {
    $("list-summary").textContent = "The latest list isn't available yet. Try the other tabs.";
  }
}

// ---- Upload a file ----
const COLUMN_NAMES = {
  title: ["title"], desc: ["description"], psc: ["classificationcode", "psc", "product or service code"],
  naics: ["naicscode", "naics"], link: ["link", "url"], id: ["noticeid", "notice id"],
  agency: ["department/ind.agency", "agency", "department"], deadline: ["responsedeadline", "deadline (utc)", "deadline"],
};

function findColumns(fields) {
  const lower = new Map(fields.map(f => [f.trim().toLowerCase().replace(/^\ufeff/, ""), f]));
  return Object.fromEntries(Object.entries(COLUMN_NAMES).map(
    ([key, names]) => [key, names.map(n => lower.get(n)).find(Boolean)]));
}

async function encodingOf(file) {
  // SAM.gov's files are Windows-1252, not UTF-8. Look at the start of the file to tell.
  const start = new Uint8Array(await file.slice(0, 1 << 20).arrayBuffer());
  try {
    new TextDecoder("utf-8", { fatal: true }).decode(start.subarray(0, start.length - 4));
    return "utf-8";
  } catch {
    return "windows-1252";
  }
}

function readCandidates(file, encoding) {
  return new Promise((resolve, reject) => {
    let cols = null, total = 0;
    const seen = new Set(), keep = [];
    Papa.parse(file, {
      header: true, skipEmptyLines: true, encoding,
      step: ({ data, meta }) => {
        cols ??= findColumns(meta.fields || []);
        if (!cols.title) return;
        total++;
        if (total % 20000 === 0) $("upload-status").textContent = `Reading... ${total.toLocaleString()} rows`;
        const get = k => (cols[k] ? String(data[cols[k]] ?? "") : "");
        const id = get("id");
        if (id && seen.has(id)) return;
        if (id) seen.add(id);
        if (!hasKeyword(get("title"), get("desc"))) return;
        keep.push({ title: get("title"), desc: get("desc"), psc: get("psc"), naics: get("naics"),
                    link: get("link"), agency: get("agency"),
                    deadline: get("deadline").slice(0, 10) }); // the date only: files mix time zones
      },
      complete: () => (cols?.title ? resolve({ total, keep, hasDesc: Boolean(cols.desc) })
                                   : reject(new Error("No Title column found."))),
      error: reject,
    });
  });
}

function downloadCsv(rows, name) {
  const header = ["Score", "Likely device", "Title", "Agency", "Deadline", "Link"];
  const guard = v => (/^[=+\-@]/.test(v) ? `'${v}` : v); // stop spreadsheets running a cell as a formula
  const lines = rows.map(r => [r.score.toFixed(3), r.score >= SHOW_DEVICE_FROM ? NAMES[r.device] : "n/a",
                               r.title, r.agency, r.deadline, r.link].map(v => guard(String(v ?? ""))));
  const csv = "\ufeff" + Papa.unparse({ fields: header, data: lines });
  const a = el("a", { href: URL.createObjectURL(new Blob([csv], { type: "text/csv" })), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

$("file").addEventListener("change", async e => {
  const file = e.target.files[0];
  if (!file) return;
  const status = $("upload-status"), out = $("upload-results");
  e.target.disabled = true;
  out.replaceChildren();
  try {
    status.textContent = "Reading the file...";
    const [{ total, keep, hasDesc }, { cutoff }] = await Promise.all([
      readCandidates(file, await encodingOf(file)),
      (status.textContent = "Loading the model (135 MB the first time)...", loadModel()),
    ]);
    const rules = keep.map(r => ruleFor(r.title, r.desc, r.psc, r.naics));
    let toScore = keep.filter((_, i) => !rules[i]);
    const skipped = Math.max(0, toScore.length - MAX_TO_SCORE);
    toScore = toScore.slice(0, MAX_TO_SCORE);
    const scored = [];
    for (const [i, r] of toScore.entries()) {
      if (i % 5 === 0) status.textContent = `Scoring ${i + 1} of ${toScore.length}...`;
      const s = await scoreNotice(r.title, r.psc, r.desc);
      scored.push({ ...r, score: s.relevance, device: s.device });
    }
    scored.sort((a, b) => b.score - a.score);
    status.textContent = `${total.toLocaleString()} rows read; ${keep.length} mention a mobile device; the rules ` +
      `removed ${keep.length - toScore.length - skipped}; ${scored.length} scored.` +
      (skipped ? ` ${skipped} more were not scored: split the file to score them.` : "") +
      (hasDesc ? "" : " The file has no Description column, so the scores are less reliable.");
    const note = "Each row is scored as it is: amendments of one solicitation are not merged, as they are in this " +
                 "week's list.";
    sections(out, scored, cutoff, note);
    if (scored.length) {
      out.prepend(el("p", {}, el("button", { className: "primary", textContent: "Download results (CSV)",
        onclick: () => downloadCsv(scored, `scored_${file.name.replace(/\.csv$/i, "")}.csv`) })));
    }
  } catch (err) {
    status.textContent = `Couldn't read that file: ${err.message}`;
  } finally {
    e.target.disabled = false;
    e.target.value = "";
  }
});

// ---- Check one notice ----
const EXAMPLES = [
  ["Rugged Tablets for Field Inspectors", "7E21", "The agency intends to buy 120 rugged 10-inch tablets with " +
   "protective cases and a three-year warranty for use by field inspectors. Quotes are due within 14 days."],
  ["Smartphone Refresh, Regional Office", "7E21", "Request for quotations for 85 unlocked 5G smartphones with " +
   "chargers and screen protectors to replace devices that no longer receive security updates."],
  ["Ibuprofen 200mg Tablets", "6505", "The medical center requires 400 bottles of ibuprofen 200mg tablets, " +
   "100 tablets per bottle."],
  ["Respirator Fit Tester with Tablet", "6515", "Brand name or equal. Two respirator fit testing systems. Each " +
   "system includes the tester, a tablet that runs the software, tubing and an on-site training session."],
];
for (const [i, [title]] of EXAMPLES.entries()) $("one-example").append(el("option", { value: i, textContent: title }));
$("one-example").addEventListener("change", e => {
  const ex = EXAMPLES[e.target.value];
  if (ex) [$("one-title").value, $("one-psc").value, $("one-desc").value] = ex;
  e.target.value = "";
});

$("one-form").addEventListener("submit", async e => {
  e.preventDefault();
  const out = $("one-result"), button = e.submitter;
  const [title, psc, desc] = ["one-title", "one-psc", "one-desc"].map(id => $(id).value.trim());
  if (!title && !desc) {
    out.replaceChildren(el("p", { textContent: "Enter a title or a description first." }));
    return;
  }
  if (!hasKeyword(title, desc)) {
    out.replaceChildren(el("p", { className: "verdict", textContent: "Not relevant" }),
      el("p", { textContent: "The text has no mobile-device keyword, such as phone, tablet or wearable, so the " +
                             "model was not used." }));
    return;
  }
  button.disabled = true;
  out.replaceChildren(el("p", { className: "muted", textContent: "Loading the model (135 MB the first time)..." }));
  try {
    const s = await scoreNotice(title, psc, desc);
    const verdict = s.flagged ? `Mobile opportunity: ${NAMES[s.device]}` : "Not relevant";
    const bars = Object.entries(s.probabilities).sort((a, b) => b[1] - a[1]).map(([k, v]) =>
      el("div", { className: "bar" }, el("span", { textContent: NAMES[k] }),
         el("span", {}, el("i", { style: `width:${(v * 100).toFixed(1)}%` })), el("span", { textContent: percent(v) })));
    out.replaceChildren(
      el("p", { className: `verdict ${s.flagged ? "flag" : ""}`, textContent: verdict }),
      el("p", { textContent: `Relevance score: ${percent(s.relevance)}. The model flags a notice at ` +
                             `${percent(s.cutoff)} or higher.` }),
      el("div", { className: "bars" }, ...bars));
  } catch (err) {
    out.replaceChildren(el("p", { textContent: `The model couldn't load: ${err.message}` }));
  } finally {
    button.disabled = false;
  }
});

showList();
