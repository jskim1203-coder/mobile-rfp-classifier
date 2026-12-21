// Prepare notices exactly as the Python code does, so the model sees the same text as in training.
// Mirrors: inspect_raw.MOBILE_PATTERN, transformer.short_text, export_colab.mask, labeling_rules.apply_rules.
// If one of those changes, change this file too. web/check.html compares the two on real notices.

// JavaScript's \b, \w, \d and \s cover fewer characters than Python's, so they are spelled out.
const WS = "\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const W = "\\p{L}\\p{N}_";
const D = "\\p{Nd}";
const S = `[${WS}]`;
const B0 = `(?<![${W}])`; // a word starts here
const B1 = `(?![${W}])`;  // a word ends here

function words(body, flags = "giu") {
  return new RegExp(`${B0}(?:${body})${B1}`, flags);
}

const MOBILE_BODY =
  "smart ?phones?|cell(ular)? phones?|mobile phones?|handsets?|iphones?|android|" +
  "tablets?|ipads?|smart ?watch(es)?|wearables?|fitness trackers?|" +
  "mobile devices?|wireless devices?|end[- ]user devices?";
// Python matches "EUD" only in capitals, inside a pattern that otherwise ignores case.
const MOBILE_RE = words(MOBILE_BODY);
const EUD_RE = words("EUDs?", "gu");

/** All keyword matches, in order, like Python's MOBILE_PATTERN.finditer. */
function keywordMatches(text) {
  const found = [...text.matchAll(MOBILE_RE), ...text.matchAll(EUD_RE)];
  return found.sort((a, b) => a.index - b.index).map(m => ({ start: m.index, end: m.index + m[0].length, text: m[0] }));
}

export function hasKeyword(title, desc) {
  return keywordMatches(title || "").length > 0 || keywordMatches(desc || "").length > 0;
}

const EMAIL_RE = new RegExp(`[${W}.+\\-]+@[${W}\\-]+(?:\\.[${W}\\-]+)+`, "gu");
const PHONE_RE = new RegExp(
  `(?<![${D}\\-])(?:\\+?1[${WS}.\\-]?)?(?:\\(${D}{3}\\)${S}?|${D}{3}[${WS}.\\-])${D}{3}[${WS}.\\-]${D}{4}(?![${D}\\-])` +
  `|\\+${D}[${D}${WS}().\\-]{7,}${D}`, "gu");

export function mask(text) {
  return text.replace(EMAIL_RE, "[EMAIL]").replace(PHONE_RE, "[PHONE]");
}

const OPENING = 500, AROUND = 200, LIMIT = 1700; // characters, as in training

function merge(spans) {
  const out = [];
  for (const [a, b] of [...spans].sort((x, y) => x[0] - y[0] || x[1] - y[1])) {
    if (out.length && a <= out[out.length - 1][1]) out[out.length - 1][1] = Math.max(out[out.length - 1][1], b);
    else out.push([a, b]);
  }
  return out;
}

const SPLIT_RE = new RegExp(`${S}+`, "u");

/** Title, product code, the opening, and the text around each mobile keyword. */
export function modelText(title, psc, desc) {
  // Python slices strings by code point, so the text is handled as an array of code points.
  let chars = Array.from((desc || "").split(SPLIT_RE).filter(Boolean).join(" "));
  if (chars.length > LIMIT) {
    const flat = chars.join("");
    // Match positions in JavaScript count UTF-16 units; convert them to code points.
    const toCp = [];
    let cp = 0;
    for (let i = 0; i < flat.length; i++) {
      toCp[i] = cp;
      const c = flat.charCodeAt(i);
      if (!(c >= 0xd800 && c <= 0xdbff)) cp++;
    }
    toCp[flat.length] = cp;
    let spans = [[0, OPENING]];
    for (const m of keywordMatches(flat)) {
      const s = toCp[m.start], e = toCp[m.end];
      const next = merge([...spans, [Math.max(0, s - AROUND), Math.min(chars.length, e + AROUND)]]);
      if (next.reduce((n, [a, b]) => n + b - a, 0) > LIMIT) break;
      spans = next;
    }
    chars = Array.from(spans.map(([a, b]) => chars.slice(a, b).join("")).join(" ... "));
  }
  const body = chars.join("") || "(no description)";
  return mask(`${title || ""} | PSC ${psc || "n/a"} | ${body}`);
}

// ---- Rules R1-R3 (labeling_rules.py): they only ever reject a notice ----

const STRONG_TITLE = words(
  "smart ?phones?|cell(ular)? ?phones?|mobile (tele)?phones?|iphones?|ipads?|" +
  "smart ?watch(es)?|wearables?|mobile devices?|end[- ]user devices?|" +
  "wireless (services?|devices?)|devices? as a service|handhelds?", "iu");
const STRONG_TITLE_EUD = words("EUDs?", "u");

const BOILERPLATE = [
  "identification, parking, smoking, cellular phone use and va regulations",
  `cell(ular)? ?phone${S}*(number|no\\.?|#)?${S}*[:\\-]?${S}*\\(?${D}{3}\\)?[${WS}.\\-]?${D}{3}[${WS}.\\-]?${D}{4}`,
  `${D}{3}[${WS}.\\-]${D}{3}[${WS}.\\-]${D}{4}${S}*\\((cell|mobile)( phone)?\\)`,
  "connecting cell phones/towers to the core telephone network",
  `join[^.]{0,80}${B0}(mobile device|ipad|iphone|android device)`,
  "(pc|mac|desktop)[^.]{0,40}(ipad|iphone|android)( device)?",
  "android auto",
  "cell(ular)? phone (coverage|reception|use)",
  "(personal|private) (cell(ular)? phones?|mobile (phones?|devices?))",
];
const BOILERPLATE_RE = new RegExp(BOILERPLATE.map(p => `(?:${p})`).join("|"), "giu");

function keywordSet(text) {
  return new Set(keywordMatches(text || "").map(m => m.text.toLowerCase()));
}

function onlyFrom(set, allowed) {
  return [...set].every(k => allowed.includes(k));
}

/** The rule that rejects this notice, or null. Same order and logic as Python. */
export function ruleFor(title, desc, psc, naics) {
  title = title || ""; desc = desc || ""; psc = psc || ""; naics = naics || "";
  if (STRONG_TITLE.test(title) || STRONG_TITLE_EUD.test(title)) return null;
  const kws = new Set([...keywordSet(title), ...keywordSet(desc)]);
  if (onlyFrom(kws, ["tablet", "tablets"]) && (psc === "6505" || naics.startsWith("3254"))) return "R1_drug_tablets";
  if (onlyFrom(kws, ["handset", "handsets"]) && /^(59|66)--/.test(title)) return "R2_handset_spare_parts";
  const itTelecom = /^(7|58|D)/.test(psc);
  if (!itTelecom && keywordSet(title).size === 0 && keywordSet(desc.replace(BOILERPLATE_RE, " ")).size === 0) {
    return "R3_boilerplate_only";
  }
  return null;
}
