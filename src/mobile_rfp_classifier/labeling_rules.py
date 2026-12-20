"""Rule-based labels: auto-mark OBVIOUS false alarms among keyword candidates.

Usage (from the project folder):
    uv run python -m mobile_rfp_classifier.labeling_rules          # dry run, saves nothing
    uv run python -m mobile_rfp_classifier.labeling_rules --save   # writes rule_labels.parquet

Rules R1-R3 were approved by the project author on 2026-12-19 (guidelines v1.1).

Design principles:
- Rules only ever assign NOT_RELEVANT. They never say "this IS a smartphone RFP".
  Positive labels come from the LLM and the human gold set. That way a rule can't
  invent a positive. Its only possible error is rejecting a real one, which is
  exactly what the guard below and the human spot-check are there to catch.
- Every rule is narrow and explainable in one sentence, so a reviewer can audit it.
- GUARD: if the TITLE contains a strong device word, no rule fires. The notice
  goes to the LLM instead. Recall is the priority, so we accept leaving some
  easy cases for the LLM rather than risk auto-rejecting a real opportunity.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from mobile_rfp_classifier.inspect_raw import MOBILE_PATTERN

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTICES_PATH = PROJECT_ROOT / "data" / "processed" / "notices.parquet"
RULE_LABELS_PATH = PROJECT_ROOT / "data" / "processed" / "rule_labels.parquet"
GUIDELINES_VERSION = "1.1"

# Title words that make a notice "too important to auto-reject".
STRONG_DEVICE_IN_TITLE = re.compile(
    r"\b(smart ?phones?|cell(ular)? ?phones?|mobile (tele)?phones?|iphones?|ipads?|"
    r"smart ?watch(es)?|wearables?|mobile devices?|end[- ]user devices?|(?-i:EUDs?)|"
    # added after the first audit, which found real opportunities without the words above:
    # "Guam Device and Wireless Service", "Apple Device as a Service"
    r"wireless (services?|devices?)|devices? as a service|handhelds?)\b",
    re.IGNORECASE,
)

# R3: standard text that mentions phones but never means "we are buying phones".
BOILERPLATE = [
    # VA standard clause heading
    r"identification, parking, smoking, cellular phone use and va regulations",
    # contact details: "Cell Phone: 202 555 0143", "202-555-0143 (cell phone)"
    r"cell(ular)? ?phone\s*(number|no\.?|#)?\s*[:\-]?\s*\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4}",
    r"\d{3}[\s.\-]\d{3}[\s.\-]\d{4}\s*\((cell|mobile)( phone)?\)",
    # repeated network-backhaul definition in some notices
    r"connecting cell phones/towers to the core telephone network",
    # meeting logistics: "join ... from your desktop or mobile device"
    r"join[^.]{0,80}\b(mobile device|ipad|iphone|android device)",
    r"(pc|mac|desktop)[^.]{0,40}(ipad|iphone|android)( device)?",
    # car features
    r"android auto",
    # site rules: "cell phone coverage may not be available", "no cell phones"
    r"cell(ular)? phone (coverage|reception|use)",
    r"(personal|private) (cell(ular)? phones?|mobile (phones?|devices?))",
]
BOILERPLATE_RE = re.compile("|".join(f"(?:{p})" for p in BOILERPLATE), re.IGNORECASE)


def keywords(text: str) -> set[str]:
    return {m.group(0).lower() for m in MOBILE_PATTERN.finditer(text)}


def apply_rules(row: pd.Series) -> str | None:
    """Return the name of the rule that marks this notice NOT_RELEVANT, or None."""
    title, desc = row["Title"], row["Description"]
    if STRONG_DEVICE_IN_TITLE.search(title):
        return None  # guard: let the LLM and human decide

    kws = keywords(title) | keywords(desc)
    psc = row["ClassificationCode"] or ""
    naics = row["NaicsCode"] or ""

    # R1: "tablets" in a drug purchase (PSC 6505 = drugs, NAICS 3254 = pharmaceutical manufacturing)
    if kws <= {"tablet", "tablets"} and (psc == "6505" or naics.startswith("3254")):
        return "R1_drug_tablets"

    # R2: DLA spare-part listings such as "59--HANDSET" or "66--HANDSET ASSY"
    # (59 = electrical components, 66 = instruments; parts, not phones)
    if kws <= {"handset", "handsets"} and re.match(r"^(59|66)--", title):
        return "R2_handset_spare_parts"

    # R3: the only mentions are boilerplate; after removing it, no keyword is left.
    # Not applied to IT/telecom product codes (7xxx IT, 58xx communications, Dxxx IT
    # services): there a "boilerplate" mention may be the real thing, so the LLM decides.
    is_it_telecom = bool(re.match(r"^(7|58|D)", psc))
    if (not is_it_telecom and not keywords(title)
            and not keywords(BOILERPLATE_RE.sub(" ", desc))):
        return "R3_boilerplate_only"

    return None


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true", help=f"write {RULE_LABELS_PATH.name}")
    save = p.parse_args().save

    df = pd.read_parquet(NOTICES_PATH)
    cand = df[df["is_candidate"]].copy()
    cand["rule"] = cand.apply(apply_rules, axis=1)

    if save:
        # A separate file: notices.parquet stays untouched, and every label records
        # where it came from (which rule, which guideline version).
        out = cand.dropna(subset=["rule"])[["sol_key", "rule"]].assign(
            label="NOT_RELEVANT", source="rule", guidelines_version=GUIDELINES_VERSION)
        out.to_parquet(RULE_LABELS_PATH, index=False)
        print(f"Saved {len(out):,} rule labels -> {RULE_LABELS_PATH.relative_to(PROJECT_ROOT)}")
        return

    print(f"DRY RUN: nothing is saved. {len(cand):,} keyword candidates.\n")
    print(cand["rule"].fillna("(no rule -> goes to LLM)").value_counts().to_string())
    for rule, grp in cand.dropna(subset=["rule"]).groupby("rule"):
        print(f"\n=== {rule}: {len(grp):,} notices. 12 random examples ===")
        for psc, title in grp[["ClassificationCode", "Title"]].sample(
                min(12, len(grp)), random_state=7).values:
            print(f"  [{psc or '----':>4}] {title[:90]}")


if __name__ == "__main__":
    main()
