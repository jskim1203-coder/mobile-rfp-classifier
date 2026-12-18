"""First look at the raw SAM.gov CSV, using only the Python standard library.

Usage (from the project folder):
    uv run python -m mobile_rfp_classifier.inspect_raw

Questions it answers before we design anything:
1. Which columns exist?
2. How many notices are there, and of which types?
3. What date range does the file cover?
4. Do notices have real description text, or only links?
5. Roughly how many notices mention mobile-device keywords?
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "ContractOpportunitiesFullCSV.csv"

# Rough keyword screen. It's NOT the classifier, just a size estimate for the candidate pool.
MOBILE_PATTERN = re.compile(
    r"\b(smart ?phones?|cell(ular)? phones?|mobile phones?|handsets?|iphones?|android|"
    r"tablets?|ipads?|smart ?watch(es)?|wearables?|fitness trackers?|"
    r"mobile devices?|wireless devices?|"
    # DoD term: "End User Device" (EUD) covers mobile handsets, tablets, laptops, etc.
    # The abbreviation must be uppercase: lowercase "eud" matched unrelated text.
    r"end[- ]user devices?|(?-i:EUDs?))\b",
    re.IGNORECASE,
)


def find_col(header: list[str], *candidates: str) -> str | None:
    """Return the first header name matching any candidate (case-insensitive)."""
    lower = {h.lower().strip(): h for h in header}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    return None


def main() -> None:
    if not CSV_PATH.exists():
        sys.exit(f"Not found: {CSV_PATH}. Run the download script first.")

    csv.field_size_limit(2**31 - 1)  # some descriptions are very long
    # SAM.gov extracts are not always valid UTF-8; cp1252 decodes every byte without crashing.
    with open(CSV_PATH, newline="", encoding="cp1252", errors="replace") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []

        type_col = find_col(header, "Type", "BaseType")
        date_col = find_col(header, "PostedDate")
        desc_col = find_col(header, "Description")
        title_col = find_col(header, "Title")
        naics_col = find_col(header, "NaicsCode")

        n = 0
        types: Counter[str] = Counter()
        months: Counter[str] = Counter()
        desc_lengths: list[int] = []
        desc_is_link = 0
        keyword_hits = 0
        examples: list[str] = []

        for row in reader:
            n += 1
            if type_col:
                types[row[type_col].strip()] += 1
            if date_col and row[date_col]:
                months[row[date_col][:7]] += 1  # YYYY-MM
            desc = (row.get(desc_col) or "").strip() if desc_col else ""
            desc_lengths.append(len(desc))
            if desc.lower().startswith("http"):
                desc_is_link += 1
            title = (row.get(title_col) or "") if title_col else ""
            if MOBILE_PATTERN.search(title) or MOBILE_PATTERN.search(desc):
                keyword_hits += 1
                if len(examples) < 15:
                    examples.append(title[:100])

    print(f"=== {CSV_PATH.name} ===")
    print(f"\n1) {len(header)} columns:")
    for h in header:
        print(f"   - {h}")

    print(f"\n2) {n:,} notices. By type ({type_col}):")
    for t, c in types.most_common():
        print(f"   {c:>9,}  {t}")

    if months:
        ordered = sorted(months)
        print(f"\n3) Posted dates span {ordered[0]} to {ordered[-1]}. Notices per month (last 12):")
        for m in ordered[-12:]:
            print(f"   {m}: {months[m]:,}")

    if desc_lengths:
        nonempty = [x for x in desc_lengths if x > 0]
        nonempty.sort()
        median = nonempty[len(nonempty) // 2] if nonempty else 0
        print(f"\n4) Description column: {desc_col}")
        print(f"   empty: {desc_lengths.count(0):,}  |  looks like a link: {desc_is_link:,}")
        print(f"   median length of non-empty descriptions: {median:,} characters")

    print(f"\n5) Notices matching mobile keywords (rough screen): {keyword_hits:,} "
          f"({keyword_hits / max(n, 1):.2%})")
    print("   Example titles:")
    for e in examples:
        print(f"   - {e}")
    print(f"\n   NAICS column found: {naics_col}")


if __name__ == "__main__":
    main()
