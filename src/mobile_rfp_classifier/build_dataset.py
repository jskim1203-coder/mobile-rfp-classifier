"""Build one clean dataset from the raw SAM.gov files.

Two stages, so the slow part runs once:

    # Stage 1 (slow, ~minutes): read all raw CSVs -> one row per solicitation
    uv run python -m mobile_rfp_classifier.build_dataset clean

    # Stage 2 (fast): keep all keyword candidates + a random sample of the rest
    uv run python -m mobile_rfp_classifier.build_dataset sample --negatives 20000

What stage 1 does, and why:
1. Keeps only the columns we need, and drops personal contact info (names, emails,
   phones) right at read time, so it never reaches any output file.
2. Keeps only notice types we can still bid on (decisions D6/D7): no award notices.
3. Removes exact repeats of the same notice across files (same NoticeId).
4. Groups amendments and re-posts of one solicitation into ONE row. If versions of the
   same solicitation landed in both train and test, the test score would be inflated
   by memorization (data leakage).
5. Flags keyword candidates with the same rough screen as inspect_raw.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from mobile_rfp_classifier.inspect_raw import MOBILE_PATTERN

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
ALL_PATH = OUT_DIR / "all_solicitations.parquet"
SAMPLE_PATH = OUT_DIR / "notices.parquet"

RAW_FILES = [
    "FY2024_archived_opportunities.csv",
    "FY2025_archived_opportunities.csv",
    "FY2026_archived_opportunities.csv",
    "ContractOpportunitiesFullCSV.csv",  # last: the newest copy of a notice wins
]

# Only these columns are read. Contact names/emails/phones are never loaded.
KEEP_COLUMNS = [
    "NoticeId", "Title", "Sol#", "Department/Ind.Agency", "Sub-Tier", "Office",
    "PostedDate", "Type", "BaseType", "SetASide", "ResponseDeadLine",
    "NaicsCode", "ClassificationCode", "PopState", "Link", "Description",
]

# D6: early-stage and active notices count. D7: award notices (and other
# after-the-fact types such as justifications or surplus sales) are dropped.
KEEP_TYPES = {
    "Combined Synopsis/Solicitation",
    "Solicitation",
    "Presolicitation",
    "Sources Sought",
    "Special Notice",                    # RFIs and industry days are often posted here
    "Modification/Amendment/Cancel",     # amendments: grouped under their solicitation
}

CHUNK_ROWS = 100_000  # read in pieces so memory use stays modest


def read_raw(path: Path) -> pd.DataFrame:
    parts = []
    reader = pd.read_csv(
        path, usecols=KEEP_COLUMNS, dtype=str, chunksize=CHUNK_ROWS,
        encoding="cp1252", encoding_errors="replace", keep_default_na=False,
    )
    for chunk in reader:
        parts.append(chunk[chunk["Type"].str.strip().isin(KEEP_TYPES)])
    df = pd.concat(parts, ignore_index=True)
    df["source_file"] = path.name
    return df


def solicitation_key(df: pd.DataFrame) -> pd.Series:
    """One ID per solicitation: agency + normalized Sol#, falling back to NoticeId."""
    sol = df["Sol#"].str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
    agency = df["Department/Ind.Agency"].str.upper().str.strip()
    return (agency + "|" + sol).where(sol != "", "NOTICE|" + df["NoticeId"])


def clean() -> pd.DataFrame:
    frames = []
    for name in RAW_FILES:
        print(f"Reading {name} ...")
        frames.append(read_raw(RAW_DIR / name))
        print(f"  kept {len(frames[-1]):,} notices of the chosen types")
    df = pd.concat(frames, ignore_index=True)
    total_read = len(df)

    # 3. Same notice in two files -> keep the last (newest) copy.
    df = df.drop_duplicates(subset="NoticeId", keep="last")
    after_notice_dedupe = len(df)

    df["posted"] = pd.to_datetime(df["PostedDate"], utc=True, errors="coerce", format="mixed")
    text = df["Title"] + "\n" + df["Description"]
    df["is_candidate"] = text.str.contains(MOBILE_PATTERN, regex=True)
    df["text_len"] = text.str.len()
    df["sol_key"] = solicitation_key(df)

    # 4. One row per solicitation. Keep the version with the most text (usually the
    # full solicitation rather than a short "Amendment 2" note), and record when the
    # solicitation first appeared: that date drives the time-based train/test split.
    groups = df.groupby("sol_key")
    summary = pd.DataFrame({
        "first_posted": groups["posted"].min(),
        "last_posted": groups["posted"].max(),
        "n_versions": groups.size(),
        "any_candidate": groups["is_candidate"].any(),
    })
    best = df.sort_values("text_len", ascending=False).drop_duplicates("sol_key")
    out = best.set_index("sol_key").join(summary).reset_index()
    out["is_candidate"] = out["any_candidate"]
    out = out.drop(columns=["any_candidate", "text_len", "PostedDate"])

    # Fiscal year starts Oct 1: FY2025 = Oct 2024 .. Sep 2025.
    fp = out["first_posted"]
    out["fiscal_year"] = (fp.dt.year + (fp.dt.month >= 10).astype(int)).astype("Int64")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(ALL_PATH, index=False)

    print("\n=== Stage 1 summary ===")
    print(f"notices read (kept types):        {total_read:,}")
    print(f"after removing repeated NoticeIds: {after_notice_dedupe:,}")
    print(f"unique solicitations:              {len(out):,}")
    print(f"  keyword candidates:              {out['is_candidate'].sum():,}")
    print(f"  non-candidates:                  {(~out['is_candidate']).sum():,}")
    print("\nsolicitations by fiscal year (first posted):")
    print(out.groupby("fiscal_year", dropna=False)["is_candidate"]
             .agg(total="size", candidates="sum").to_string())
    print(f"\nSaved {ALL_PATH.relative_to(PROJECT_ROOT)} "
          f"({ALL_PATH.stat().st_size / 1e6:,.0f} MB)")
    return out


def sample(negatives: int, seed: int = 42) -> pd.DataFrame:
    df = pd.read_parquet(ALL_PATH)
    cand = df[df["is_candidate"]]
    rest = df[~df["is_candidate"]]
    picked = rest.sample(n=min(negatives, len(rest)), random_state=seed)  # fixed seed = reproducible
    out = pd.concat([cand, picked]).sample(frac=1, random_state=seed).reset_index(drop=True)
    out.to_parquet(SAMPLE_PATH, index=False)
    print(f"{len(cand):,} candidates + {len(picked):,} random non-candidates "
          f"= {len(out):,} rows -> {SAMPLE_PATH.relative_to(PROJECT_ROOT)}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    sub.add_parser("clean", help="stage 1: raw CSVs -> all_solicitations.parquet")
    s = sub.add_parser("sample", help="stage 2: candidates + random non-candidates")
    s.add_argument("--negatives", type=int, required=True)
    s.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.stage == "clean":
        clean()
    else:
        sample(args.negatives, args.seed)


if __name__ == "__main__":
    main()
