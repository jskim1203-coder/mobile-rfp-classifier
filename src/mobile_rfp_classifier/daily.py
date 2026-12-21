"""Make a ranked list of recent mobile-device notices from SAM.gov's free daily file.

Usage (from the project folder):
    uv run --group demo python -m mobile_rfp_classifier.daily            # last 3 days
    uv run --group demo python -m mobile_rfp_classifier.daily --days 7

It needs the trained model in models/transformer_model. The list is saved in data/daily/ as a
web page (to read) and a CSV file (to sort and filter).

The steps are the ones that were tested: keyword screen, rules R1-R3, then the transformer with its
cutoff. The model misses some real opportunities, so notices that mention a mobile device but score
below the cutoff are listed separately instead of being hidden.

The daily file is kept apart from data/raw, because data/raw holds the files the training and test
sets were built from.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import pandas as pd

from mobile_rfp_classifier.build_dataset import read_raw, solicitation_key
from mobile_rfp_classifier.download import CURRENT_URL, download, head
from mobile_rfp_classifier.inspect_raw import MOBILE_PATTERN
from mobile_rfp_classifier.labeling_rules import apply_rules
from mobile_rfp_classifier.transformer import short_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DAILY_DIR = PROJECT_ROOT / "data" / "daily"
CSV_PATH = DAILY_DIR / "ContractOpportunitiesFullCSV.csv"
MODEL_DIR = PROJECT_ROOT / "models" / "transformer_model"
NO = "NOT_RELEVANT"
FLAGGED, LOOK = "Flagged", "Quick look"
SHOW_DEVICE_FROM = 0.10


def get_file() -> str:
    """Download the daily file if SAM.gov has a newer one. Return the date of the file used."""
    meta_path = Path(f"{CSV_PATH}.meta.json")
    have = None
    if CSV_PATH.exists() and meta_path.exists():
        have = json.loads(meta_path.read_text(encoding="utf-8"))["source_last_modified"]
    try:
        latest = head(CURRENT_URL)[1]
    except OSError as e:
        if have is None:
            raise SystemExit(f"Can't reach SAM.gov's file server: {e}")
        print(f"WARNING: can't reach the file server, so this uses the copy from {have}.")
        return have
    if have is not None and have == latest:
        print(f"Already have the latest file ({have}).")
        return have
    return download("current", dest=CSV_PATH, replace=True)["source_last_modified"]


def recent_solicitations(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """One row per solicitation posted or updated in the window and still open."""
    df = df.drop_duplicates(subset="NoticeId", keep="last").copy()
    df["posted"] = pd.to_datetime(df["PostedDate"], utc=True, errors="coerce", format="mixed")
    df["deadline"] = pd.to_datetime(df["ResponseDeadLine"], utc=True, errors="coerce", format="mixed")
    df["sol_key"] = solicitation_key(df)
    newest = df["posted"].max()

    # An amendment often says only "see attached", so the model reads the longest version,
    # as in training. The link and deadline come from the newest version.
    groups = df.groupby("sol_key")["posted"].agg(first_posted="min", last_posted="max")
    df["text_len"] = df["Title"].str.len() + df["Description"].str.len()
    longest = df.sort_values("text_len", ascending=False).drop_duplicates("sol_key").set_index("sol_key")
    latest = df.sort_values("posted", ascending=False).drop_duplicates("sol_key").set_index("sol_key")
    df["is_candidate"] = (df["Title"] + "\n" + df["Description"]).str.contains(MOBILE_PATTERN, regex=True)

    out = longest[["Title", "Description", "ClassificationCode", "NaicsCode", "Department/Ind.Agency"]].join(groups)
    out["is_candidate"] = df.groupby("sol_key")["is_candidate"].any()
    out = out.join(latest[["Link", "Type", "Sol#", "deadline"]])
    start = newest - pd.Timedelta(days=days)
    out = out[out["last_posted"] >= start]
    out["status"] = (out["first_posted"] >= start).map({True: "New", False: "Updated"})
    return out[out["deadline"].isna() | (out["deadline"] >= pd.Timestamp.now(tz="UTC"))].reset_index()


def add_scores(df: pd.DataFrame) -> pd.DataFrame:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not MODEL_DIR.exists():
        raise SystemExit(f"Trained model not found: {MODEL_DIR.relative_to(PROJECT_ROOT)}")
    cutoff = json.loads((MODEL_DIR / "cutoff.json").read_text(encoding="utf-8"))["cutoff"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, dtype=torch.float32).eval()

    scores, kinds = [], []
    for title, psc, desc in zip(df["Title"], df["ClassificationCode"], df["Description"]):
        inputs = tokenizer(short_text(title, psc, desc), truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            p = torch.softmax(model(**inputs).logits[0], dim=0).tolist()
        p = {model.config.id2label[i]: v for i, v in enumerate(p)}
        scores.append(1 - p[NO])
        kinds.append(max((k for k in p if k != NO), key=p.get))
    out = df.assign(score=scores, device=kinds)
    out["section"] = (out["score"] >= cutoff).map({True: FLAGGED, False: LOOK})
    return out.sort_values("score", ascending=False).reset_index(drop=True)


def to_table(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Section": df["section"], "Score": df["score"].round(3),
        # At a very low score the "most likely device" means nothing, so it isn't shown.
        "Likely device": df["device"].where(df["score"] >= SHOW_DEVICE_FROM, "n/a"),
        "Title": df["Title"], "Agency": df["Department/Ind.Agency"], "Notice type": df["Type"],
        "Status": df["status"], "Posted": df["last_posted"].dt.strftime("%Y-%m-%d"),
        "Deadline (UTC)": df["deadline"].dt.strftime("%Y-%m-%d %H:%M").fillna("not given"),
        "Solicitation": df["Sol#"], "Link": df["Link"],
    })


def to_html(table: pd.DataFrame, heading: str, summary: str) -> str:
    def rows(part: pd.DataFrame) -> str:
        out = []
        for r in part.to_dict("records"):
            title = html.escape(r["Title"])
            if r["Link"].startswith("https://"):
                title = f'<a href="{html.escape(r["Link"])}" target="_blank" rel="noopener">{title}</a>'
            score = "under 1%" if r["Score"] < 0.01 else f"{r['Score']:.0%}"
            device = r["Likely device"] if r["Likely device"] == "n/a" else r["Likely device"].replace("_", " ").capitalize()
            cells = [score, html.escape(device), title]
            cells += [html.escape(str(r[c])) for c in ("Agency", "Notice type", "Status", "Posted", "Deadline (UTC)")]
            out.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
        return "".join(out)

    def section(name: str, title: str, note: str) -> str:
        part = table[table["Section"] == name]
        if part.empty:
            return f"<h2>{title} (0)</h2><p>None this time.</p>"
        header = "".join(f"<th>{c}</th>" for c in ("Score", "Likely device", "Title", "Agency", "Notice type",
                                                   "Status", "Posted", "Deadline (UTC)"))
        return (f"<h2>{title} ({len(part)})</h2><p>{note}</p>"
                f"<div class=wrap><table><thead><tr>{header}</tr></thead><tbody>{rows(part)}</tbody></table></div>")

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{html.escape(heading)}</title><style>
:root {{ color-scheme: light dark; }}
body {{ font: 15px/1.5 system-ui, sans-serif; margin: 2rem auto; max-width: 1300px; padding: 0 1rem; }}
.wrap {{ overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ text-align: left; vertical-align: top; padding: .5rem .6rem; border-bottom: 1px solid #8885; }}
td:nth-child(3) {{ min-width: 18rem; }}
td:nth-child(7), td:nth-child(8) {{ white-space: nowrap; }}
</style></head><body>
<h1>{html.escape(heading)}</h1><p>{html.escape(summary)}</p>
{section(FLAGGED, "Flagged by the model", "In testing, about 3 in 4 flagged notices were real opportunities.")}
{section(LOOK, "Worth a quick look", "These mention a mobile device but scored below the cutoff. Most are not "
         "relevant, but the model missed about 1 in 3 real opportunities in testing.")}
</body></html>"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", type=int, default=3, help="how many days back to look (default 3)")
    days = p.parse_args().days
    if days < 1:
        p.error("--days must be 1 or more")

    file_date = pd.to_datetime(get_file(), utc=True).strftime("%Y-%m-%d")
    print("Reading the file...")
    recent = recent_solicitations(read_raw(CSV_PATH), days)
    candidates = recent[recent["is_candidate"]]
    ruled_out = candidates.apply(apply_rules, axis=1).notna() if len(candidates) else pd.Series(dtype=bool)
    to_score = candidates[~ruled_out] if len(candidates) else candidates
    print(f"{len(recent):,} open notices posted or updated in the last {days} days; "
          f"{len(candidates)} mention a mobile device; rules removed {int(ruled_out.sum())}.")
    if to_score.empty:
        print("Nothing to list. Try more days, for example --days 7.")
        return

    table = to_table(add_scores(to_score))
    flagged = int((table["Section"] == FLAGGED).sum())
    out = DAILY_DIR / f"mobile_notices_{file_date}_{days}d"
    # A leading quote stops Excel from running a title that looks like a formula.
    safe = table.map(lambda v: "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@") else v)
    safe.to_csv(f"{out}.csv", index=False, encoding="utf-8-sig")
    summary = (f"SAM.gov file of {file_date}. {len(recent):,} open notices were posted or updated in the last "
               f"{days} days; {len(candidates)} mention a mobile device and {len(table)} were scored.")
    Path(f"{out}.html").write_text(to_html(table, "Mobile-device notices", summary), encoding="utf-8")
    print(f"{flagged} flagged, {len(table) - flagged} worth a quick look.")
    print(f"Saved {out.relative_to(PROJECT_ROOT)}.html and .csv")


if __name__ == "__main__":
    main()
