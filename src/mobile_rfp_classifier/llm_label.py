"""Label candidate notices with a local open-source LLM (via Ollama).

Usage (from the project folder; Ollama must be running):
    # Compare models on the same 20 notices. Each round uses notices no earlier round used,
    # so a prompt change is tested on fresh examples, not the ones that inspired it.
    uv run python -m mobile_rfp_classifier.llm_label benchmark --round 2 --models qwen3.5:9b granite4.2:8b

    # Label all remaining candidates. Stop any time with Ctrl+C; run it again to resume.
    uv run python -m mobile_rfp_classifier.llm_label run --models qwen3.5:9b granite4.2:8b

How it works, and why:
- The system prompt IS docs/labeling_guidelines.md, read from disk. The LLM, the rules
  and the human reviewer all follow one document, so the labels stay consistent.
- The answer is forced into a JSON shape (label + confidence + short reason) using
  Ollama's structured output, so every answer can be read by code. No free text to parse.
- temperature 0 and a fixed seed: the same notice gets the same answer every run
  (reproducibility).
- Long descriptions are shortened to the opening plus the text around each device keyword.
  On a CPU every extra token costs time, but cutting only at the end could hide the one
  sentence that mentions a phone. Each label records whether the text was shortened.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import ollama
import pandas as pd

from mobile_rfp_classifier.inspect_raw import MOBILE_PATTERN

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTICES_PATH = PROJECT_ROOT / "data" / "processed" / "notices.parquet"
RULE_LABELS_PATH = PROJECT_ROOT / "data" / "processed" / "rule_labels.parquet"
GUIDELINES_PATH = PROJECT_ROOT / "docs" / "labeling_guidelines.md"
RESULTS_DIR = PROJECT_ROOT / "results"
REVIEW_SECTION = "\n---\n\n## Clarifications from the human review"

LABELS = ["SMARTPHONE", "TABLET", "WEARABLE", "MOBILE_SERVICE_BUNDLE", "NOT_RELEVANT"]
OPENING_CHARS = 1500    # always keep the start of the description
CONTEXT_CHARS = 300     # plus this much text on each side of every keyword
MAX_DESC_CHARS = 4000   # overall limit
SEED = 42

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": LABELS},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reason": {"type": "string", "description": "one short sentence"},
    },
    "required": ["label", "confidence", "reason"],
}

INSTRUCTIONS = """You label US government contract notices from SAM.gov.
Follow the labeling guidelines below exactly. Choose exactly one label.
Judge what the notice actually BUYS. A device word in boilerplate, contact details
or background text does not make a notice relevant.
Answer only with the JSON object: label, confidence (high/medium/low), and a one-sentence reason.

=== LABELING GUIDELINES ===
"""


def system_prompt() -> str:
    # Rules added after the human review stay out, so every LLM gets the same instructions.
    return INSTRUCTIONS + GUIDELINES_PATH.read_text(encoding="utf-8").split(REVIEW_SECTION)[0]


def excerpt(desc: str) -> tuple[str, bool]:
    """Opening + text around each keyword, up to MAX_DESC_CHARS. Returns (text, was_cut)."""
    if len(desc) <= MAX_DESC_CHARS:
        return desc, False
    spans = [[0, OPENING_CHARS]]
    for m in MOBILE_PATTERN.finditer(desc):
        start, end = max(0, m.start() - CONTEXT_CHARS), min(len(desc), m.end() + CONTEXT_CHARS)
        if start <= spans[-1][1]:                       # overlaps the previous piece: merge
            start, new_chars = spans[-1][0], max(0, end - spans[-1][1])
        else:
            new_chars = end - start
        if sum(e - s for s, e in spans) + new_chars > MAX_DESC_CHARS:
            break
        if start == spans[-1][0]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    return "\n[...]\n".join(desc[s:e] for s, e in spans) + "\n[...]", True


def notice_text(row: pd.Series) -> tuple[str, bool]:
    desc, cut = excerpt((row["Description"] or "").strip())
    text = (
        f"Title: {row['Title']}\n"
        f"Agency: {row['Department/Ind.Agency']} / {row['Sub-Tier']}\n"
        f"Notice type: {row['Type']}\n"
        f"Product/service code (PSC): {row['ClassificationCode'] or 'n/a'}\n"
        f"NAICS: {row['NaicsCode'] or 'n/a'}\n"
        f"Description:\n{desc or '(no description)'}"
    )
    return text, cut


def ask(model: str, system: str, text: str) -> dict:
    """One labeling call. Returns the parsed answer plus timing."""
    kwargs = dict(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": text}],
        format=ANSWER_SCHEMA,
        options={"temperature": 0, "seed": SEED, "num_ctx": 8192},
    )
    start = time.time()
    try:
        # Turn off "thinking" where the model has it: much faster on a CPU.
        resp = ollama.chat(**kwargs, think=False)
    except ollama.ResponseError as e:
        if "think" not in str(e).lower():
            raise
        resp = ollama.chat(**kwargs)  # model has no thinking switch
    seconds = time.time() - start
    try:
        answer = json.loads(resp.message.content)
    except json.JSONDecodeError:
        answer = {"label": "PARSE_ERROR", "confidence": "low", "reason": resp.message.content[:200]}
    answer["seconds"] = round(seconds, 1)
    return answer


def candidates_for_llm() -> pd.DataFrame:
    """Keyword candidates that the approved rules did NOT already label."""
    df = pd.read_parquet(NOTICES_PATH)
    ruled = set(pd.read_parquet(RULE_LABELS_PATH)["sol_key"])
    return df[df["is_candidate"] & ~df["sol_key"].isin(ruled)]


def benchmark(models: list[str], n: int, round_no: int) -> None:
    out_path = RESULTS_DIR / f"llm_benchmark_round{round_no}.csv"
    if out_path.exists():
        raise SystemExit(f"{out_path.name} already exists. Use the next round number.")
    used = set()
    for old in RESULTS_DIR.glob("llm_benchmark*.csv"):
        used |= set(pd.read_csv(old)["sol_key"])
    pool = candidates_for_llm()
    sample = pool[~pool["sol_key"].isin(used)].sample(n=n, random_state=SEED)
    system = system_prompt()
    rows = []
    for model in models:
        print(f"\n=== {model} ===")
        ask(model, system, "Title: warm-up\nDescription: (none)")  # load the model into memory first
        for i, (_, r) in enumerate(sample.iterrows(), 1):
            text, cut = notice_text(r)
            a = ask(model, system, text)
            rows.append({"model": model, "sol_key": r["sol_key"], "title": r["Title"][:80],
                         "desc_cut": cut, **a})
            print(f"  {i:>2}. {a['seconds']:>5.1f}s  {a['label']:<22} {a['confidence']:<6} {r['Title'][:55]}")

    res = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    res.to_csv(out_path, index=False)

    print("\n=== Summary ===")
    summary = res.groupby("model").agg(
        avg_seconds=("seconds", "mean"), max_seconds=("seconds", "max"),
        parse_errors=("label", lambda s: (s == "PARSE_ERROR").sum()))
    summary["hours_for_all"] = summary["avg_seconds"] * len(candidates_for_llm()) / 3600
    print(summary.round(1).to_string())
    if len(models) == 2:
        wide = res.pivot(index="sol_key", columns="model", values="label")
        agree = (wide[models[0]] == wide[models[1]]).mean()
        print(f"\nThe two models agree on {agree:.0%} of notices.")
    print(f"Details saved to {out_path.relative_to(PROJECT_ROOT)}")


def guidelines_version() -> str:
    first_line = GUIDELINES_PATH.read_text(encoding="utf-8").splitlines()[0]
    return re.search(r"v(\d+\.\d+)", first_line).group(1)


def labels_path(model: str) -> Path:
    return NOTICES_PATH.parent / f"llm_labels_{re.sub(r'[^A-Za-z0-9.]+', '-', model)}.jsonl"


def keep_awake(on: bool) -> None:
    """Ask Windows not to sleep while this runs. Changes no settings; ends with the program."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))


def already_done(path: Path, version: str) -> set[str]:
    """Notices already labeled under the CURRENT guidelines. Older versions are redone."""
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # a half-written last line, e.g. after a power cut
            if rec["guidelines_version"] == version:
                done.add(rec["sol_key"])
    return done


def run(models: list[str], limit: int | None) -> None:
    version, system = guidelines_version(), system_prompt()
    # Fixed shuffle: if you stop early, what is done is still a random sample.
    todo_all = candidates_for_llm().sample(frac=1, random_state=SEED)
    keep_awake(True)
    try:
        for model in models:
            path = labels_path(model)
            done = already_done(path, version)
            todo = todo_all[~todo_all["sol_key"].isin(done)]
            print(f"\n=== {model} (guidelines v{version}): {len(done):,} done, {len(todo):,} left ===")
            todo = todo.head(limit) if limit else todo
            total_seconds, failed = 0.0, 0
            with open(path, "a", encoding="utf-8") as f:
                if path.stat().st_size and not path.read_bytes().endswith(b"\n"):
                    f.write("\n")  # keep a half-written line from spoiling the next one
                for i, (_, r) in enumerate(todo.iterrows(), 1):
                    text, cut = notice_text(r)
                    a = ask(model, system, text)
                    total_seconds += a["seconds"]
                    if a["label"] not in LABELS:
                        failed += 1  # not saved, so the next run tries it again
                        continue
                    rec = {"sol_key": r["sol_key"], **a, "desc_cut": cut, "source": "llm",
                           "model": model, "guidelines_version": version,
                           "labeled_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()  # saved after every notice
                    hours = total_seconds / i * (len(todo) - i) / 3600
                    title = r["Title"][:50].encode("ascii", "replace").decode()
                    print(f"  {i:>5}/{len(todo):,}  ~{hours:4.1f} h left  {a['label']:<22} {title}", flush=True)
            if failed:
                print(f"  {failed} unreadable answers were not saved; run again to retry them.")
        print("\nFinished.")
    except KeyboardInterrupt:
        print("\nStopped. Everything so far is saved; run the same command to continue.")
    finally:
        keep_awake(False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark", help="compare models on the same sample")
    b.add_argument("--models", nargs="+", required=True)
    b.add_argument("-n", type=int, default=20)
    b.add_argument("--round", type=int, required=True, help="results go to llm_benchmark_round<N>.csv")
    r = sub.add_parser("run", help="label all remaining candidates (resumable)")
    r.add_argument("--models", nargs="+", required=True)
    r.add_argument("--limit", type=int, help="stop after this many notices per model")
    args = p.parse_args()
    if args.cmd == "benchmark":
        benchmark(args.models, args.n, args.round)
    else:
        run(args.models, args.limit)


if __name__ == "__main__":
    main()
