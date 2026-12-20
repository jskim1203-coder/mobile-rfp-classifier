"""Build the human-labeled gold set: choose the notices, then review them in a local web page.

Usage (from the project folder):
    uv run python -m mobile_rfp_classifier.gold_review sample   # once: choose about 500 notices
    uv run python -m mobile_rfp_classifier.gold_review serve    # open the review screen; Ctrl+C to stop
    uv run python -m mobile_rfp_classifier.gold_review recheck-sample   # once, after the review
    uv run python -m mobile_rfp_classifier.gold_review serve --recheck  # blind second look

How it works, and why:
- Stratified sample: real mobile notices are rare, so a plain random sample would contain
  almost none. We take more from the groups where the models said yes or disagreed, and store
  each group's true size so scores can be weighted back to the real mix.
- Two splits: "test" (FY2026+) gives the final scores; "tune" (earlier) is for choosing
  thresholds. Tuning on the test notices would make the scores look better than they are.
- Notices from the LLM benchmarks are left out: the guidelines were edited after reading them.
- Blind review: the page doesn't receive the models' answers until a label is saved.
- Every choice is appended to a file, never overwritten. A change made after seeing the
  models' answers is marked, so its effect can be measured.
- Blind recheck: labels that looked inconsistent are mixed with randomly chosen ones and
  labeled again, without showing the first label or the models' answers. The random part
  measures how often the reviewer agrees with themselves. The recheck label is the final one.
"""

from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from mobile_rfp_classifier.inspect_raw import MOBILE_PATTERN
from mobile_rfp_classifier.llm_label import (
    GUIDELINES_PATH, LABELS, NOTICES_PATH, PROJECT_ROOT, RESULTS_DIR, RULE_LABELS_PATH, SEED,
    guidelines_version, labels_path,
)

GOLD_DIR = PROJECT_ROOT / "data" / "gold"
SAMPLE_PATH = GOLD_DIR / "gold_sample.csv"
GOLD_LABELS_PATH = GOLD_DIR / "gold_labels.jsonl"
RECHECK_SAMPLE_PATH = GOLD_DIR / "recheck_sample.csv"
RECHECK_LABELS_PATH = GOLD_DIR / "recheck_labels.jsonl"
PAGE_PATH = Path(__file__).with_name("gold_review.html")
MODELS = ["qwen3.5:9b", "granite4.2:8b"]
TEST_FROM_FY = 2026
NO = "NOT_RELEVANT"

# How many notices to review from each group (None = all of them).
PLAN = {
    "test": {"both_yes": None, "disagree": None, "both_no": 60, "rule": 20, "non_candidate": 80},
    "tune": {"both_yes": 45, "disagree": 45, "both_no": 30, "rule": 10, "non_candidate": 12},
}

# Recheck: notices whose first label didn't fit the guidelines or the label of a similar notice.
# Many were spotted by comparing with the models, so on their own they would favor the models.
# That is why the same number of random notices is mixed in.
RECHECK_TITLES = (
    "ipad", "electronic flight bag", "r-efb", "inmate", "nett warrior", "threat detection grid",
    "iprime", "performance monitoring wearables", "geneactiv", "muse s3", "mobile wireless services",
    "wireless devices and service", "wireless services and devices", "biomed laptops",
    "notice of intent - cell phone", "georgetown mobile",
)
RECHECK_RANDOM = 30


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a half-written last line, e.g. after a power cut
    return rows


def model_answers() -> dict[str, dict[str, dict]]:
    return {m: {r["sol_key"]: r for r in read_jsonl(labels_path(m))} for m in MODELS}


def make_sample() -> None:
    if SAMPLE_PATH.exists():
        raise SystemExit(f"{SAMPLE_PATH.relative_to(PROJECT_ROOT)} already exists. Not overwriting it.")
    df = pd.read_parquet(NOTICES_PATH, columns=["sol_key", "NoticeId", "is_candidate", "fiscal_year"])
    used = set()
    for old in RESULTS_DIR.glob("llm_benchmark*.csv"):
        used |= set(pd.read_csv(old)["sol_key"])
    df = df[~df["sol_key"].isin(used)].copy()

    ruled = set(pd.read_parquet(RULE_LABELS_PATH)["sol_key"])
    answers = model_answers()

    def stratum(row) -> str:
        if not row.is_candidate:
            return "non_candidate"
        if row.sol_key in ruled:
            return "rule"
        yes = [answers[m][row.sol_key]["label"] != NO for m in MODELS]
        return "both_yes" if all(yes) else "disagree" if any(yes) else "both_no"

    df["stratum"] = [stratum(r) for r in df.itertuples()]
    df["split"] = (df["fiscal_year"] >= TEST_FROM_FY).map({True: "test", False: "tune"})

    parts = []
    for split, plan in PLAN.items():
        for name, n in plan.items():
            group = df[(df["split"] == split) & (df["stratum"] == name)]
            part = group.sample(n=len(group) if n is None else n, random_state=SEED)
            parts.append(part.assign(stratum_size=len(group), sampled=len(part)))
    # Mixed order, so the position of a notice says nothing about its group.
    out = pd.concat(parts).sample(frac=1, random_state=SEED)
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    out[["sol_key", "NoticeId", "fiscal_year", "split", "stratum", "stratum_size", "sampled"]].to_csv(
        SAMPLE_PATH, index=False)
    print(out.groupby(["split", "stratum"])[["sampled", "stratum_size"]].first().to_string())
    print(f"\n{len(out)} notices to review -> {SAMPLE_PATH.relative_to(PROJECT_ROOT)}")


def human_labels(path: Path) -> dict[str, str]:
    """The latest label for each notice."""
    return {r["sol_key"]: r["label"] for r in read_jsonl(path) if r["action"] == "label"}


def make_recheck_sample() -> None:
    if RECHECK_SAMPLE_PATH.exists():
        raise SystemExit(f"{RECHECK_SAMPLE_PATH.relative_to(PROJECT_ROOT)} already exists. Not overwriting it.")
    sample = pd.read_csv(SAMPLE_PATH)
    missing = set(sample["sol_key"]) - set(human_labels(GOLD_LABELS_PATH))
    if missing:
        raise SystemExit(f"Finish the first review before the recheck ({len(missing)} left).")
    titles = pd.read_parquet(NOTICES_PATH, columns=["sol_key", "Title"]).set_index("sol_key")["Title"]
    title = sample["sol_key"].map(titles).str.lower()
    flagged = title.apply(lambda s: any(t in s for t in RECHECK_TITLES))
    # Random part: only notices the models read. The rest are mostly obvious, such as pills,
    # and would make the reviewer's self-agreement look better than it is.
    pool = sample[~flagged & sample["stratum"].isin(["both_yes", "disagree", "both_no"])]
    out = pd.concat([
        sample[flagged].assign(recheck_group="flagged"),
        pool.sample(n=RECHECK_RANDOM, random_state=SEED).assign(recheck_group="random"),
    ]).sample(frac=1, random_state=SEED)
    out.to_csv(RECHECK_SAMPLE_PATH, index=False)
    print(f"{len(out)} notices to recheck -> {RECHECK_SAMPLE_PATH.relative_to(PROJECT_ROOT)}")


def highlight_parts(text: str) -> list[list]:
    """Split text into [piece, is_keyword] pairs; the page marks the keywords."""
    parts, pos = [], 0
    for m in MOBILE_PATTERN.finditer(text):
        if m.end() == m.start():
            continue
        parts += [[text[pos:m.start()], False], [m.group(0), True]]
        pos = m.end()
    parts.append([text[pos:], False])
    return [p for p in parts if p[0]]


class Review:
    """The review queue and the saved labels."""

    def __init__(self, out_path: Path, recheck: bool = False):
        self.out_path = out_path
        self.sample = pd.read_csv(RECHECK_SAMPLE_PATH if recheck else SAMPLE_PATH)
        self.first_labels = human_labels(GOLD_LABELS_PATH) if recheck else None
        self.order = self.sample["sol_key"].tolist()
        self.stratum = dict(zip(self.sample["sol_key"], self.sample["stratum"]))
        df = pd.read_parquet(NOTICES_PATH, filters=[("sol_key", "in", self.order)])
        self.notices = df.set_index("sol_key").to_dict("index")
        self.answers = model_answers()
        self.version = guidelines_version()
        self.lock = threading.Lock()
        self.labels: dict[str, dict] = {}
        self.skipped: set[str] = set()
        for r in read_jsonl(out_path):
            self._apply(r)

    def _apply(self, rec: dict) -> None:
        if rec["action"] == "skip":
            self.skipped.add(rec["sol_key"])
        else:
            self.labels[rec["sol_key"]] = rec
            self.skipped.discard(rec["sol_key"])

    def _save(self, rec: dict) -> None:
        rec |= {"source": "human", "guidelines_version": self.version,
                "labeled_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.out_path, "ab+") as f:
            if f.seek(0, 2):
                f.seek(-1, 2)
                if f.read(1) != b"\n":
                    f.write(b"\n")  # keep a half-written line from spoiling this one
            f.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
        self._apply(rec)

    def next_index(self) -> int | None:
        """First unlabeled notice; skipped ones come back at the end."""
        todo = [i for i, k in enumerate(self.order) if k not in self.labels]
        fresh = [i for i in todo if self.order[i] not in self.skipped]
        return (fresh or todo or [None])[0]

    def ai(self, key: str) -> dict:
        if self.first_labels is not None:  # recheck: never show the models' answers
            first, now = self.first_labels[key], self.labels[key]["label"]
            return {"answers": [], "why": f"Same as your first label: {first}." if first == now else
                    f"Your first label was {first}. Now you chose {now}. "
                    "The one selected below is final, so check that it's the right one."}
        if key in self.answers[MODELS[0]]:
            return {"answers": [{"model": m, **{f: self.answers[m][key][f] for f in ("label", "confidence", "reason")}}
                                for m in MODELS]}
        why = ("A keyword rule marked this NOT_RELEVANT, so the AI models didn't read it."
               if self.stratum[key] == "rule" else
               "This notice has no mobile keyword, so the AI models didn't read it. "
               "It's here to check what the keyword search misses.")
        return {"answers": [], "why": why}

    def view(self, i: int | None) -> dict:
        out = {"total": len(self.order), "done": len(self.labels), "skipped": len(self.skipped)}
        if i is None:
            return {**out, "finished": True}
        key = self.order[i]
        n = self.notices[key]
        text = lambda v: str(v or "").replace("\u00c2\u00a0", " ").replace("\u00a0", " ").strip()
        link = text(n["Link"])
        out |= {
            "index": i, "sol_key": key, "title": highlight_parts(text(n["Title"])),
            "agency": " / ".join(dict.fromkeys(filter(None, (text(n["Department/Ind.Agency"]), text(n["Sub-Tier"]))))),
            "type": text(n["Type"]), "psc": text(n["ClassificationCode"]), "naics": text(n["NaicsCode"]),
            "posted": str(n["posted"])[:10], "link": link if link.startswith("https://sam.gov/") else "",
            "description": highlight_parts(text(n["Description"])),
        }
        if key in self.labels:  # only now may the page see the models' answers
            rec = self.labels[key]
            out |= {"label": rec["label"], "note": rec["note"], "ai": self.ai(key)}
        return out

    def label(self, key: str, label: str, note: str) -> dict:
        if key not in self.notices or label not in LABELS:
            raise ValueError("unknown notice or label")
        with self.lock:
            old = self.labels.get(key)
            if not (old and old["label"] == label and old["note"] == note):
                self._save({"action": "label", "sol_key": key, "label": label, "note": note[:500],
                            "after_reveal": old is not None})
            return self.view(self.order.index(key))

    def skip(self, key: str) -> dict:
        if key not in self.notices:
            raise ValueError("unknown notice")
        with self.lock:
            if key not in self.labels and key not in self.skipped:
                self._save({"action": "skip", "sol_key": key})
            i = self.order.index(key)
            todo = [j for j, k in enumerate(self.order) if k not in self.labels]
            fresh = [j for j in todo if self.order[j] not in self.skipped]
            later = [j for j in todo if j > i]  # among skipped ones, move on to the next
            return self.view((fresh or later or todo or [None])[0])


def make_handler(review: Review, port: int):
    page = PAGE_PATH.read_text(encoding="utf-8").replace(
        "{{GUIDELINES}}", GUIDELINES_PATH.read_text(encoding="utf-8")
        .replace("&", "&amp;").replace("<", "&lt;"))
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body: bytes, kind: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def json(self, data: dict, status: int = 200) -> None:
            self.reply(json.dumps(data).encode("utf-8"), "application/json", status)

        def do_GET(self) -> None:
            if self.headers.get("Host") not in hosts:
                return self.json({"error": "forbidden"}, 403)
            path, _, query = self.path.partition("?")
            if path == "/":
                return self.reply(page.encode("utf-8"), "text/html")
            if path == "/api/notice":
                i = int(query[2:]) if query.startswith("i=") and query[2:].isdigit() else review.next_index()
                if i is not None and i >= len(review.order):
                    return self.json({"error": "no such notice"}, 404)
                return self.json(review.view(i))
            self.json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            # Only this page may save labels, not another website open in the same browser.
            if self.headers.get("Host") not in hosts or self.headers.get("Content-Type") != "application/json":
                return self.json({"error": "forbidden"}, 403)
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if self.path == "/api/label":
                    return self.json(review.label(data["sol_key"], data["label"], data.get("note", "").strip()))
                if self.path == "/api/skip":
                    return self.json(review.skip(data["sol_key"]))
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                return self.json({"error": str(e)}, 400)
            self.json({"error": "not found"}, 404)

        def log_message(self, *args) -> None:
            pass

    return Handler


def serve(port: int, out_path: Path, open_browser: bool, recheck: bool) -> None:
    if not (RECHECK_SAMPLE_PATH if recheck else SAMPLE_PATH).exists():
        raise SystemExit(f"Run the '{'recheck-sample' if recheck else 'sample'}' step first.")
    review = Review(out_path, recheck)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(review, port))  # this PC only
    url = f"http://127.0.0.1:{port}/"
    print(f"{len(review.labels)} of {len(review.order)} reviewed. Review screen: {url}\nPress Ctrl+C to stop.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(f"\nStopped. {len(review.labels)} of {len(review.order)} reviewed; everything is saved.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample", help="choose the notices to review (once)")
    sub.add_parser("recheck-sample", help="choose the notices for the blind recheck (once)")
    s = sub.add_parser("serve", help="open the review screen")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--out", type=Path, help="where labels are saved (default: data/gold)")
    s.add_argument("--recheck", action="store_true", help="blind second look at part of the gold set")
    s.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    if args.cmd == "sample":
        make_sample()
    elif args.cmd == "recheck-sample":
        make_recheck_sample()
    else:
        out = args.out or (RECHECK_LABELS_PATH if args.recheck else GOLD_LABELS_PATH)
        serve(args.port, out, not args.no_browser, args.recheck)


if __name__ == "__main__":
    main()
