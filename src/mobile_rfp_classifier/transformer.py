"""Prepare data for the transformer (trained on a Colab GPU) and score its answers on this PC.

Usage (from the project folder):
    uv run python -m mobile_rfp_classifier.transformer export  # writes the file to upload to Colab
    uv run python -m mobile_rfp_classifier.transformer score   # scores the file Colab gives back

Why it is split this way:
- The upload holds training notices, the "tune" gold notices with labels, and the "test" gold
  notices WITHOUT labels. The notebook can't tune on the test set, even by accident.
- Training notices and weak labels are the same as for the TF-IDF baseline, except that only
  some of the notices without a mobile keyword are used, to save GPU time.
- DistilBERT reads about 512 tokens (roughly 2,000 characters), so the text is shortened to the
  opening plus the words around each mobile keyword.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from mobile_rfp_classifier.baseline import COMPARISON_PATH, load_notices, read_by_models, training_set
from mobile_rfp_classifier.evaluate import SEED, load_gold, score
from mobile_rfp_classifier.export_colab import mask
from mobile_rfp_classifier.gold_review import NO
from mobile_rfp_classifier.inspect_raw import MOBILE_PATTERN
from mobile_rfp_classifier.llm_label import LABELS, NOTICES_PATH, PROJECT_ROOT

BUNDLE_PATH = NOTICES_PATH.parent / "transformer_bundle.json"
PREDICTIONS_PATH = NOTICES_PATH.parent / "transformer_predictions.json"
N_WITHOUT_KEYWORD = 3000
OPENING, AROUND, LIMIT = 500, 200, 1700  # characters


def short_text(title: str, psc: str, desc: str) -> str:
    """Title, product code, and the parts of the description most likely to matter."""
    desc = " ".join((desc or "").split())
    if len(desc) > LIMIT:
        keep = np.zeros(len(desc), dtype=bool)
        keep[:OPENING] = True
        for m in MOBILE_PATTERN.finditer(desc):
            new = keep.copy()
            new[max(0, m.start() - AROUND):m.end() + AROUND] = True
            if new.sum() > LIMIT:
                break
            keep = new
        edges = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(int), [0]])))
        desc = " ... ".join(desc[a:b] for a, b in zip(edges[::2], edges[1::2]))
    return mask(f"{title or ''} | PSC {psc or 'n/a'} | {desc or '(no description)'}")


def export() -> None:
    gold = load_gold()
    df = load_notices()
    df["short"] = [short_text(t, p, d) for t, p, d in zip(df["Title"], df["ClassificationCode"], df["Description"])]
    train = training_set(df, gold)
    no_keyword = train[~train["is_candidate"]].sample(n=N_WITHOUT_KEYWORD, random_state=SEED)
    train = pd.concat([train[train["is_candidate"]], no_keyword]).sample(frac=1, random_state=SEED)

    gold["reaches_model"] = read_by_models(gold)
    gold = gold.merge(df[["sol_key", "short"]], on="sol_key", how="left")
    tune, test = gold[gold["split"] == "tune"], gold[(gold["split"] == "test") & gold["reaches_model"]]
    bundle = {
        "labels": LABELS,
        "train": [{"text": r.short, "qwen": r.qwen, "granite": r.granite} for r in train.itertuples()],
        "tune": [{"text": r.short, "label": r.gold, "weight": r.weight, "reaches_model": r.reaches_model}
                 for r in tune.itertuples()],
        "test": [{"sol_key": r.sol_key, "text": r.short} for r in test.itertuples()],  # no labels
    }
    BUNDLE_PATH.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    print(f"{len(train):,} training, {len(tune)} tuning and {len(test)} test notices -> "
          f"{BUNDLE_PATH.relative_to(PROJECT_ROOT)} ({BUNDLE_PATH.stat().st_size / 1e6:.1f} MB)")


def score_predictions() -> None:
    if not PREDICTIONS_PATH.exists():
        raise SystemExit(f"Put the file from Colab here first: {PREDICTIONS_PATH.relative_to(PROJECT_ROOT)}")
    result = json.loads(PREDICTIONS_PATH.read_text(encoding="utf-8"))
    chance = {r["sol_key"]: r["probabilities"] for r in result["test"]}
    gold = load_gold()
    part = gold[gold["split"] == "test"].reset_index(drop=True)
    expected = set(part.loc[read_by_models(part), "sol_key"])
    if set(chance) != expected:
        raise SystemExit("The predictions don't match the current test notices. Export and train again.")

    def predict(key: str) -> str:
        p = chance.get(key)
        if p is None or 1 - p[NO] < result["cutoff"]:  # stopped by the keyword screen, or not relevant
            return NO
        return max((x for x in p if x != NO), key=p.get)

    row = {"model": result["model"], **score(part, part["sol_key"].map(predict)),
           "seconds_per_notice": result["seconds_per_notice"], "timed_on": result["hardware"]}
    table = pd.read_csv(COMPARISON_PATH)
    table = pd.concat([table[table["model"] != row["model"]], pd.DataFrame([row])], ignore_index=True)
    table.to_csv(COMPARISON_PATH, index=False, float_format="%.5f")
    print("Settings chosen on the tuning set:", result["settings"])
    print(table.round(3).T.to_string(header=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["export", "score"])
    {"export": export, "score": score_predictions}[p.parse_args().step]()


if __name__ == "__main__":
    main()
