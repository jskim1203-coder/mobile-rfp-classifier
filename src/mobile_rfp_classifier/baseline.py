"""TF-IDF + logistic regression: the simple model every other model has to beat.

Usage (from the project folder):
    uv run python -m mobile_rfp_classifier.baseline tune   # compare settings; never reads test labels
    uv run python -m mobile_rfp_classifier.baseline test   # score the chosen setting on the test set

How it works, and why:
- Training notices are from FY2024-25 only; the test notices are FY2026+. That copies real
  use: learn from the past, predict the future.
- Training labels are "weak": they come from the keyword rules and the two LLMs, not a human.
  Notices without any mobile keyword count as NOT_RELEVANT.
- Gold notices, and copies of them, are removed from training. Otherwise the model could
  remember an answer instead of working it out.
- Settings and the cutoff are chosen on the "tune" gold notices.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from mobile_rfp_classifier.evaluate import SEED, load_gold, recall_precision_f2, score
from mobile_rfp_classifier.gold_review import MODELS, NO, TEST_FROM_FY, model_answers
from mobile_rfp_classifier.llm_label import NOTICES_PATH, RESULTS_DIR, RULE_LABELS_PATH, excerpt

CHOICE_PATH = RESULTS_DIR / "baseline_settings.json"
COMPARISON_PATH = RESULTS_DIR / "model_comparison.csv"

# What to do when the two LLMs disagree about relevance, and how strongly to fit (C).
LABEL_RULES = ["drop_disagreements", "qwen", "granite", "both_must_agree"]
C_VALUES = [1.0, 10.0, 100.0]


def normalized(s: pd.Series) -> pd.Series:
    return s.fillna("").str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()


def load_notices() -> pd.DataFrame:
    df = pd.read_parquet(NOTICES_PATH, columns=[
        "sol_key", "Title", "Description", "ClassificationCode", "Sub-Tier", "is_candidate", "fiscal_year"])
    title = df["Title"].fillna("")
    psc = df["ClassificationCode"].fillna("").str.lower().str.replace(r"\W", "", regex=True)
    desc = df["Description"].fillna("").map(lambda d: excerpt(d.strip())[0])  # the same excerpt the LLMs read
    # The title is repeated because it says most directly what is being bought.
    df["text"] = title + " " + title + " psc" + psc + " " + desc
    df["same_title"] = normalized(df["Title"]) + "|" + normalized(df["Sub-Tier"])
    df["same_desc"] = normalized(df["Description"]).str[:1000]
    return df


def training_set(df: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """Earlier notices, without gold notices or copies of them, with both LLMs' labels."""
    is_gold = df["sol_key"].isin(gold["sol_key"])
    gold_rows = df[is_gold]
    copy = df["same_title"].isin(gold_rows["same_title"]) | (
        (df["same_desc"].str.len() > 100) & df["same_desc"].isin(gold_rows["same_desc"]))
    train = df[(df["fiscal_year"] < TEST_FROM_FY).fillna(False).astype(bool) & ~is_gold & ~copy].copy()
    answers = model_answers()
    for name, model in zip(["qwen", "granite"], MODELS):
        # Rule-labeled notices and notices without a keyword have no LLM answer: NOT_RELEVANT.
        train[name] = [answers[model].get(k, {}).get("label", NO) for k in train["sol_key"]]
    return train


def weak_labels(train: pd.DataFrame, rule: str) -> pd.Series:
    """One training label per notice; missing means 'leave this notice out'."""
    q, g = train["qwen"], train["granite"]
    if rule in ("qwen", "granite"):
        return train[rule]
    both = (q != NO) & (g != NO)
    label = q.where(both, NO)
    return label.mask((q != NO) != (g != NO)) if rule == "drop_disagreements" else label


def make_model(c: float) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000,
                                  sublinear_tf=True, strip_accents="unicode")),
        ("classifier", LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=SEED)),
    ])


def fit(train: pd.DataFrame, rule: str, c: float) -> Pipeline:
    y = weak_labels(train, rule)
    keep = y.notna()
    return make_model(c).fit(train.loc[keep, "text"], y[keep])


def relevance(model: Pipeline, text: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Chance that each notice is relevant, and the most likely device type if it is."""
    p = model.predict_proba(text)
    no = list(model.classes_).index(NO)
    types = np.delete(p, no, axis=1)
    names = np.delete(model.classes_, no)
    return 1 - p[:, no], names[types.argmax(axis=1)]


def read_by_models(gold: pd.DataFrame) -> np.ndarray:
    """Only notices that pass the keyword screen and the rules reach a model, as for the LLMs."""
    return (~gold["stratum"].isin(["rule", "non_candidate"])).to_numpy()


def best_cutoff(real, chance, weight) -> tuple[float, float]:
    options = [(recall_precision_f2(real, chance >= t, weight)[2], t) for t in np.unique(chance[chance > 0])]
    f2, t = max(options)
    return float(t), float(f2)


def tune() -> None:
    gold = load_gold()
    df = load_notices()
    train = training_set(df, gold)
    part = gold[gold["split"] == "tune"].merge(df[["sol_key", "text"]], on="sol_key", how="left")
    real, weight = (part["gold"] != NO).to_numpy(), part["weight"].to_numpy()
    print(f"{len(train):,} training notices; tuning on {len(part)} gold notices ({real.sum()} real)")

    def try_setting(rule: str, c: float) -> dict:
        y = weak_labels(train, rule)
        chance, _ = relevance(fit(train, rule, c), part["text"])
        chance = np.where(read_by_models(part), chance, 0)
        cutoff, f2 = best_cutoff(real, chance, weight)
        return {"label_rule": rule, "C": c, "train_relevant": int((y.notna() & (y != NO)).sum()),
                "pr_auc": float(average_precision_score(real, chance, sample_weight=weight)),
                "f2": f2, "cutoff": cutoff}

    rows = Parallel(n_jobs=4)(delayed(try_setting)(r, c) for r in LABEL_RULES for c in C_VALUES)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    # Choose by PR-AUC: it judges the whole ranking, so it depends less on one lucky cutoff.
    best = max(rows, key=lambda r: r["pr_auc"])
    RESULTS_DIR.mkdir(exist_ok=True)
    CHOICE_PATH.write_text(json.dumps(best, indent=2), encoding="utf-8")
    print("Chosen:", best)


def test() -> None:
    if not CHOICE_PATH.exists():
        raise SystemExit("Run the 'tune' step first.")
    choice = json.loads(CHOICE_PATH.read_text(encoding="utf-8"))
    gold = load_gold()
    df = load_notices()
    train = training_set(df, gold)
    start = time.time()
    model = fit(train, choice["label_rule"], choice["C"])
    print(f"Trained in {time.time() - start:.1f} s")
    part = gold[gold["split"] == "test"].merge(df[["sol_key", "text"]], on="sol_key", how="left")
    start = time.time()
    chance, kind = relevance(model, part["text"])
    seconds = (time.time() - start) / len(part)
    flagged = chance >= choice["cutoff"]
    answers = model_answers()
    labels = {m: part["sol_key"].map(lambda k: answers[m].get(k, {}).get("label", NO)) for m in MODELS}
    labels["tfidf"] = pd.Series(np.where(flagged & read_by_models(part), kind, NO))
    labels["tfidf, no keyword screen"] = pd.Series(np.where(flagged, kind, NO))
    rows = []
    for m, y in labels.items():
        row = {"model": m, **score(part, y), "seconds_per_notice": seconds, "timed_on": "PC CPU"}
        if m in answers:
            # Use the hardware that did most of the work: a GPU time is not comparable with a CPU time.
            times = pd.DataFrame(answers[m].values()).reindex(columns=["seconds", "hardware"])
            times["hardware"] = times["hardware"].fillna("PC CPU")
            main_hw = times["hardware"].mode()[0]
            row |= {"seconds_per_notice": times.loc[times["hardware"] == main_hw, "seconds"].mean(), "timed_on": main_hw}
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(COMPARISON_PATH, index=False, float_format="%.5f")
    print(out.round(3).T.to_string(header=False))

    names = model["tfidf"].get_feature_names_out()
    for k, coef in zip(model.classes_, model["classifier"].coef_):
        print(f"{k}: " + ", ".join(names[np.argsort(coef)[::-1][:12]]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["tune", "test"])
    {"tune": tune, "test": test}[p.parse_args().step]()


if __name__ == "__main__":
    main()
