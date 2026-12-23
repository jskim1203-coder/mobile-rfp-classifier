"""MiniLM embeddings + logistic regression: a pretrained language model that is never retrained.

Usage (from the project folder, after `transformer export`):
    uv run --group demo python -m mobile_rfp_classifier.embeddings embed  # text to numbers, a few minutes
    uv run --group demo python -m mobile_rfp_classifier.embeddings tune   # compare settings; never reads test labels
    uv run --group demo python -m mobile_rfp_classifier.embeddings test   # score the chosen setting on the test set

How it works, and why:
- MiniLM turns each notice into 384 numbers that capture its meaning. Only the small classifier
  on top learns from our labels, so no GPU is needed.
- It reads the same file as the DistilBERT notebook: same training notices, weak labels and text.
  The difference between the two is therefore mostly what fine-tuning adds.
- MiniLM normally reads 256 tokens. It can take 512, like DistilBERT, so both are tried in tuning.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from mobile_rfp_classifier.baseline import (C_VALUES, COMPARISON_PATH, LABEL_RULES, best_cutoff,
                                            read_by_models, relevance, weak_labels)
from mobile_rfp_classifier.evaluate import SEED, load_gold, score
from mobile_rfp_classifier.gold_review import NO
from mobile_rfp_classifier.llm_label import NOTICES_PATH, PROJECT_ROOT, RESULTS_DIR
from mobile_rfp_classifier.transformer import BUNDLE_PATH

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_CACHE = PROJECT_ROOT / "models" / "minilm"
VECTORS_PATH = NOTICES_PATH.parent / "minilm_vectors.npz"
SETTINGS_PATH = RESULTS_DIR / "minilm_settings.json"
MAX_TOKENS = [256, 512]
PARTS = ["train", "tune", "test"]


def load_bundle() -> dict:
    if not BUNDLE_PATH.exists():
        raise SystemExit("Run `python -m mobile_rfp_classifier.transformer export` first.")
    return json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))


class Embedder:
    def __init__(self, max_tokens: int):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.max_tokens = torch, max_tokens
        # token=False: the model is public, so no sign-in is sent.
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=MODEL_CACHE, token=False)
        self.model = AutoModel.from_pretrained(MODEL_NAME, cache_dir=MODEL_CACHE, token=False).eval()

    def __call__(self, texts: list[str], batch: int = 32) -> np.ndarray:
        """The average of the token vectors, scaled to length 1, as the model's authors do it."""
        order = np.argsort([len(t) for t in texts])  # similar lengths together: less padding, faster
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        with self.torch.inference_mode():
            for i in range(0, len(texts), batch):
                rows = order[i:i + batch]
                x = self.tokenizer([texts[r] for r in rows], padding=True, truncation=True,
                                   max_length=self.max_tokens, return_tensors="pt")
                hidden = self.model(**x).last_hidden_state
                mask = x["attention_mask"].unsqueeze(-1)
                mean = (hidden * mask).sum(1) / mask.sum(1)
                out[rows] = self.torch.nn.functional.normalize(mean, dim=1).numpy()
        return out


def embed(limit: int | None) -> None:
    bundle = load_bundle()
    texts = {p: [r["text"] for r in bundle[p]] for p in PARTS}
    total = sum(map(len, texts.values()))
    vectors = {}
    for n in MAX_TOKENS:
        embedder = Embedder(n)
        if limit:
            start = time.time()
            embedder(texts["train"][:limit])
            each = (time.time() - start) / limit
            print(f"{n} tokens: {each * 1000:.0f} ms a notice; about {each * total / 60:.1f} min for all {total:,}")
            continue
        for p in PARTS:
            start = time.time()
            vectors[f"{p}_{n}"] = embedder(texts[p])
            print(f"{n} tokens, {p}: {len(texts[p]):,} notices in {time.time() - start:.0f} s", flush=True)
    if vectors:
        np.savez_compressed(VECTORS_PATH, **vectors)


def fit(x: np.ndarray, train: pd.DataFrame, rule: str, c: float) -> LogisticRegression:
    y = weak_labels(train, rule)
    keep = y.notna().to_numpy()
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=3000, random_state=SEED)
    with threadpool_limits(1):  # on data this small, sharing the work between cores is 20 times slower
        return model.fit(x[keep], y[keep])


def tune() -> None:
    bundle, vectors = load_bundle(), np.load(VECTORS_PATH)
    train, part = pd.DataFrame(bundle["train"]), pd.DataFrame(bundle["tune"])
    real, weight = (part["label"] != NO).to_numpy(), part["weight"].to_numpy()
    print(f"{len(train):,} training notices; tuning on {len(part)} gold notices ({real.sum()} real)")
    rows = []
    for n in MAX_TOKENS:
        for rule in LABEL_RULES:
            for c in C_VALUES:
                chance, _ = relevance(fit(vectors[f"train_{n}"], train, rule, c), vectors[f"tune_{n}"])
                chance = np.where(part["reaches_model"], chance, 0)
                cutoff, f2 = best_cutoff(real, chance, weight)
                rows.append({"max_tokens": n, "label_rule": rule, "C": c,
                             "pr_auc": float(average_precision_score(real, chance, sample_weight=weight)),
                             "f2": f2, "cutoff": cutoff})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    best = max(rows, key=lambda r: r["pr_auc"])  # the same rule as for TF-IDF and DistilBERT
    SETTINGS_PATH.write_text(json.dumps(best, indent=2), encoding="utf-8")
    print("Chosen:", best)


def test() -> None:
    if not SETTINGS_PATH.exists():
        raise SystemExit("Run the 'tune' step first.")
    choice = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    bundle, vectors, n = load_bundle(), np.load(VECTORS_PATH), choice["max_tokens"]
    model = fit(vectors[f"train_{n}"], pd.DataFrame(bundle["train"]), choice["label_rule"], choice["C"])

    gold = load_gold()
    part = gold[gold["split"] == "test"].reset_index(drop=True)
    keys = [r["sol_key"] for r in bundle["test"]]
    if set(keys) != set(part.loc[read_by_models(part), "sol_key"]):
        raise SystemExit("The exported file doesn't match the current test notices. Export and embed again.")

    embedder = Embedder(n)
    start = time.time()
    chance, kind = relevance(model, embedder([r["text"] for r in bundle["test"]]))
    seconds = (time.time() - start) / len(keys)
    label = dict(zip(keys, np.where(chance >= choice["cutoff"], kind, NO)))
    # Notices stopped by the keyword screen or the rules are not in the file: NOT_RELEVANT.
    row = {"model": "all-MiniLM-L6-v2 + logistic regression",
           **score(part, part["sol_key"].map(lambda k: label.get(k, NO))),
           "seconds_per_notice": seconds, "timed_on": "PC CPU"}
    table = pd.read_csv(COMPARISON_PATH)
    table = pd.concat([table[table["model"] != row["model"]], pd.DataFrame([row])], ignore_index=True)
    table.to_csv(COMPARISON_PATH, index=False, float_format="%.5f")
    table["f1"] = 2 * table["precision"] * table["recall"] / (table["precision"] + table["recall"])
    print(table.round(3).T.to_string(header=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["embed", "tune", "test"])
    p.add_argument("--limit", type=int, help="embed: only time this many notices, and save nothing")
    a = p.parse_args()
    if a.step == "embed":
        embed(a.limit)
    else:
        {"tune": tune, "test": test}[a.step]()


if __name__ == "__main__":
    main()
