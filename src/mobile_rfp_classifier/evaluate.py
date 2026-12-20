"""Score any model against the human gold set. Every model uses this same code.

Why weights: the gold set has far more real mobile notices than real life does. Each gold
notice therefore counts as many times as the notices it stands for (group size / number
sampled), which corrects precision and recall to the real mix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mobile_rfp_classifier.gold_review import (
    GOLD_LABELS_PATH, NO, RECHECK_LABELS_PATH, SAMPLE_PATH, human_labels,
)

SEED = 42


def load_gold() -> pd.DataFrame:
    """Gold notices with final labels (the recheck wins over the first label) and weights."""
    gold = pd.read_csv(SAMPLE_PATH)
    gold["gold"] = gold["sol_key"].map({**human_labels(GOLD_LABELS_PATH), **human_labels(RECHECK_LABELS_PATH)})
    if gold["gold"].isna().any():
        raise SystemExit("Some gold notices have no label yet.")
    gold["weight"] = gold["stratum_size"] / gold["sampled"]
    return gold


def recall_precision_f2(real: np.ndarray, flagged: np.ndarray, weight: np.ndarray) -> tuple[float, float, float]:
    tp = weight[real & flagged].sum()
    recall = tp / max(weight[real].sum(), 1e-12)
    precision = tp / max(weight[flagged].sum(), 1e-12)
    f2 = 5 * precision * recall / max(4 * precision + recall, 1e-12)  # F2: recall counts more
    return recall, precision, f2


def score(gold: pd.DataFrame, predicted: pd.Series, n_boot: int = 1000) -> dict:
    """Metrics with 95% ranges. `predicted` holds one label per gold row, in the same order."""
    real = (gold["gold"] != NO).to_numpy()
    flagged = (predicted != NO).to_numpy()
    weight = gold["weight"].to_numpy()
    r, p, f2 = recall_precision_f2(real, flagged, weight)
    # Bootstrap: re-draw the gold set many times, group by group, to see how much luck matters.
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(gold["stratum"] == s) for s in sorted(gold["stratum"].unique())]
    draws = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(g, len(g)) for g in groups])
        draws.append(recall_precision_f2(real[i], flagged[i], weight[i]))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    hit = real & flagged
    same_type = (gold["gold"].to_numpy() == predicted.to_numpy())[hit].mean() if hit.any() else float("nan")
    return {
        "recall": r, "recall_low": low[0], "recall_high": high[0],
        "precision": p, "precision_low": low[1], "precision_high": high[1],
        "f2": f2, "f2_low": low[2], "f2_high": high[2],
        "found": int(hit.sum()), "missed": int((real & ~flagged).sum()),
        "false_alarms": int((~real & flagged).sum()), "type_correct": same_type,
    }
