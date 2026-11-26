"""Compare discovered topics with the planted ones."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def match_topics(doc_topic: np.ndarray, labels: list[str]) -> dict:
    """Assign each discovered topic to at most one planted topic (Hungarian on the confusion matrix)."""
    pred = doc_topic.argmax(axis=1)
    names = sorted(set(labels))
    conf = pd.crosstab(pd.Series(labels, name="planted"), pd.Series(pred, name="found")).reindex(names)
    rows, cols = linear_sum_assignment(-conf.to_numpy())
    mapping = {conf.columns[c]: conf.index[r] for r, c in zip(rows, cols)}
    mapped = [mapping.get(p, "unmatched") for p in pred]
    per_topic = {n: round(float(np.mean([m == n for m, l in zip(mapped, labels) if l == n])), 3) for n in names}
    return {"accuracy": round(float(np.mean([m == l for m, l in zip(mapped, labels)])), 3),
            "nmi": round(normalized_mutual_info_score(labels, pred), 3),
            "ari": round(adjusted_rand_score(labels, pred), 3),
            "per_topic_recall": per_topic, "mapping": mapping}
