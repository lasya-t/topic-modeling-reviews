"""Does topic coherence point at the true number of topics (8)?"""
from __future__ import annotations

import pandas as pd

from topics.evaluate import match_topics
from topics.models import Lda, Nmf, coherence


def sweep(texts, labels, ks=range(4, 13), seeds=(0, 1, 2)) -> pd.DataFrame:
    rows = []
    for cls in (Lda, Nmf):
        for k in ks:
            for s in seeds:
                m = cls(k, seed=s)
                dt = m.fit(texts)
                r = match_topics(dt, labels)
                rows.append({"model": cls.name, "k": k, "seed": s, "c_npmi": coherence(m, "c_npmi"),
                             "c_v": coherence(m, "c_v"), "nmi_vs_truth": r["nmi"]})
    return pd.DataFrame(rows).groupby(["model", "k"])[["c_npmi", "c_v", "nmi_vs_truth"]].mean().round(3)
