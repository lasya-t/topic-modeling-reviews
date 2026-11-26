"""python -m topics [--sweep]"""
import argparse
import logging
import time

import numpy as np

from topics.data import make_reviews
from topics.evaluate import match_topics
from topics.models import Lda, Nmf, coherence
from topics.select_k import sweep

logging.getLogger("gensim").setLevel(logging.ERROR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true", help="also sweep k=4..12 (a few minutes)")
    args = ap.parse_args()
    texts, labels = make_reviews()
    print(f"reviews={len(texts)}  planted topics=8  example: {texts[0]}")
    for cls in (Lda, Nmf):
        t = time.perf_counter()
        m = cls(8)
        r = match_topics(m.fit(texts), labels)
        secs = time.perf_counter() - t
        accs = [match_topics(cls(8, seed=s).fit(texts), labels)["accuracy"] for s in range(5)]
        print(f"\n== {cls.name} k=8: accuracy {r['accuracy']}  NMI {r['nmi']}  ARI {r['ari']}  "
              f"NPMI {coherence(m):.3f}  fit {secs:.1f}s  | accuracy over 5 seeds "
              f"{np.mean(accs):.3f} ± {np.std(accs):.3f}")
        print("   recall per planted topic:", r["per_topic_recall"])
        for i, words in enumerate(m.top_words(6)):
            print(f"   topic {i} -> {r['mapping'].get(i, 'unmatched'):9s} {' '.join(words)}")
    if args.sweep:
        print("\n== choosing k (mean of 3 seeds)")
        df = sweep(texts, labels)
        print(df.to_string())
        for name in ("lda", "nmf"):
            d = df.loc[name]
            print(f"{name}: best k by NPMI {d.c_npmi.idxmax()}, by c_v {d.c_v.idxmax()}, "
                  f"by agreement with truth {d.nmi_vs_truth.idxmax()}")


if __name__ == "__main__":
    main()
