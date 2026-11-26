import numpy as np

from topics.data import TOPICS, make_reviews
from topics.evaluate import match_topics
from topics.models import Lda, Nmf, coherence, tokenize

TEXTS, LABELS = make_reviews(1500, seed=3)


def test_tokenize_drops_stop_words_and_punctuation():
    assert tokenize("The app keeps crashing, honestly!") == ["app", "keeps", "crashing"]


def test_every_topic_is_planted():
    assert set(LABELS) == set(TOPICS)


def test_matching_is_perfect_for_a_relabelled_truth():
    names = sorted(set(LABELS))
    perm = {n: (i * 3) % len(names) for i, n in enumerate(names)}  # topic ids in a scrambled order
    dt = np.eye(len(names))[[perm[l] for l in LABELS]]
    r = match_topics(dt, LABELS)
    assert r["accuracy"] == 1.0 and r["nmi"] == 1.0


def test_nmf_recovers_most_topics():
    r = match_topics(Nmf(8).fit(TEXTS), LABELS)
    assert r["accuracy"] > 0.7


def test_lda_runs_and_rows_are_distributions():
    m = Lda(8, passes=2)
    dt = m.fit(TEXTS)
    assert dt.shape == (1500, 8) and np.allclose(dt.sum(axis=1), 1, atol=1e-3)
    assert -1 <= coherence(m) <= 1
