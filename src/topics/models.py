"""LDA (gensim, on counts) and NMF (scikit-learn, on TF-IDF) behind one interface."""
from __future__ import annotations

import re

import numpy as np
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

STOP = set(ENGLISH_STOP_WORDS) | {"ve", "ll", "just", "really", "overall", "honestly"}


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


class TopicModel:
    """fit(texts) -> doc_topic matrix (rows sum to 1) and top words per topic."""
    name = "base"

    def top_words(self, n: int = 8) -> list[list[str]]:
        raise NotImplementedError


class Lda(TopicModel):
    name = "lda"

    def __init__(self, k: int, seed: int = 0, passes: int = 10):
        self.k, self.seed, self.passes = k, seed, passes

    def fit(self, texts: list[str]) -> np.ndarray:
        self.docs = [tokenize(t) for t in texts]
        self.dictionary = Dictionary(self.docs)
        self.dictionary.filter_extremes(no_below=5, no_above=0.5)
        corpus = [self.dictionary.doc2bow(d) for d in self.docs]
        self.model = LdaModel(corpus, num_topics=self.k, id2word=self.dictionary, passes=self.passes,
                              random_state=self.seed, alpha="auto", eta="auto")
        dt = np.zeros((len(corpus), self.k))
        for i, bow in enumerate(corpus):
            for t, p in self.model.get_document_topics(bow, minimum_probability=0):
                dt[i, t] = p
        return dt

    def top_words(self, n: int = 8) -> list[list[str]]:
        return [[w for w, _ in self.model.show_topic(t, n)] for t in range(self.k)]


class Nmf(TopicModel):
    name = "nmf"

    def __init__(self, k: int, seed: int = 0):
        self.k, self.seed = k, seed

    def fit(self, texts: list[str]) -> np.ndarray:
        self.docs = [tokenize(t) for t in texts]
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, min_df=5, max_df=0.5, token_pattern=None)
        X = self.vec.fit_transform(texts)
        self.model = NMF(self.k, init="nndsvda", random_state=self.seed, max_iter=400)
        W = self.model.fit_transform(X)
        return W / np.clip(W.sum(axis=1, keepdims=True), 1e-12, None)

    def top_words(self, n: int = 8) -> list[list[str]]:
        vocab = self.vec.get_feature_names_out()
        return [[vocab[i] for i in comp.argsort()[::-1][:n]] for comp in self.model.components_]


def coherence(model: TopicModel, measure: str = "c_npmi", n: int = 8) -> float:
    """Topic coherence of the top words, measured on the same corpus (no external reference available)."""
    dictionary = Dictionary(model.docs)
    cm = CoherenceModel(topics=model.top_words(n), texts=model.docs, dictionary=dictionary, coherence=measure,
                        processes=1)
    return float(cm.get_coherence())
