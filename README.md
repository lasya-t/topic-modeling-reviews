# topic-modeling-reviews

Topic modeling on customer reviews of a mobile carrier. It compares LDA (gensim, on word counts) with NMF
(scikit-learn, on TF-IDF). The reviews are generated with **8 planted topics**, so each model can be graded
on whether it finds them, not just on how plausible its word lists look. It also tests whether topic
coherence can choose the number of topics.

I'd planned to include BERTopic, but its embedding models download from Hugging Face, which this build
environment couldn't reach. It's the natural next comparison.

## Data

4,000 short reviews like *"Every single day, the app keeps crashing, password reset email never comes,
thinking of leaving."*

- 8 topics: coverage, billing, support, speed, device, roaming, app, plans. Each has 7–8 phrases.
- Topic sizes differ: billing has 765 reviews, roaming only 194.
- 30% of reviews borrow a phrase from a second topic. Every review also has filler and a sentiment phrase.
- Topics share words on purpose: "data" appears in speed, roaming and app phrases, and "phone" in several.

## Results (`PYTHONPATH=src python -m topics --sweep`)

Discovered topics are matched one-to-one to planted topics with the Hungarian algorithm on the confusion
matrix. A review counts as correct if its dominant topic maps to its main planted topic.

| k = 8 | Accuracy | NMI | ARI | NPMI coherence | Fit time | Accuracy over 5 seeds |
|---|---|---|---|---|---|---|
| LDA | 0.646 | 0.614 | 0.494 | 0.236 | 4.6 s | 0.734 ± 0.061 |
| **NMF** | **0.818** | **0.753** | **0.734** | **0.406** | **0.1 s** | **0.816 ± 0.004** |

- **NMF wins on short texts, and it's consistent.** Its top words read like the planted topics: *charged
  card autopay wrong twice*, *signal coverage calls rural weak*. LDA mixes topics. One of its topics is *hold
  speeds customer slow waited*, which blends support and speed, and its support recall is 0.01. With only
  about 10 content words per review, LDA's word co-occurrence estimates are thin. Raising LDA from 10 to 30
  passes only moved accuracy from 0.646 to 0.666.
- **LDA's answer depends on the seed.** Across 5 seeds its accuracy ran from 0.646 to 0.789. NMF, with
  `nndsvda` initialisation, stayed between 0.808 and 0.818.
- **Small topics get absorbed.** NMF found every large topic at over 0.93 recall, but used its eighth topic
  for a billing sub-theme (*prorated, promo credit missing*) instead of roaming, the smallest topic
  (0.155 recall). Topic models allocate topics by how much text they explain, not by how much the business
  cares about them.

### Choosing k

Mean of 3 seeds for k = 4…12:

| | Best k by NPMI | Best k by c_v | Best k by agreement with the truth |
|---|---|---|---|
| LDA | 11 | 11 | 9 |
| NMF | 8 | 7 | 7 |

The true k is 8. For NMF, NPMI happens to peak at 8, but the curve is nearly flat from 7 to 10 (0.402 to
0.410). For LDA, coherence keeps rising until k = 11. Coherence is useful for ruling out a bad k (k = 4 is
clearly worse for both), but it doesn't find the "true" number. In practice k is chosen by reading the
topics and asking whether they're useful.

## Run

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m topics            # k = 8 comparison, ~1 minute
PYTHONPATH=src python -m topics --sweep    # adds the k sweep, a few minutes
pytest -q
```
