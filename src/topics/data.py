"""Synthetic customer reviews of a mobile carrier with 8 planted topics.

Each review mixes one main topic (sometimes two), generic filler and sentiment. Phrases share many words
across topics on purpose ("phone", "app", "service"), so topics aren't trivially separable.
"""
from __future__ import annotations

import random

TOPICS = {
    "coverage": ["no signal in my basement", "dropped calls every time I drive on the highway",
                 "coverage is weak in rural areas", "one bar of signal at home", "calls drop near the tunnel",
                 "service dead zone downtown", "signal strength is terrible indoors", "lost coverage hiking"],
    "billing": ["charged twice this month", "my bill went up without notice", "hidden fees on the invoice",
                "autopay charged the wrong card", "refund for the overcharge never arrived",
                "the bill shows a late fee I never owed", "prorated charges make no sense", "promo credit missing"],
    "support": ["waited two hours on hold", "the agent transferred me five times", "chat support closed my ticket",
                "nobody called me back", "the rep was rude and unhelpful", "support fixed it in ten minutes",
                "store manager escalated my case", "customer service kept me on hold forever"],
    "speed": ["5g speeds are amazing", "internet is slow at night", "download speed dropped after the update",
              "streaming buffers constantly", "data speed throttled after twenty gigs", "fast speeds downtown",
              "hotspot speed is too slow for work", "latency is bad for gaming"],
    "device": ["battery drains in a few hours", "the new phone overheats", "screen cracked after a week",
               "trade in value for my old phone was low", "phone shipped with a broken camera",
               "the device keeps restarting", "eSIM activation failed on the new phone", "charger stopped working"],
    "roaming": ["international roaming cost a fortune", "travel pass worked great in Europe",
                "no data abroad even with the travel plan", "roaming charges after my trip to Mexico",
                "texting from Canada was free", "international calls are expensive", "passport plan saved money"],
    "app": ["the app keeps crashing", "cannot log in to the app", "password reset email never comes",
            "the app shows the wrong data usage", "two factor code never arrives", "app update broke payments",
            "the app is easy to use", "account page will not load"],
    "plans": ["unlimited plan is great value", "switched to a family plan and saved", "plan price increased again",
              "the prepaid plan is cheap", "added a line for my son", "streaming perks included in the plan",
              "downgraded my plan to save money", "contract terms are confusing"],
}
FILLER = ["I have been a customer for years", "overall", "honestly", "my wife and I", "this month",
          "since I switched", "every single day", "on my phone", "with this carrier", "last week"]
SENTIMENT = ["very disappointed", "really happy", "not impressed", "would recommend", "thinking of leaving",
             "five stars", "one star", "pretty good", "awful experience", "satisfied"]


def make_reviews(n: int = 4000, seed: int = 0, second_topic_rate: float = 0.3) -> tuple[list[str], list[str]]:
    """Returns review texts and each review's main planted topic."""
    rng = random.Random(seed)
    names = list(TOPICS)
    weights = [3, 3, 2.5, 2, 2, 0.8, 1.5, 1.5]  # roaming is a small topic
    texts, labels = [], []
    for _ in range(n):
        main = rng.choices(names, weights)[0]
        parts = rng.sample(TOPICS[main], k=rng.randint(1, 3))
        if rng.random() < second_topic_rate:
            other = rng.choice([t for t in names if t != main])
            parts.append(rng.choice(TOPICS[other]))
        parts += rng.sample(FILLER, k=rng.randint(0, 2)) + [rng.choice(SENTIMENT)]
        rng.shuffle(parts)
        texts.append(", ".join(parts).capitalize() + ".")
        labels.append(main)
    return texts, labels
