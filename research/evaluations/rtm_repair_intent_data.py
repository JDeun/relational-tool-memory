"""R6480. Match apply and report questions on the same bilingual tickets."""

import re

import numpy as np
import rtm_repair_routing_data as previous
from rtm_repair_intent_text import HELD
from rtm_repair_intent_train import TRAIN

PINS = previous.PINS
io = previous.io
REG = "89dcd79eb30c4bb3dee96f6cb950e93234a36733"
SEED = 648001
ASK = previous.prior_data.EARLY


def file(n, tag):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-intent-{tag}.json"


DEST = file(6480, "data")


def language(sentence):
    return int(bool(re.search("[가-힣]", sentence)))


def prepare(rows, phrases, rng):
    pairs = []
    for lang in range(2):
        ids = [i for i, txt in enumerate(rows[:, 0]) if language(txt) == lang]
        if len(ids) != 24:
            raise ValueError("Unbalanced languages")
        rng.shuffle(ids)
        for j, i in enumerate(ids):
            f = lang * 6 + j % 6
            for action, question in zip((1, -1), phrases[f], strict=True):
                if language(question) != lang or "\n" in question:
                    raise ValueError("Language mismatch or multiline cue")
                q = previous.prior_data.replace(rows[i], ASK, question)
                pairs.append((tuple(q), i, f, action))
    rng.shuffle(pairs)
    x, i, f, y = zip(*pairs, strict=True)
    return {
        "text": np.array(x),
        "index": np.array(i),
        "pair": np.array(f),
        "target": np.array(y),
    }


def report():
    if (
        np.shape([TRAIN, HELD]) != (2, 12, 2)
        or len({s.casefold().strip() for s in np.asarray([TRAIN, HELD]).flat}) != 48
    ):
        raise ValueError("Training and evaluation questions must be disjoint")
    a = io.load(previous.prior_data.DEST, PINS[6428])
    b = io.load(previous.DEST, PINS[6462])
    rng = np.random.default_rng(SEED)
    train = prepare(a["current"], TRAIN, rng)
    test = prepare(b["current"], HELD, rng)
    if len(set(train["text"].flat) | set(test["text"].flat)) != 384:
        raise ValueError("Repeated prompt")
    return {
        "run": 6480,
        "registration": REG,
        "sources": [PINS[k] for k in (6428, 6462)],
        "seed": SEED,
        "layout": "Development and held questions in independently shuffled order. Two option orders. Test only retains prompts and ticket index to retrieve its canonical baseline.",
    }, {
        **{"train_" + k: v for k, v in train.items()},
        "text": test["text"],
        "index": test["index"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
