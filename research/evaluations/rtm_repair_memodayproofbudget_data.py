"""R9070. Retrieve accepted cases on a disjoint history to estimate provenance risk."""

from itertools import pairwise

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaycenterbank_data as old
import rtm_repair_memodayreroute_data as prior
from rtm_prefix_locks import PINS

REG = "6a304b9f4642587d8de59acf403534be28fd6045"
NAMES = ("data", "fit", "policy", "score", "verify")
METHODS = ("learned", "lowDice", "mostUsed", "random", "noCheck")


def file(n, label):
    if n not in range(9070, 9075) or NAMES[n - 9070] != label:
        raise ValueError("Bad step")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayproofbudget-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9070]), PINS[n])


def grams(*lines):
    out = set()
    for s in lines:
        clean = "".join(c for c in s.lower() if c.isalnum())
        out.update(pairwise(clean))
    return out


def select(score, valid):
    indices = score.argsort(-1)
    row = np.arange(len(score))
    best = indices[:, -1]
    high = score[row, best]
    margin = high - score[row, indices[:, -2]]
    return np.where((high >= 0.2) & (margin >= 0.1) & valid[best], best, -1), margin


def features(obs, raw, extra, previous, plan):
    centers = np.concatenate([raw["pairs"], previous["pairs"]]).astype(float).mean(1)
    refs = np.concatenate([raw["refs"], previous["refs"]])
    valid = refs[:, 0] > refs[:, 1]
    stored = [
        grams(q, *pair)
        for o in (obs, extra)
        for q, pair in zip(
            o["memory"] if "memory" in o else o["questions"], o["refs"], strict=True
        )
    ]
    phases = len(plan["address"])
    chosen = np.empty((phases, 64, 4), dtype=np.int64)
    x = np.zeros((*chosen.shape, 5))
    for i in range(64):
        query = [grams(obs["questions"][i], r) for r in obs["reports"][i]]
        word = np.array(
            [[2 * len(a & b) / max(1, len(a) + len(b)) for b in stored] for a in query]
        )
        for phase in range(phases):
            ids = plan["pools"][phase, i]
            assigned = plan["address"][phase, i]
            if len(np.unique(ids)) != 32 or assigned not in ids:
                raise ValueError("Invalid search candidates")
            v = centers[ids]
            mean = v.mean(0)
            u = raw["states"][i].astype(float) - mean
            c = v - mean
            cos = (u @ c.T) / np.maximum(
                np.linalg.norm(u, axis=1)[:, None] * np.linalg.norm(c, axis=1), 1e-24
            )
            bonus = 0.05 * (ids == assigned)
            dice = word[:, ids]
            pick, gap = select(cos + 0.75 * dice + bonus, valid[ids])
            lexical, _ = select(dice + bonus, valid[ids])
            chosen[phase, i] = np.where(pick < 0, -1, ids[pick])
            for j in np.flatnonzero(pick >= 0):
                key = pick[j]
                x[phase, i, j] = [
                    dice[j, key],
                    cos[j, key],
                    gap[j],
                    ids[key] == assigned,
                    key == lexical[j],
                ]
    return chosen, x


def report():
    plan = prior.read(9056)
    address = plan["address"][[0, 1, 1]]
    pools = np.tile(plan["pools"][-1], (3, 1, 1))
    missing = np.flatnonzero(address[1] != address[0])
    pools[2, missing, missing // 2] += 64
    ids, x = features(
        prior.read(9055),
        prior.read(9057),
        old.read(9031),
        old.read(9033),
        {"pools": pools, "address": address},
    )
    active = ids >= 0
    wrong = active & (ids != np.arange(64)[:, None])
    return {
        "run": 9070,
        "registration": REG,
        "sources": [PINS[n] for n in (9031, 9033, 9055, 9056, 9057)],
        "layout": "Development only, prior paraphrases and older distractors. Features Dice, centered cosine, gap, assigned and lexical agreement. Membership labels are never report labels.",
    }, {"ids": ids, "features": x, "wrong": wrong}


if __name__ == "__main__":
    io.save(file(9070, "data"), *report())
