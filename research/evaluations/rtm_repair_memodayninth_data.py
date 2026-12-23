"""R9134. Value an optional last probe by the risk change across all 32 sites."""

from math import comb

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaybeliefline_data as table
from rtm_prefix_locks import PINS

REG = "abb36c74c9b4f55d9bdf79288f4cf08374373aef"
NAMES = ("data", "policy", "score", "verify")
ARMS = ("stop", "best", "uncertain", "first", "selective")


def file(n, label):
    if n not in range(9134, 9138) or label != NAMES[n - 9134]:
        raise ValueError("Unexpected probe stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayninth-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9134]), PINS[n])


def build(prior):
    line = (np.arange(32)[None] >= np.arange(1, 33)[:, None]).astype(np.int8)
    line = np.concatenate([line, 1 - line])
    exception = (line[:, None, :] ^ np.eye(32, dtype=np.int8)).reshape(-1, 32)
    after = np.zeros((256, 32, 2, 32))
    gain = np.full((256, 32), -1.0)
    choice = np.empty((256, 4), int)
    shuffled = []
    for count in range(10):
        indices = np.arange(count, 24 + count)
        mass = np.array(
            [
                (1 if i in (0, 32) else 2) * comb(23, i - count) / (64 * comb(32, i))
                for i in indices
            ]
        )
        shuffled.append((mass.sum(), mass @ (indices - count) / 23))
    for i, (rank, bits, p) in enumerate(
        zip(prior["ranks"], prior["bits"], prior["posterior"], strict=True)
    ):
        valid = np.setdiff1d(np.arange(32), rank)
        states = [x[np.all(x[:, rank] == bits, axis=1)] for x in (line, exception)]
        risk = np.minimum(p, 1 - p).sum()
        for j in valid:
            cost = 0.0
            for y, weight in enumerate((1 - p[j], p[j])):
                mass, joint = shuffled[int(bits.sum()) + y]
                num = np.full(32, joint)
                for rows, denom in zip(states, (64, 2048), strict=True):
                    match = rows[rows[:, j] == y]
                    mass += len(match) / denom
                    num += match.sum(0) / denom
                post = num / mass
                post[rank] = bits
                post[j] = y
                after[i, j, y] = post
                cost += weight * np.minimum(post, 1 - post).sum()
            gain[i, j] = risk - cost
        best = int(np.round(gain[i], 12).argmax())
        near = valid[np.abs(np.round(p[valid], 12) - 0.5).round(12).argmin()]
        choice[i] = [
            best,
            near,
            valid[0],
            best if round(gain[i, best], 12) > 0.5 else -1,
        ]
    return {"after": after, "gain": gain, "choice": choice}


def report():
    return {
        "run": 9134,
        "registration": REG,
        "sources": [PINS[9128]],
        "arms": ARMS,
        "layout": "By transcript and rank: expected error reduction (-1 for previously queried ranks), P(change) after observing 0 or 1. Last four arms' next ranks. Selective -1 means stop at eight.",
    }, build(table.read(9128))


if __name__ == "__main__":
    io.save(file(9134, "data"), *report())
