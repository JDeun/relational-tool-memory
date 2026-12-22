"""R8225. Seven-state generalization of scalar learners and matched controls."""

import numpy as np
import rtm_repair_memotutor_policy as p
from rtm_repair_memodispute_score import outcomes

LOCK = "8798d3aa97e4fcceff6c23b7092a0f49a52f13197f33067e5ae92381948f8c8c"
COMMIT = "f675ca17967dc9562aecdc79f4a4f4a69a605546"
io, PINS = p.io, p.PINS
DEST = p.file(8225, "score")


def comparators(actions, reply):
    actual = outcomes(actions, reply)
    return np.concatenate([actual[..., :1], actual[..., 9:33]], -1)


def gaps(rates):
    # First 12 columns are four learners by three reply conditions.
    best = rates[..., 13:].max(axis=-1, keepdims=True)
    return rates[..., 9:10] - np.concatenate(
        (rates[..., [0, 3, 6, 10, 11, 12]], best), axis=-1
    )


def compute(logits, reply, target, keep, group, baseline):
    if logits.shape != (2, 5, 4, 128, 3, 8) or not np.isfinite(logits).all():
        raise ValueError("Invalid action logits")
    choices = np.stack((1 + reply, np.zeros_like(reply), 2 - reply), axis=-1).astype(
        int
    )
    active = np.take_along_axis(logits > 0, choices[:, None, None, :, :, None], axis=4)
    ok = active == target[None, None, None, :, None, :]
    wins = (ok | ~keep[:, None, None, :, None, :]).all(-1)
    by_word = wins.mean(1).transpose(0, 2, 1, 3).reshape(2, 128, 12)
    alt = ((baseline == target[None, :, :, None]) | ~keep[..., None]).all(2)
    data = np.concatenate((by_word, alt), axis=2)
    overall = data.mean(1)
    delta = gaps(overall)
    grouped = data[:, np.argsort(group)].reshape(2, 16, 8, 37).mean(axis=2)
    draws = np.random.default_rng(822404).integers(8, size=(4096, 2, 8))
    draws[:, 1] += 8
    weights = np.zeros((4096, 16))
    np.add.at(weights, (np.arange(4096)[:, None], draws.reshape(4096, -1)), 1 / 16)
    ci = np.quantile(gaps(weights @ grouped), [0.025, 0.975], axis=1).transpose(1, 2, 0)
    good = (delta + 1e-14 >= [0.02, 0.02, 0.02, 0.05, 0.05, 0.02, 0.02]) & (
        ci[..., 0] > 0
    )
    return {
        "rate": overall[:, :12].reshape(2, 4, 3),
        "delta": delta,
        "interval": ci,
        "improved": good[:, :3].all(1),
        "usesReply": good[:, 3:5].all(1),
        "ahead": good[:, 5:].all(1),
        "perSeed": wins.sum(3),
        "controls": overall[:, 12:],
    }


def report():
    if PINS.get(8224) != LOCK:
        raise ValueError("Unfrozen predictions")
    h = io.load(p.DEST, LOCK)
    c = io.load(p.p.file(8218, "policy"), PINS[8218])
    z = io.load(p.p.file(8219, "score"), PINS[8219])
    base = comparators(c["actions"], z["reply"])
    return {
        "run": 8225,
        "commit": COMMIT,
        "freeze": LOCK,
        "sources": [PINS[8218], PINS[8219], LOCK],
        "registration": p.REG,
        "layout": "Success for five initializations, four supervision settings and true, hidden and inverted confirmations. Compare to internal path and 24 direct readers.",
    }, compute(h["logits"], z["reply"], z["target"], z["keep"], z["group"], base)


if __name__ == "__main__":
    io.save(DEST, *report())
