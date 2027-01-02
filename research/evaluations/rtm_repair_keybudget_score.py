"""R7409. Paired item scores for two model calls, without pooling four calls."""

import numpy as np
import rtm_repair_keybudget_policy as p
from rtm_repair_keycluster_score import holm
from rtm_repair_keyuse_score import end_to_end

io, PINS, src = p.io, p.PINS, p.src
LOCK = "7b045573dce457085261c97ff8648e16732d37c7c321a27886a788e9f47ed6d4"
COMMIT = "6241c59378b125ce723e5bbc322eb1fb98cbd6a3"
DEST = p.file(7409, "score")


def tail(delta):
    if delta.shape != (32,) or delta.dtype.kind not in "iu" or abs(delta).max() > 32:
        raise ValueError("Expected 32 item differences in half-credit units")
    mass = np.ones(1, np.int64)
    for x in abs(delta):
        size = int(2 * x)
        kernel = np.zeros(size + 1, np.int64)
        kernel[0] += 1
        kernel[-1] += 1
        mass = np.convolve(mass, kernel)
    return mass[abs(delta).sum() + delta.sum() :].sum()


def assess(route, policy):
    votes = policy["votes"]
    if votes.shape != (2, 128, 2, 2, 6) or not np.isin(votes, [-1, 0, 1]).all():
        raise ValueError("Incomplete paired decisions")
    target = (1 - 2 * route[64::2, 2, None].astype(int)) * np.array([1, -1])
    x = (1 + votes * target[None, :, None, :, None]).reshape(2, 32, 2, 2, 2, 2, 6)
    score = x.sum((2, 3, 4, 5))
    by_language = x.mean((1, 3, 4, 5)) / 2
    by_display = x.mean((1, 2, 3, 5)) / 2
    diff = score[..., :1] - score[..., 1:]
    count = np.apply_along_axis(tail, 1, diff)
    adjusted = holm(count / 2**32)
    gap = diff.mean(1) / 32
    valid = (
        policy["passed"][:, None]
        & (gap >= policy["threshold"] - 1e-12)
        & ((diff.sum(1)[:, None] - diff).min(1) > 0)
        & (adjusted <= 0.05)
    )
    for rates in (by_language, by_display):
        valid[:, 0] &= (rates[..., 0] > rates[..., 1]).all(1)
    return {
        "points": score,
        "language": by_language,
        "display": by_display,
        "gaps": gap,
        "exceed": count,
        "adjusted": adjusted,
        "valid": valid,
        "internal": valid.all(1),
    }


def inputs():
    if LOCK != PINS[7408]:
        raise ValueError("Changed two-call decisions")
    return (
        io.load(src.DEST, PINS[7399])["route"],
        io.load(p.DEST, LOCK),
        io.load(src.prior.DEST, PINS[7369])["truth"],
        io.load(p.base.DEST, PINS[7402]),
    )


def evaluate(route, z, truth, prev):
    # Average decisions after each sign was taken, never the two displays' logits.
    v = z["votes"].mean(2)

    def channel(y):
        if y.shape != (2, 128, 2, 5):
            raise ValueError("Expected evaluation events only")
        return end_to_end(route, truth, y, prev["cross"], prev["allow"])

    first = channel(v[..., :5])
    end = np.concatenate([first, channel(v[..., 1:])[..., -1:]], -1)
    return {**assess(route, z), "end": end}


def report():
    return {
        "run": 7409,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7369, 7399, 7402, 7408)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Per item points out of 32. Language and display accuracy. Gaps and exact tails compare key contrast copy to display contrast copy, key contrast number and name, ridge, display contrast name. End by model, environment, trust policy, language and method.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
