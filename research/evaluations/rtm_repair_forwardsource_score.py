"""R7379. Predict the more reliable source from seven other operation pairs."""

import numpy as np
import rtm_repair_forwardsource_policy as p

io, PINS, src = p.io, p.PINS, p.src
LOCK = "7240b06a028da47a200bc7ab64426ed805553ddebcd99e6c9e72366900855bf3"
COMMIT = "484d7fca3f0380f219d20760fd8b89af9c3121a4"
DEST = p.file(7379, "score")
EPS = 1e-12


def pick(agree, choose):
    # Check directions using the actual two inputs in each language slot.
    result = np.empty((3, 2, 8))
    for c, copy in enumerate((0.0, 0.5, 1.0)):
        for e, (_, q) in enumerate(p.RATES):
            first = np.array([q, 1 - q])
            joint = (1 - copy) * np.outer(first, first) + copy * np.diag(first)
            paired = (joint + joint[::-1, ::-1]) / 2
            rate = (agree * paired).sum((1, 2)).reshape(8, 2).mean(1)
            for g in range(8):
                law = [1.0]
                for prob in np.delete(rate, g):
                    law = np.convolve(law, [1 - prob, prob])
                result[c, e, g] = np.dot(choose, law)
    if not np.allclose(result, result[:, :, :1], rtol=0, atol=EPS):
        raise ValueError("Unbalanced probe coverage")
    return result[:, :, 0]


def local(index, truth, f):
    decoded = np.broadcast_to(f["direct"], f["inside"].shape)
    votes = np.stack((f["inside"], decoded), -1)
    rows = np.eye(8)[index[:, 0]] / 16
    h, q = p.RATES.T
    past = np.stack((0.75 * h, 0.75 * (1 - h), np.full(2, 0.125), np.full(2, 0.125)), 1)
    dist = past[:, :, None] * np.stack((q, 1 - q), 1)[:, None, :]
    weights = np.stack((dist, dist[:, [1, 0, 3, 2], ::-1]), axis=1) / 2
    scores = 0.5 + 0.5 * np.einsum(
        "ewhr,mthrjk,wt,tg->megjk", weights, votes, truth, rows, optimize=True
    )
    disabled = 0.5 + 0.25 * np.einsum(
        "mt,wt,tg->mg", f["off"], truth, rows, optimize=True
    )
    return scores, disabled


def gates(g, passed):
    ref = g[..., [0, 1, 2, 4, 5]]
    diff = g[..., 3:4] - ref
    avg = diff.mean((2, 3))
    env = diff.mean(3)
    one = (8 * avg[:, :, None] - diff.mean(2)) / 7
    ok = (
        (avg >= np.array([0.03, 0.03, 0.03, 0.01, 0.03]) - EPS)
        & (one.min(2) > EPS)
        & passed[:, None, None]
    )
    return {
        "gaps": env,
        "priority": ok[..., :3].all(-1) & (env[..., 2].min(-1) >= 0.01 - EPS),
        "internal": ok[..., 3:].all(-1),
    }


def evaluate(index, truth, f):
    source = pick(f["agree"], f["choose"])
    scores, disabled = local(index, truth, f)
    old, new = np.moveaxis(scores, 3, 0)
    mixed = old[:, None] + source[None, :, :, None, None] * (new - old)[:, None]
    g = np.stack(
        np.broadcast_arrays(
            old[:, None, ..., 0],
            new[:, None, ..., 0],
            0.5 * (old + new)[:, None, ..., 0],
            mixed[..., 0],
            mixed[..., 1],
            disabled[:, None, None, :],
        ),
        -1,
    )
    return {"groups": g, "source": source, **gates(g, f["passed"])}


def inputs():
    if LOCK != PINS[7378]:
        raise ValueError("Changed decisions")
    d = io.load(src.DEST, PINS[7369])
    return d["index"], d["truth"], io.load(p.DEST, LOCK)


def report():
    return {
        "run": 7379,
        "registration": p.REG,
        "sources": [PINS[7369], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Groups by model, copy probability, environment, operation, method. Consensus unless split, follow inspection, equal mix, peer choice, peer direct, off. Source probability of following the inspection policy by copy rate and environment. Primary gates use copy rate zero.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
