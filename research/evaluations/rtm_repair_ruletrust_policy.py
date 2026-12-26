"""R7348. Infer when two disagreements warrant correcting both stored names."""

from itertools import product

import numpy as np
import rtm_repair_ruleprobe_data as src
from rtm_repair_ruleprobe_programs import pack, predict

io, PINS = src.io, src.PINS
REG = "314ca25576b736ed3e87739573ab6fa252309b4a"
ENV = np.array(list(product((0.25, 0.5, 0.7, 0.95), (0.05, 0.2, 0.35))))
H = src.STATES[:4]
BINS = np.array([(j, k) for j in range(16) for k in range(16 - j)])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-ruletrust-{label}.json"


DEST = file(7348, "policy")


def match(polarity, results, receipt, observed):
    # Every surviving ordered pair must agree on the name assignment.
    target = polarity[(results == observed).all(1)]
    if not len(target) or (target != target[:1]).any():
        return np.full(4, 3), np.arange(4)
    edits = receipt * H * target[0]
    category = np.where((edits == 1).all(1), 0, np.where((edits == -1).all(1), 1, 2))
    new = H * edits
    aligned = (new[:, None] == H[None]).all(2).argmax(1)
    return category, aligned


def observations(data):
    valid, plan = src.plan(data["historyExample"], data["probes"])
    category = np.empty((16, 4, 2), dtype=np.int8)
    aligned = category.copy()
    for s, (pairs, polarity) in enumerate(valid):
        x = plan["probes"][s, plan["chosen"][s, 2]]
        out = predict(x)[pairs]
        reply = np.array([pack(y) for y in data["observed"][s, 2]])
        receipt = data["receipt"][plan["reindex"][s]]
        for b in range(2):
            category[s, :, b], aligned[s, :, b] = match(
                polarity, out, receipt, reply[::-1] if b else reply
            )
    return category, aligned


def posterior(n):
    p, e = ENV.T
    w = (1 - p) / 3
    likelihood = np.stack((p * (1 - e) + w * e, p * e + w * (1 - e), 2 * w))
    count = np.column_stack([n - BINS.sum(1), BINS])
    count[count[:, 0] < 0] = [n, 0, 0]
    logp = count @ np.log(likelihood)
    value = np.exp(logp - logp.max(1, keepdims=True))
    prob = value / value.sum(-1, keepdims=True)
    return prob, prob @ (w * (1 - e) - p * e)


def plans(category, aligned):
    ok = category != 3
    if not (ok == ok[:, :1, :1]).all():
        raise ValueError("Availability depends on labels")
    usable = ok[:, 0, 0].astype(int)
    n = usable.sum() - usable
    prob, advantage = map(np.stack, zip(*(posterior(k) for k in n), strict=True))
    before = np.arange(4)[None, :, None, None]
    full = aligned[..., None]
    split = category[..., None] == 2
    conflict = category[..., None] == 1
    repair = split | (conflict & (advantage[:, None, None, :] > 1e-12))
    adjusted = np.where(repair, full, before)
    # With p=.7 and e=.2, w*(1-e)=.08 < p*e=.14.
    fixed = np.where(split, full, before)
    state = np.stack(
        np.broadcast_arrays(adjusted, fixed, full, before), axis=-1
    ).astype(np.int8)
    return {
        "bins": BINS,
        "category": category,
        "aligned": aligned,
        "posterior": prob,
        "advantage": advantage,
        "state": state,
    }


def inputs():
    return io.load(src.DEST, PINS[7339])


def report():
    d = inputs()
    return {
        "run": 7348,
        "registration": REG,
        "sources": [PINS[7339]],
        "environments": ENV.tolist(),
        "layout": "Categories agree, both disagree, one disagreement, no unique direction. Bins count other double disagreements and splits. Index state by slot, original history, probe swap, bin and policy (adaptive, fixed, probe, unchanged).",
    }, plans(*observations(d))


if __name__ == "__main__":
    io.save(DEST, *report())
