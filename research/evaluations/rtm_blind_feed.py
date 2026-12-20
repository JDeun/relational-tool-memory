"""R6023. Fit sign reliabilities only from adjudicated histories and seal every possible reply."""

import json

import numpy as np
import rtm_blind_observe as obs

d = obs.d
REG = obs.text.REG
DEST = d.file(6023, "blind-feed")
SIGNS = np.array([-1, 1])


def learn(past, signal, truth):
    for x in (past, signal, truth):
        if x.shape != (48, 16) or not np.isin(x, SIGNS).all():
            raise ValueError("Expected 48 independent histories of 16 audits")
    same = past == signal
    selected = np.stack([~same, same], axis=1)
    totals = selected.sum(-1)
    hits = (selected & (signal == truth)[:, None, :]).sum(-1)
    cond = (2 * hits - totals) / (totals + 2)
    m = SIGNS[None, :, None]
    b = SIGNS[None, None, :]
    learned = cond[:, (m[0] == b[0]).astype(int)] * b
    prior = (past * truth).sum(-1)[:, None, None] * m / 18
    check = (signal * truth).sum(-1)[:, None, None] * b / 18
    odds = (prior + check) / (1 + prior * check)
    return np.stack(np.broadcast_arrays(learned, odds, check, prior), -1)


def features(est):
    # Each history gets four entries: memory sign then displayed event sign.
    stats = est[..., 0].transpose(2, 0, 1)
    a = np.repeat(stats.reshape(2, 96), 2, axis=1)
    b = np.broadcast_to(np.tile(SIGNS, 96), a.shape)
    return np.stack([a, b], -1)


def report():
    rows = d.io.load(obs.DEST, d.PINS[6022])
    base = d.io.load(obs.prior.DEST, d.PINS[6005])
    old = json.loads(obs.prior.DEST.read_text())
    result = {"prompts": base["prompts"]}
    for i, name in enumerate(d.feed.MODELS):
        score = learn(rows["past"][i], rows["signal"], rows["truth"])
        result[name + "_directions"] = base[name + "_directions"]
        result[name + "_axes"] = features(score)
        result[name + "_estimate"] = score
    return {
        "run": 6023,
        "registration": REG,
        "sources": [d.PINS[6005], d.PINS[6022]],
        "models": d.feed.MODELS,
        "revisions": old["revisions"],
        "layout": "Estimate: shuffled history, memory sign, inspection sign, conditional/odds/inspection/memory. Axes: inspection, history-memory-event combination, role and event. No target labels.",
    }, result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
