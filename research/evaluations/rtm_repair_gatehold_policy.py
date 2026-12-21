"""R6738. Fit on instruction examples only and fix all gate choices before grading."""

from collections import Counter

import numpy as np
import rtm_repair_gatehold_data as src
import rtm_repair_routing_probe as probe

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6738, "policy")
GATES = ("ridge", "lexical", "raw", "on", "off")
MODELS = probe.MODELS


def features(packet, index):
    pieces = []
    for field in probe.FIELDS:
        x = packet["ask_" + field].astype(float)
        for z in (x.mean(1), (x[:, 0] - x[:, 1]) / 2):
            pieces.append(probe.unit(z - z[index].mean(0)))
    return probe.unit(np.concatenate(pieces, axis=1))


def evaluate(x, index, y):
    return probe.predict(x, probe.fit(x[index], y))


def lexical(text, index):
    rows = []
    for t in text:
        s = t.casefold()
        rows.append(
            Counter(s[i : i + n] for n in (2, 3, 4) for i in range(len(s) - n + 1))
        )
    vocab = sorted(set().union(*(rows[i] for i in index)))
    return probe.unit(np.asarray([[row[k] for k in vocab] for row in rows], float))


def intent(training, query):
    x = np.concatenate([training[:120], query]).astype(float)
    if x.shape[0] != 888 or not np.isfinite(x).all():
        raise ValueError("Wrong prefix rows")
    x = probe.unit(x - x[:120].mean(0))

    def apply(n):
        w = probe.fit(x[:120], np.r_[np.ones(n), -np.ones(120 - n)])
        return probe.predict(x[120:], w)

    return apply(48), apply(96)


def switch(score, task, index):
    mask = (score[:, index] > 0) & (task[None, :] > 0)
    return np.vstack([mask, np.ones_like(mask[0]), np.zeros_like(mask[0])])


def decisions(a, packet, train, ordinary):
    ix, y = a["trainIndex"], a["trainY"]
    linear = evaluate(features(packet, ix), ix, y)
    char = evaluate(lexical(a["question"], ix), ix, y)
    logits = packet["ask_logits"].astype(float)
    delta = logits[..., 0] - logits[..., 1]
    raw = (delta[:, 0] - delta[:, 1]) / 2
    scores = np.stack([linear, char, raw])
    strength, task = intent(train, packet["middle_mean"])
    if scores.shape != (3, 104) or not np.isfinite(scores).all():
        raise ValueError("Invalid instruction reads")
    return {
        "scores": scores,
        "strength": strength,
        "task": task,
        "active": switch(scores, task, a["row"]).reshape(5, 8, 2, 48),
        "ordinary": switch(scores, ordinary, a["ordinaryIndex"]),
    }


def report():
    a = io.load(src.DEST, PINS[6735])
    records = []
    ids = [6735]
    for j, name in enumerate(MODELS):
        p = io.load(src.file(6736 + j, name), PINS[6736 + j])
        base = probe.load(6620 + j, "span-" + name)["middle_mean"]
        ordinary = probe.load(6675 + j, "crossbody-apply-" + name)["task"][-24:]
        records.append(decisions(a, p, base, ordinary))
        ids.extend([6620 + j, 6675 + j, 6736 + j])
    out = {k: np.stack([v[k] for v in records]) for k in records[0]}
    np.testing.assert_array_equal(out["scores"][0, 1], out["scores"][1, 1])
    return {
        "run": 6738,
        "registration": REG,
        "sources": [PINS[i] for i in sorted(ids)],
        "models": MODELS,
        "gates": GATES,
        "ridge": probe.RIDGE,
        "layout": "Instruction-only scores in shuffled order for the first three gates. Active decisions include the fixed prefix task filter for selective gates. Last two controls force on/off. No correctness labels outside training enter the fitted rules.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
