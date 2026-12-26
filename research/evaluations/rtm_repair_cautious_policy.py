"""R6776. Set conservative instruction thresholds using paired development folds."""

import numpy as np
import rtm_repair_cautious_data as data
import rtm_repair_gatehold_policy as prior

io, PINS, REG = data.io, data.PINS, data.REG
DEST = data.file(6776, "policy")
GATES = ("cautious", "lexical", "ridge", "on", "off")
MODELS = prior.MODELS
PAIR = np.tile(np.repeat(np.arange(20), 2), 2)


def _fit(packet, text, index, y):
    """Center features and build the n-gram vocabulary anew for this fit."""
    linear = prior.evaluate(prior.features(packet, index), index, y)
    lexical = prior.evaluate(prior.lexical(text, index), index, y)
    return np.stack((linear, lexical))


def classify(a, packet):
    """Only the 80 training rows participate in threshold selection."""
    ix, y, text = a["trainIndex"], a["trainY"], a["question"]
    if (
        text.shape != (136,)
        or ix.shape != (80,)
        or ix.dtype.kind not in "iu"
        or ix.min() < 0
        or ix.max() >= len(text)
        or len(np.unique(ix)) != len(ix)
        or not np.array_equal(y, np.tile([1, -1], 40))
    ):
        raise ValueError("Expected 20 paired instructions per language")
    dev = {}
    for field in prior.probe.FIELDS:
        name = "ask_" + field
        x = packet[name]
        if x.ndim != 3 or x.shape[:2] != (136, 2) or not np.isfinite(x).all():
            raise ValueError("Missing or invalid paired instruction features")
        dev[name] = x[ix]

    oof = np.empty((2, 80))
    for fold in range(20):
        fit = np.flatnonzero(PAIR != fold)
        test = PAIR == fold
        oof[:, test] = _fit(dev, text[ix], fit, y[fit])[:, test]
    threshold = np.maximum(0.0, oof[:, y < 0].max(1))
    raw = _fit(packet, text, ix, y)
    scores = np.vstack((raw - threshold[:, None], raw[0]))
    old = PAIR < 12
    prior48 = prior.evaluate(prior.features(packet, ix[old]), ix[old], y[old])
    if not all(np.isfinite(v).all() for v in (oof, scores, prior48)):
        raise ValueError("Nonfinite fitted instruction scores")
    return {"scores": scores, "prior48": prior48, "threshold": threshold, "oof": oof}


def decisions(a, packet, train, ordinary):
    """Use the frozen prefix filter, including for the unshifted 80-row ridge."""
    row, general = a["row"], a["ordinaryIndex"]
    if (
        row.shape != (768,)
        or general.shape != (24,)
        or row.dtype.kind not in "iu"
        or general.dtype.kind not in "iu"
        or not np.array_equal(
            np.sort(np.concatenate((a["trainIndex"], np.unique(row), general))),
            np.arange(136),
        )
        or ordinary.shape != (24,)
        or not np.isfinite(ordinary).all()
    ):
        raise ValueError("Invalid task or instruction partition")
    result = classify(a, packet)
    scores = result["scores"]
    strength, task = prior.intent(train, packet["middle_mean"])
    return {
        **result,
        "strength": strength,
        "task": task,
        "active": prior.switch(scores, task, row).reshape(5, 8, 2, 48),
        "ordinary": prior.switch(scores, ordinary, general),
    }


def report():
    a = io.load(data.DEST, PINS[6773])
    records = []
    ids = [6773]
    for j, name in enumerate(MODELS):
        packet = io.load(data.file(6774 + j, name), PINS[6774 + j])
        train = prior.probe.load(6620 + j, "span-" + name)["middle_mean"]
        ordinary = prior.probe.load(6675 + j, "crossbody-apply-" + name)["task"][-24:]
        records.append(decisions(a, packet, train, ordinary))
        ids.extend([6620 + j, 6675 + j, 6774 + j])
    out = {k: np.stack([v[k] for v in records]) for k in records[0]}
    for field in ("scores", "threshold", "oof"):
        np.testing.assert_array_equal(out[field][0, 1], out[field][1, 1])
    return {
        "run": 6776,
        "registration": REG,
        "sources": [PINS[k] for k in sorted(ids)],
        "models": MODELS,
        "gates": GATES,
        "ridge": prior.probe.RIDGE,
        "layout": (
            "Model first. Oof contains the representation and lexical predictions "
            "in training order, leaving both roles and both languages of one pair "
            "ID out. Threshold is the maximum negative-class OOF score floored at "
            "zero for each method. Scores in shuffled instruction order are the "
            "two shifted scores and the unshifted 80-row representation score. "
            "Prior48 is the unshifted 48-row representation reference only. "
            "Selective gates require both score and prefix task score > 0. "
            "Active by gate, wording, role and ticket. Ordinary by gate and question."
        ),
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
