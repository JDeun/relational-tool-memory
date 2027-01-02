"""R8723. Compare the routes and cache effects before joining any target."""

import numpy as np
import rtm_repair_memodaydefer_data as data


def expected(public, ep):
    a, b = np.divmod(public["orders"], 4)
    past = data.evidence.read(8714)["prediction"][:, 0, :, data.WORLD]
    days = past[:, list(data.COLUMNS)][:, :, np.arange(256), a, b].copy()
    offers = ep["dates"][a]
    if days.shape != (2, 4, 4, 256) or not (days[..., None] == offers).any(-1).all():
        raise ValueError("Published decision outside offers")
    # Flipping both hypotheses negates the odd decision function.
    # The independent check evaluates the actual scores again for this pass.
    days[:, :, 2] = offers[2].sum(-1) - days[:, :, 2]
    return days


def freeze(raw, pairs):
    lengths = raw["probeLengths"]
    first, later = raw["probeFirst"], raw["probeNext"]
    if (
        first.shape != (64, 5, 8)
        or later.shape != first.shape
        or lengths.shape != (64, 3)
        or (lengths <= 0).any()
    ):
        raise ValueError("Bad prefix/continuation")
    if (pairs[:, 0] == pairs[:, 1]).any() or not (lengths[:, 2] == lengths[0, 2]).all():
        raise ValueError("Uninformative probe")
    responses = raw["timedPred"].swapaxes(0, 1).reshape(4, 4, 256)
    return {
        "responses": responses,
        "initial": first.argmax(-1),
        "next": later.argmax(-1),
        "prefixState": raw["probeBefore"].max(1),
        "suffixState": raw["probeAfter"].max(1),
        "wholeVocab": raw["probeDiff"],
    }


def report():
    public, ep = data.read(8719), data.read(8720)
    pairs = ep["dates"][public["orders"][0, public["probe"]] // 4]
    branches = [freeze(data.read(n), pairs) for n in (8721, 8722)]
    return {
        "run": 8723,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8714, 8719, 8720, 8721, 8722)],
        "layout": "No labels. Model by route by phase by notice. Probe branches off, first date, second date, reapply first, reapply second.",
    }, {
        "pairs": pairs,
        "expected": expected(public, ep),
        **{k: np.stack([branch[k] for branch in branches]) for k in branches[0]},
    }


if __name__ == "__main__":
    data.io.save(data.file(8723, "policy"), *report())
