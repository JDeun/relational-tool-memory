"""R8543. Freeze token competition and direct gate or mass choices."""

import numpy as np
import rtm_repair_memodaykeys_data as data
from rtm_repair_memodaycontext_policy import _days, _model, _signs

EDITS = ("noEpisode", "noRelation", "swapKV", "swapValues", "equalKeys", "halfPrior")


def decisions(raw, test):
    mass = raw["mass"][:, 0].astype(np.float64).mean(axis=2)
    if mass.shape != (3, 256, 3) or not np.isfinite(mass).all():
        raise ValueError("Expected per-prompt head shares")
    pick = np.where(mass[:, :, 1, None] >= mass[:, :, 2, None], test[:, 0], test[:, 1])
    x = raw["attn_logits"]
    if x.shape != (3, 3, 256, 32, 8) or not np.isfinite(x).all():
        raise ValueError("Invalid attention arms")
    edits = [raw["attn_" + k] for k in EDITS]
    if any(y.shape != (3, 256, 32, 8) or not np.isfinite(y).all() for y in edits):
        raise ValueError("Missing edited scores")
    cols = [x[:, i].argmax(-1) for i in range(3)] + [y.argmax(-1) for y in edits]
    cols.insert(8, pick)
    return np.stack(cols, axis=1)


def report():
    orders = data.read(8540)
    test = _days(orders["test"], (32, 2))
    signs = _signs(orders["train"], orders["trainY"])
    pred, margins = [], []
    for n in (8541, 8542):
        raw = data.read(n)
        scalar, ridge = _model(raw, test, signs)
        margins.append(ridge)
        pred.append(np.concatenate([scalar, decisions(raw, test)], 1))
    return {
        "run": 8543,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8540, 8541, 8542)],
        "models": data.MODELS,
        "arms": data.ARMS,
        "seeds": data.SEEDS,
        "layout": "Model, seed, 23 methods, shuffled prompt, order. First 13 use the scalar contrast reader. For massChoice compare mean individual vs supplier weight over heads. Ties favor the individual promise.",
    }, {"prediction": np.stack(pred), "ridge": np.stack(margins), "signs": signs}


if __name__ == "__main__":
    data.io.save(data.file(8543, "policy"), *report())
