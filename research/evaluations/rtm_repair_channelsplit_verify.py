"""R7179. Recover the five terms from Gram matrices and check subset counts."""

import numpy as np
import rtm_repair_channelsplit_score as score
from rtm_repair_channelsplit_check import totals
from rtm_repair_orientfit_check import query
from rtm_repair_reliant_audit import _vote

p = score.p
io, PINS = score.io, score.PINS
DEST = p.file(7179, "verify")


def compare(parts, text, u, index, choice, subset, close, result):
    masks = np.arange(32)[:, None] & (1 << np.arange(5))
    logits = np.sum(np.where(masks[:, :, None], parts[None], 0), axis=1)
    selections = _vote(np.tanh(logits / 2))
    legacy = _vote(u)
    weak = abs(_vote(text).sum(0)) <= 1
    gates = np.stack([legacy, selections[-1], legacy.copy(), selections[-1].copy()])
    gates[2, weak] = selections[-1, weak]
    gates[3, weak] = legacy[weak]
    if (
        not np.array_equal(weak, close)
        or not np.array_equal(gates, choice)
        or not np.array_equal(subset, selections)
    ):
        raise ValueError("Different subset or policy decisions")
    expected = totals(parts, text, u, index)
    if result.keys() != expected.keys() or not all(
        np.allclose(result[k], x, atol=1e-12, rtol=0) for k, x in expected.items()
    ):
        raise ValueError("Different channel comparison")
    return np.max(abs(expected["credit"] - result["credit"]))


def report():
    fixed = io.load(p.DEST, PINS[7177])
    result = io.load(score.DEST, PINS[7178])
    errors = []
    sources = []
    for j, (n, module) in enumerate(p.PANELS):
        data = io.load(module.src.DEST, PINS[n])
        trained = io.load(module.DEST, PINS[n + 3])
        sources.extend([PINS[n], PINS[n + 3]])
        index = data["index"]
        slot = 2 * index[:, 0] + index[:, 1]
        x = query(data["gram"][slot], data["cross"][:, None])[:, 0]
        parts = (x * data["beta"]).reshape(128, 5, 4).sum(2).T
        error = abs(parts - fixed["parts"][j]).max()
        if error > 1e-8 or not np.allclose(
            x[:, :4].T, trained["readers"][0, :4], atol=1e-8, rtol=0
        ):
            raise ValueError("Changed fit inputs")
        credit = compare(
            parts,
            x[:, :4].T,
            trained["readers"][0, -1],
            index,
            fixed["choice"][j],
            fixed["subset"][j],
            fixed["close"][j],
            {k: y[j] for k, y in result.items()},
        )
        errors.append((error, credit))
    return {
        "run": 7179,
        "registration": p.REG,
        "sources": [*sources, PINS[7177], PINS[7178]],
        "layout": "Maximum term and attribution reconstruction error by panel. Accepted reports only the new panel.",
    }, {"errors": np.asarray(errors), "accepted": result["accepted"][-1]}


if __name__ == "__main__":
    io.save(DEST, *report())
