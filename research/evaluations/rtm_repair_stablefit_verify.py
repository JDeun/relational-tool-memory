"""R7308. Independently refit the sensitivity gate and verify its attainable bound."""

import numpy as np
import rtm_repair_stablefit_check as alt
import rtm_repair_stablefit_score as s
from rtm_repair_reliant_audit import _vote
from rtm_repair_reproduce import compare
from rtm_repair_stablefit_ballots import upper, verify
from rtm_repair_stablefit_counts import reduce_votes

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7308, "verify")


def summarize(g, oracle, passed):
    delta = []
    for omit in range(-1, 8):
        a = g[np.arange(8) != omit].mean(0)
        delta.append(a[:, :1] - a[:, 1:])
    z = np.array(delta)
    good = (z[0] >= 0.01 - 1e-12) & (z[1:] > 1e-12).all(0) & passed[:, None]
    good[:, 2] &= z[0, :, 2] >= 0.03 - 1e-12
    bound = oracle - g[..., 10:254].mean(0).max(1)
    return {
        "group": g,
        "oracle": oracle,
        "bound": bound,
        "delta": z,
        "accepted": good,
        "both": np.array(good.all()),
    }


def clean(index, mean, part, stable):
    truth = 1 - 2 * (index[:, 2, None] ^ np.arange(2))
    result = []
    for mask in (np.ones_like(stable), stable, ~stable):
        values = []
        for x in (part, mean):
            hits = _vote(x)[mask] * truth[mask]
            values.append(((hits > 0).sum() + 0.5 * (hits == 0).sum()) / 2)
        result.append([mask.sum() / 2, *values])
    return result


def report():
    key, f, mass, _ = s.inputs()
    data, _, _, raws = p.prior.inputs()
    old = io.load(p.prior.DEST, PINS[7303])
    for k in ("stages", "use", "passed", "calls", "raw"):
        np.testing.assert_array_equal(f["old" if k == "raw" else k], old[k])
    location = 2 * key[:, 0] + key[:, 1]
    where = old["state"].reshape(544, 16)[:, location]
    active = old["use"].reshape(544, 16)[:, location, None].astype(bool)
    errors = []
    diagnostic = []
    for j, raw in enumerate(raws):
        weights = alt.refit(p.dev.panels(j))
        scores, stable = alt.project(
            data, raw["hidden"], np.vstack([raw["reader"], weights])
        )
        np.testing.assert_array_equal(f["stable"][j], stable)
        agree = stable[where, np.arange(128)]
        actions = np.stack([~agree, agree]) & active
        np.testing.assert_array_equal(actions, f["actions"][j])
        verify(data, raw, old["state"], actions, f["small"][j], f["votes"][j])
        part = raw["part"][5].mean(-1)
        errors.append(
            [
                np.max(abs(weights - f["subsets" + p.prior.src.MODELS[j]])),
                np.max(abs(scores - f["scores"][j])),
                np.max(abs(part - f["ordinaryProjection"][j])),
            ]
        )
        diagnostic.append(clean(key, scores[0, 0], part, stable[0]))
    if not (np.array(errors) < 1e-9).all():
        raise ValueError("Reader mismatch")
    counts = reduce_votes(key, f, mass, np.stack([upper(raw, key) for raw in raws]))
    recorded = summarize(counts["group"], counts["oracle"], f["passed"])
    recorded.update(freq=counts["freq"], clean=np.array(diagnostic))
    compare(io.load(s.DEST, PINS[7307]), recorded)
    return {
        "run": 7308,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7160, 7306, 7307)],
        "layout": "Max differences in leave-panel weights, predictions and raw projections. Bound from fixed observed outputs.",
    }, {
        "errors": np.array(errors),
        "both": recorded["both"],
        "bound": recorded["bound"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
