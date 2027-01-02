"""R7709. Independently reconstruct the four-sign and one-display controls."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memoaux_verify import _cosine
from rtm_repair_memofactor_verify import _ROWS, _WORLDS, _values, recount
from rtm_repair_memonumeric_verify import _numeric_first


def _symmetric(g, start):
    # (++,+-,-+,--). Average before applying the vote tolerance.
    pp, pm, mp, mm = g[start : start + 4]
    return (pp - pm - mp + mm) / 4


def decisions(d, raw):
    if len(raw) != 2:
        raise ValueError("Expected both models")
    if "rows" in d:
        np.testing.assert_array_equal(d["rows"], _ROWS)
    if "worlds" in d:
        np.testing.assert_array_equal(d["worlds"], _WORLDS)
    item, _, lf, rf, rev = _ROWS.T
    answer = 1 - 2 * rev
    display = answer * (1 - 2 * (lf ^ rf))
    priority = _numeric_first(d)[item].T * display
    direct = _cosine(d["testPhi"])[item].T * display
    vote = np.empty((2, 4, 1024, 20), np.int8)
    for model, r in enumerate(raw):
        baseline = _values(r["off"], (1024, 2))
        off = baseline[:, 0] - baseline[:, 1]
        x = _values(r["logits"], (4, 25, 1024, 2))
        gaps = x[..., 0] - x[..., 1]
        # The individual heads already encode each tool's option order.
        side = _values(r["sideLogit"], (4, 1024, 2))
        product = np.tanh(side / 2).prod(-1) * answer
        for w, g in enumerate(gaps):
            margins = np.column_stack(
                (
                    _symmetric(g, 0),
                    g[0] - g[4] - g[5] + off,
                    g[0],
                    g[0] - off,
                    g[4] + g[5] - 2 * off,
                    g[4],
                    g[5],
                    off,
                    _symmetric(g, 6),
                    g[6] - g[10] - g[11] + off,
                    g[24],
                    priority[w],
                    direct[w],
                    product[w],
                    _symmetric(g, 12),
                    _symmetric(g, 16),
                    _symmetric(g, 20),
                    g[0] - g[3],
                    (g[0] + g[3]) / 2 - off,
                    (g[1] + g[2]) / 2 - off,
                )
            )
            if not np.isfinite(margins).all():
                raise ValueError("Invalid polar contrast")
            vote[model, w] = np.where(abs(margins) <= 1e-12, 0, np.sign(margins))
    return vote


def verify(d, raw, z, y):
    vote = decisions(d, raw)
    if np.asarray(z["vote"]).dtype != np.int8:
        raise ValueError("Expected signed byte choices")
    _check({"vote": z["vote"]}, {"vote": vote})
    result = recount(vote)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memopolar_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7704])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7705)]
    z = io.load(src.file(7707, "policy"), pins[7707])
    y = io.load(src.file(7708, "score"), pins[7708])
    return {
        "run": 7709,
        "registration": src.REG,
        "sources": [pins[n] for n in range(7704, 7709)],
        "layout": "Rebuild twenty one-display choices, including five four-sign contrasts. Check individual decisions, half-point tallies, and disagreement after answer reversal.",
    }, verify(d, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memopolar_data as src

    src.io.save(src.file(7709, "verify"), *report())
