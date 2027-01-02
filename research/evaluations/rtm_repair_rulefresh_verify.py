"""R7359. Audit symbolic judgments, writes, actual local restoration and all matched votes."""

import numpy as np
import rtm_repair_rulefresh_score as s
import rtm_repair_ruleonce_verify as once
import rtm_repair_ruleprobe_verify as replay
from rtm_repair_reproduce import compare
from rtm_repair_rulefresh_check import verify
from rtm_repair_ruletrust_check import verify as decisions

p, io, PINS, src = s.p, s.io, s.PINS, s.src
DEST = src.file(7359, "verify")


def trace(d, x, bank):
    actual = {**d, "score": src.stages(d, "score")}
    errors, physical = replay.trace(actual, x, p.prior.bank(actual, x))
    # Relabel phase blocks for the R7353 verifier. It expects single use,
    # a reference, reuse, reversed reuse, and the reference again.
    for start, rule, votes in zip(
        (17, 9), (d["score"][0], d["soft"]), bank, strict=True
    ):
        ids = [*range(9)]
        for k in (start, 21, 13, 25, 21):
            ids.extend(range(k, k + 4))
        once.controls(
            {**d, "score": rule[None]},
            {**x, "logits": x["logits"][[*ids, 29, 30]]},
            votes,
        )
    return errors, physical


def partial(g, passed):
    extra = []
    for ref, method in ((0, 3), (1, 4)):
        extra.append(g[1, :, :, :, 4, 3] - g[ref, :, :, :, 4, method])
    gaps = np.stack(extra, -1)
    accept = np.tile(passed[:, None], (1, 2))
    for j in range(2):
        margin = gaps[..., j]
        accept[:, j] &= margin.mean((1, 2)) >= 0.01 - 1e-12
        accept[:, j] &= margin.mean(2).min(1) >= -0.01 - 1e-12
        accept[:, j] &= margin[:, :, 6:].mean((1, 2)) >= 0.03 - 1e-12
        for a in (6, 7):
            accept[:, j] &= margin[:, :, a].mean(1) > 1e-12
    return {"partial": accept, "partialDelta": gaps}


def combined(idx, f):
    old = {**f, "state": f["original"]}
    once.risk(f, old)
    rows = [once.combine(idx, old, {**f, "raw": bank}) for bank in f["raw"]]
    y = {
        k: np.stack([row.pop(k) for row in rows])
        for k in ("trust", "internal", "groups", "gaps")
    }
    compare(*rows)
    return {**rows[0], **y, **partial(y["groups"], f["passed"])}


def report():
    d, raws = p.inputs()
    idx, f = s.inputs()
    err = verify(d)
    decisions(d, {**f, "state": f["original"]})
    pairs = [trace(d, x, f["raw"][:, i]) for i, x in enumerate(raws)]
    errors, checks = map(np.stack, zip(*pairs, strict=True))
    np.testing.assert_allclose(checks, f["checks"], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(
        (checks[:, :4] <= 0.002).all(1) & (checks[:, 4:] == 0).all(1), f["passed"]
    )
    y = combined(idx, f)
    compare(io.load(s.DEST, PINS[7358]), y)
    return {
        "run": 7359,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7357, 7358)],
        "layout": "Rebuilt exact, partial and rotated evidence, all signs, local changes, restoration, threshold grid, direct alternatives and held-out gates.",
    }, {
        "scoreError": np.array(err),
        "errors": errors,
        "checks": checks,
        "trust": y["trust"],
        "partial": y["partial"],
        "internal": y["internal"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
