"""R7374. Rebuild observations, interventions, controls and both-world scores."""

import numpy as np
import rtm_repair_forward_score as s
from rtm_repair_forward_counts import counts, verify_extra
from rtm_repair_forward_replay import replay
from rtm_repair_reproduce import compare
from rtm_repair_ruleprobe_verify import trace

p, io, PINS, src = s.p, s.io, s.PINS, s.src
DEST = src.file(7374, "verify")


def inspect(d, raws, f):
    replay(d)
    verify_extra(d["mass"], f["raw"])
    pairs = [trace(d, x, y[..., :251]) for x, y in zip(raws, f["raw"], strict=True)]
    errors, checks = map(np.stack, zip(*pairs, strict=True))
    np.testing.assert_allclose(checks, f["checks"], atol=1e-12, rtol=0)
    passed = (checks[:, :4] <= 1e-5).all(1) & (checks[:, 4:] == 0).all(1)
    np.testing.assert_array_equal(passed, f["passed"])
    stale = np.asarray(
        [
            [
                np.count_nonzero(r["liveFirst"] != r["staleTop"]),
                r["staleKL"].mean(),
                r["staleKL"].max(),
                r["staleError"].max(),
            ]
            for r in raws
        ]
    )

    def flips(r):
        a, b = p.prior.gain.base.vote(p.prior.gain.base.margin(r["logits"][[17, 29]]))
        return np.count_nonzero(a != b)

    changed = np.array([flips(x) for x in raws])
    return {
        "errors": errors,
        "checks": checks,
        "passed": passed,
        "stale": stale,
        "changed": changed,
    }


def report():
    d, raws = p.inputs()
    idx, truth, f = s.inputs()
    evidence = inspect(d, raws, f)
    y = counts(idx, truth, f["raw"], f["passed"])
    compare(io.load(s.DEST, PINS[7373]), y)
    return {
        "run": 7374,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7372, 7373)],
        "layout": "Rebuilt programs and all captured signals. Changed counts compare active and locally reversed past. Stale shows top1 changes, mean and max KL, max logit movement on explicitly forced stale writes.",
    }, {**evidence, "trust": y["trust"], "internal": y["internal"]}


if __name__ == "__main__":
    io.save(DEST, *report())
