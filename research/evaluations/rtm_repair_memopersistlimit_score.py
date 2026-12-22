"""R7943. Optimize before seeing either current observation or the current answer."""

import numpy as np
import rtm_repair_memopersistlimit_policy as p
from rtm_repair_memofieldaudit_policy import law

io, PINS, src = p.io, p.PINS, p.src
LOCK = "d70ee393768a58ecf8a9a79381d9e2ab6a209e5c7d942ebdf97e6a5734babdaa"
COMMIT = "00651946ddd5880872afdf091a872507dca2f9b8"
DEST = p.file(7943, "score")
COMPARE = [8, 1, 6]


def limits(x, rates):
    if (
        x.ndim != 5
        or x.shape[2] != len(rates)
        or x.shape[-1] != 3
        or not np.isfinite(x).all()
    ):
        raise ValueError("Unexpected utilities")
    # Joint mass P(i,j,s). The equivalent posterior normalization cancels
    # once weighted by P(i,j). The maximization must stay inside the sum.
    joint = np.einsum("is,js->ijs", law(12, rates[:, 0]), law(12, rates[:, 1])) / len(
        rates
    )
    np.testing.assert_allclose(joint.sum(), 1, rtol=0, atol=1e-12)
    pooled = x.mean(1)
    conditional = np.einsum("ijs,msrp->mijrp", joint, pooled)
    by_count = conditional.max(-1).sum((1, 2))
    by_pair = pooled.max(-1).mean(1)
    by_tool = x.max(-1).mean((1, 2))
    upper = np.stack((by_count, by_pair, by_tool), 1)
    if np.any(np.diff(upper, axis=1) < -1e-12):
        raise ArithmeticError("Value of information fell")
    return upper


def evaluate(x, fixed, cal):
    a = x["accuracy"]
    if a.shape != (2, 64, 5, 9, 3):
        raise ValueError("Changed reader layout")
    np.testing.assert_array_equal(x["rates"], p.RATES)
    upper = limits(a, p.RATES)
    shared = limits(a[..., :1, :] - a[..., COMPARE, :], p.RATES)
    separate = upper[..., :1] - upper[..., COMPARE]
    base = fixed["summary"][:, :9]
    selected = cal["summary"][:, :9]
    slack = np.stack((upper[:, 0] - base, upper[:, 0] - selected), -1)
    if slack.min() < -1e-12:
        raise ArithmeticError("Existing policy exceeds maximum")
    if (shared[:, 0] < base[:, :1] - base[:, COMPARE] - 1e-12).any():
        raise ArithmeticError("Common-profile maximum violated")
    against = upper[:, :, :1] - base[:, None, COMPARE]
    return {
        "upper": upper,
        "shared": shared,
        "separate": separate,
        "slack": slack,
        "against": against,
        "possible": against >= 0.02 - 1e-12,
    }


def report():
    if LOCK != PINS[7942]:
        raise ValueError("Changed utility table")
    return {
        "run": 7943,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7942, 7934, 7940)],
        "freeze": LOCK,
        "commit": COMMIT,
        "compare": COMPARE,
        "layout": "Model, count-only, known pair or known pair plus tool, reader. Against fixed R7934, shared common profile and separate maxima compare ridge, external and state direct. Slack versus R7934 and R7940.",
    }, evaluate(
        io.load(p.DEST, LOCK),
        io.load(src.file(7934, "score"), PINS[7934]),
        io.load(
            io.ROOT / "rtm-autoresearch-7940-prefix-repair-memopersistcal-score.json",
            PINS[7940],
        ),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
