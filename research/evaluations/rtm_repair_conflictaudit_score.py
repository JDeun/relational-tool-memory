"""R7418. Peer-only source decisions, and transmission of gains to API choices."""

import numpy as np
import rtm_repair_apibind_policy as api
import rtm_repair_conflictaudit_policy as p

io, PINS = p.io, p.PINS
LOCK = "5e36012dd9ec5f01379ceb4ba576977bbaaaf9625297d2c21cba5cb1e2b746bc"
COMMIT = "1cf428d5b43fe3838cca54101d0704e85c3d1d51"
DEST = p.file(7418, "score")


def source(d):
    h = np.zeros((4, 3, 5, 2, 3))
    for j, k in enumerate(range(1, 5)):
        ix = d["states"][:, 0] == k
        a, l = d["allocation"][ix], d["likelihood"][ix]
        mass = np.einsum("ia,icw->acw", a, l)
        np.testing.assert_allclose(mass, 1.0, atol=1e-13, rtol=0)
        h[j] = np.einsum("ia,icw,icm->acwm", a, l, d["actions"][ix])
    return h


def keep_quality(h, rates):
    history, first = rates.T
    return first[:, None] + h * (history - first)[:, None]


def primary(rule):
    # Environment means for majority with independent checks and three checks.
    main = rule[2, :, 0, :, 0].mean(1)
    copy = rule[2, 0, -1, :, 0].mean()
    return np.r_[main, 0.8, 0.8, copy]


def evaluate(d, items, passed):
    if items.shape != (2, 32, 6):
        raise ValueError("Two backbones and 32 API pairs required")
    h = source(d)
    rule = keep_quality(h, d["rates"])
    rates = primary(rule)
    # With fair latent directions and conditional symmetric errors, an incorrect
    # key gives the other of two complementary truth labels on average.
    end = 0.5 + (2 * rule[..., None, None] - 1) * (items.mean(1) - 0.5)
    report = 0.5 + (2 * rates[:, None, None] - 1) * (items.mean(1) - 0.5)
    gain = report[0, :, 0] - report[1:, :, 0]
    method = 0.5 + (2 * rates[0] - 1) * (items - 0.5)
    gap = method[..., :1] - method[..., [3, 4]]
    leave = (gap.sum(1)[:, None] - gap) / 31
    unique = (gap.mean(1) >= 0.01 - 1e-12).all(1) & (leave.min((1, 2)) > 0) & passed
    return {
        "history": h,
        "rule": rule,
        "end": end,
        "primary": rates,
        "api": report,
        "gain": gain,
        "direct": np.asarray((rates[0] - rates[1:] >= 0.01 - 1e-12).all()),
        "transfer": (gain >= 0.01 - 1e-12).all(0) & passed,
        "internal": unique,
    }


def inputs():
    if LOCK != PINS[7417]:
        raise ValueError("Changed source decisions")
    return (
        io.load(p.DEST, LOCK),
        io.load(api.src.file(7415, "score"), PINS[7415])["points"] / 32,
        io.load(api.DEST, PINS[7414])["passed"],
    )


def report():
    return {
        "run": 7418,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7414, 7415, 7417)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "P(keep H on target conflict), rule accuracy and end accuracy indexed by budget 1..4, priority conflict/random/agreement, Q-copy rate, source world and estimator. End adds backbone and six methods. Primary: conflict/random/agreement, always history, always probe and copied probe. Gains refer to internal two-key copy. Direct is a rule decision, not a full API answer.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
