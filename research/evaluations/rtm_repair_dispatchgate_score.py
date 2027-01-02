"""R6905. Score order agreement with the same pair laws and controls."""

import numpy as np
import rtm_repair_dispatch_data as prior
import rtm_repair_dispatch_verify as audit
import rtm_repair_dispatchgate_policy as src

io, PINS = src.io, src.PINS
DEST = src.file(6905, "score")
LOCK = "800bc9855be02b81be260b854c181b9b0def956a62425ed95c24becf08442863"
COMMIT = "094ec7c5e73ccf89d4899b7097c49bb940c44875"


def expected(flip, choice, side):
    if (
        choice.shape != (2, 5, 2, 48, 4)
        or not np.isin(choice, [-1, 1]).all()
        or side.shape != (48,)
        or not np.isin(side, [0, 1]).all()
    ):
        raise ValueError("Incomplete policy")
    mass = audit.transitions(flip)
    rate = np.zeros((2, 5, 3, 4, 48))
    for s, t in np.ndindex(2, 4):
        hit = (1 + choice[:, :, s] * prior.SIGNS[t, side, None]) / 2
        rate += np.einsum("mrts,chs->mrcht", hit, mass[s, :, :, t]) / 2
    np.testing.assert_array_equal(rate[:, :, :, 0], rate[:, :, :, 3])
    return rate


def screen(rate, old):
    if rate.shape != (2, 5, 3, 4, 48) or not np.isfinite(rate).all():
        raise ValueError("Malformed score")
    full = rate[:, :, :, 0].mean(2)
    controls = old["rate"][:, 1:7, :, 0].mean(2)
    all_scores = np.concatenate((full, controls), axis=1)

    def margin(x):
        avg = x.mean(-1)
        return avg[:, 0] - avg[:, 1:].max(1)

    mean = full.mean(-1)
    gap = margin(all_scores)
    leave = np.stack([margin(all_scores[:, :, m]) for m in old["masks"]])
    return {
        "mean": mean,
        "gain": mean - old["mean"][:, :5],
        "gap": gap,
        "leave": leave,
        "unique": (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12),
        "relationGain": (rate[:, :, :, 0] - rate[:, :, :, 1]).mean(-1),
        "repairGain": (rate[:, :, :, 3] - rate[:, :, :, 2]).mean(-1),
    }


def report():
    if LOCK != PINS[6904]:
        raise ValueError("Unregistered forecast")
    data = io.load(prior.DEST, PINS[6898])
    old = io.load(prior.file(6902, "score"), PINS[6902])
    gate = io.load(src.DEST, LOCK)
    rate = expected(data["flip"], gate["choice"], old["side"])
    return {
        "run": 6905,
        "registration": src.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[n] for n in (6898, 6902, 6904)],
        "methods": src.METHODS,
        "layout": "Same tickets, relation and error modes as R6902. Compare with all four other gate readers plus the six original controls, reselecting the best after each deletion.",
    }, {"rate": rate, "accepted": gate["agree"].sum(-1), **screen(rate, old)}


if __name__ == "__main__":
    io.save(DEST, *report())
