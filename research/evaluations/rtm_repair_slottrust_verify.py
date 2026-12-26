"""R6918. Replay a reliability-gated reader by enumerating latent settings."""

import numpy as np
import rtm_repair_dispatch_verify as probe
import rtm_repair_slotread_data as d
import rtm_repair_slottrust_policy as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6918, "verify")

PANEL = (2, 4, 2, 2, 2, 4, 2, 21, 48)


def joint_mass(flip):
    """Keep the recorded signs, override flag and new agreement count separate."""
    if (
        flip.shape != (17, 21)
        or not np.isfinite(flip).all()
        or flip.min() < 0
        or flip.max() > 1
        or flip[:, 10].any()
    ):
        raise ValueError("Bad override table")
    mass = np.zeros((3, 3, 4, 2, 4, 2, 21))
    for old in (-1, 1):
        prior = probe.history(probe.joint(old, 0), 16)
        override = np.array(prior, dtype=float) @ flip
        for case, current in enumerate((old, 0, -old)):
            history = np.array(probe.history(probe.joint(current, 0), 20), dtype=float)
            for strong in (0, 1):
                pairs = probe.joint(current, strong)
                for target, observed in np.ndindex(4, 4):
                    # Old orientation and stronger side are independent fair coins.
                    weight = pairs[target, observed] / (4 * probe.MASS)
                    if not weight:
                        continue
                    weak_bit = 1 << strong
                    damaged = observed ^ weak_bit
                    for mode, raw in enumerate((observed, damaged, damaged ^ weak_bit)):
                        a, b = probe.STATES[raw]
                        p = np.where((np.arange(21) - 10) * a * b < 0, override, 0.0)
                        row = mass[case, mode, target, strong, raw]
                        row[0] += weight * history * (1 - p)
                        row[1] += weight * history * p
    np.testing.assert_allclose(mass.sum(axis=(2, 3, 4, 5, 6)), 1.0, rtol=0, atol=1e-13)
    return mass


def expected(flip, choice, side):
    if (
        choice.shape != PANEL
        or not np.isin(choice, [-1, 1]).all()
        or side.shape != (48,)
        or side.dtype.kind not in "iu"
        or not np.isin(side, [0, 1]).all()
        or not np.array_equal(d.SIGNS, probe.STATES)
    ):
        raise ValueError("Bad decisions, sign order or requested side")
    mass = joint_mass(flip)
    rate = np.zeros((*PANEL[:4], 3, 3, 48))
    for target, values in enumerate(probe.STATES):
        hit = choice == np.asarray(values)[side]
        rate += np.einsum(
            "mrvosafkt,chsafk->mrvocht", hit, mass[:, :, target], optimize=True
        )
    return rate


def verify(flip, choice, side, rate):
    replay = expected(flip, choice, side)
    if rate.shape != replay.shape or not np.isfinite(rate).all():
        raise ValueError("Invalid expected hit panel")
    error = np.abs(rate - replay)
    worst = error.max()
    if worst > 1e-12:
        raise ValueError("Latent replay mismatch")
    return {
        "rateError": error.max(axis=(4, 5, 6)),
        "maxError": np.asarray(worst),
        "checked": np.asarray(rate.size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(d.DEST, PINS[6910])
    old = io.load(d.file(6914, "score"), PINS[6914])
    policy = io.load(src.DEST, PINS[6916])
    score = io.load(src.file(6917, "score"), PINS[6917])
    return {
        "run": 6918,
        "registration": REG,
        "sources": [PINS[n] for n in (6910, 6914, 6916, 6917)],
        "layout": "Maximum ticket error by model, reader, variant and order. Enumerated all latent target settings and current replies with separate damage, override and restoration steps.",
    }, verify(data["flip"], policy["choice"], old["side"], score["rate"])


if __name__ == "__main__":
    io.save(DEST, *report())
