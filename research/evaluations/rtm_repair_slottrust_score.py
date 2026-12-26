"""R6917. Integrate each decision against the conditional mean of the target."""

import numpy as np
import rtm_repair_dispatch_score as grade
import rtm_repair_slotread_data as d
import rtm_repair_slottrust_policy as src

io, PINS = src.io, src.PINS
DEST = src.file(6917, "score")
LOCK = "fc7cf8b42e13c7e76cadcfd8fe57c7b29aa7609c5ecd1a4fba8325ae9a3edbf9"
COMMIT = "d68b57b9a91e0d09857525e666f69752798faa2d"


def expected(flip, choice, side, *, methods=4, size=48):
    if (
        choice.shape != (2, methods, 2, 2, 2, 4, 2, 21, size)
        or not np.isin(choice, [-1, 1]).all()
    ):
        raise ValueError("Incomplete policy")
    rate = np.zeros((2, methods, 2, 2, 3, 3, size))
    grid = np.arange(21)
    for old in (-1, 1):
        change = grade.counts(16, old) @ flip
        for case, c in enumerate((old, 0, -old)):
            fresh = grade.counts(20, c)
            for s, j in np.ndindex(2, 4):
                u, v = d.SIGNS[j, [s, 1 - s]]
                # The model sees the recorded value. The true observation
                # is its negative in the deliberately corrupted condition.
                transfer = change * ((grid - 10) * u * v < 0)
                w = np.stack([1 - transfer, transfer]) * fresh
                mean = np.einsum("mraofkt,fk->mraot", choice[:, :, :, :, s, j], w)
                for h, z in enumerate((v, -v, v)):
                    norm = 1 + c * 0.6 * 0.25 * u * z
                    m = (
                        np.where(
                            side == s, 0.6 * u + c * 0.25 * z, 0.25 * z + c * 0.6 * u
                        )
                        / norm
                    )
                    rate[:, :, :, :, case, h] += norm / 16 * (1 + mean * m) / 2
    np.testing.assert_array_equal(rate[:, :, :, :, :, 0], rate[:, :, :, :, :, 2])
    return rate


def screen(rate, old, pair):
    if rate.shape != (2, 4, 2, 2, 3, 3, 48) or not np.isfinite(rate).all():
        raise ValueError("Invalid score")
    full = rate[:, :, :, :, :, 0].mean((3, 4))
    before = old["rate"][:, :, :, :, 0].mean((2, 3))
    comparison = np.concatenate(
        [full[:, 0, 0, None], full[:, 1:].reshape(2, 6, 48), before[:, 1:8]], axis=1
    )

    def margin(x):
        y = x.mean(-1)
        return y[:, 0] - y[:, 1:].max(1)

    gap = margin(comparison)
    leave = np.stack([margin(comparison[:, :, (pair != k).all(1)]) for k in range(8)])
    return {
        "mean": full.mean(-1),
        "gain": (full[:, 0, 0] - before[:, 0]).mean(-1),
        "relationGain": (rate[:, :, 0, :, :, 0] - rate[:, :, 1, :, :, 0]).mean((2, 4)),
        "repairGain": (rate[:, :, 0, :, :, 2] - rate[:, :, 0, :, :, 1]).mean((2, 4)),
        "gap": gap,
        "leave": leave,
        "unique": (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12),
    }


def report():
    if LOCK != PINS[6916]:
        raise ValueError("Policy lock")
    data = io.load(d.DEST, PINS[6910])
    old = io.load(d.file(6914, "score"), PINS[6914])
    policy = io.load(src.DEST, LOCK)
    rate = expected(data["flip"], policy["choice"], old["side"])
    return {
        "run": 6917,
        "registration": src.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[n] for n in (6910, 6914, 6916)],
        "methods": src.METHODS,
        "layout": "Model, reader, relation vs zero in final decision, display order, relationship, evidence (trusted, incorrect, restored), ticket. Gap against both versions of all direct methods and R6914 controls. Post hoc analysis.",
    }, {"rate": rate, **screen(rate, old, data["pair"])}


if __name__ == "__main__":
    io.save(DEST, *report())
