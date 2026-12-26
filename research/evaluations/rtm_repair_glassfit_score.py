"""R6998. Evaluate cross-tool decoding without access to the held-out settings."""

import numpy as np
import rtm_repair_glassfit_policy as src
import rtm_repair_glasspair_score as baseline

io, PINS = src.io, src.PINS
DEST = src.file(6998, "score")
LOCK = "47415e63f775c509ec5370d94b2eea29807414875b5f3d7feb630b55af5c6817"
COMMIT = "d2a355f41e26c6c3090a6103080d3b63747e0ffe"


def accuracy(p, initial, weights):
    idx = src.prior.read.base.unpack(np.arange(1024)).astype(int)
    _, u, z = src.prior.read.layer.rows(64).T
    truth = np.column_stack([u, u * z])[idx]
    hit = []
    brier = []
    for j, h in enumerate(p["grid"]):
        pred = src.messages(p["pred"], h)[:, :, idx]
        full = np.concatenate([initial["bits"][:, :, j], pred], axis=1)
        hit.append((np.sign(full) == truth).mean((2, 3, 4)))
        brier.append((((full - truth) / 2) ** 2).mean((2, 3, 4)))

    def integrate(x):
        return np.einsum("eg,gbmtzc,z->ebmtc", weights, np.stack(x), [2 / 7, 5 / 7])

    return integrate(hit), integrate(brier)


def screen(rate, brier, pair):
    avg = rate.mean(-1)

    def margin(keep):
        m = rate[0][..., keep].mean(-1)
        return m[:, 15] - np.delete(m, [7, 8, 15], axis=1).max(1)

    gap = margin(np.ones(64, dtype=bool))
    leave = np.stack([margin((pair != j).all(1)) for j in range(8)])
    gain = avg[0, :, 15] - avg[0, :, 0]
    error = brier[0].mean((2, 3))
    change = error[:, 0] - error[:, 15]
    transfer = (change[1] >= 0.03 - 1e-12) and (
        gain >= np.array([-0.005, 0.02]) - 1e-12
    ).all()
    return {
        "gap": gap,
        "leave": leave,
        "gain": gain,
        "brierDrop": change,
        "transport": np.asarray(transfer),
        "mean": avg,
        "unique": (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12),
    }


def report():
    if PINS[6997] != LOCK:
        raise ValueError("Unfrozen prediction")
    p = io.load(src.DEST, LOCK)
    hist = io.load(baseline.old.policy.live.DEST, PINS[6985])
    mass = io.load(baseline.old.live.DEST, PINS[6986])["mass"][[0, 10]]
    joint = np.einsum("epn,ng->epg", mass, hist["h"][0, :, None] == p["grid"]) / 2
    np.testing.assert_allclose(joint.sum((1, 2)), 1.0, atol=1e-12, rtol=0)
    data = io.load(src.prior.src.DEST, PINS[6988])
    base = io.load(src.prior.DEST, PINS[6991])
    old = io.load(baseline.old.DEST, PINS[6992])
    law = io.load(baseline.old.live.old.base.echo.DEST, PINS[6926])
    hit = baseline.old.live.old.base.ticket(
        p["choice"], old["side"], data["pathSign"], law["mu"]
    )
    rate = np.einsum("epg,gpbmt->ebmt", joint, hit)
    bits, brier = accuracy(p, base, joint.sum(1))
    for name, out in (("rate", rate), ("bitRate", bits)):
        np.testing.assert_allclose(
            out[:, :, :15], old[name][[0, 10], 0], rtol=0, atol=1e-12
        )
    return {
        "run": 6998,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6985, 6986, 6988, 6991, 6992, 6997)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": src.METHODS,
        "environments": ["design", "commonFault"],
        "layout": "Setting rate by world, model, reader and ticket under free acquisition. BitRate and Brier append channel. For transmitted signs use ((mean - truth)/2)^2. Gain and Brier drop are for soft calibrated split versus original split.",
    }, {
        "rate": rate,
        "brier": brier,
        "bitRate": bits,
        **screen(rate, brier, data["pair"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
