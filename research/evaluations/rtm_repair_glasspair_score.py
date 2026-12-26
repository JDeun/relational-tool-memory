"""R6995. Quantify removable and remaining sign errors against matched controls."""

import numpy as np
import rtm_repair_glass_score as old
import rtm_repair_glasspair_policy as src

io, PINS = src.io, src.PINS
DEST = src.file(6995, "score")
LOCK = "3bce1cac3d819c7a1ca734279dc80edaecd739eb6ac070824bf76a23bbdd929d"
COMMIT = "c910912019468d87e62427edaa1825f3301fd85c"


def diagnose(parts):
    if parts.shape != (2, 3, 3, 1024, 2) or not np.isfinite(parts).all():
        raise ValueError("Missing counterfactuals")
    np.testing.assert_allclose(
        parts[:, :, 0], parts[:, :, 1] + parts[:, :, 2], atol=1e-12, rtol=0
    )
    _, u, z = src.prior.read.layer.rows(64).T
    miss = np.sign(parts) != np.column_stack([u, u * z])
    return {
        "errors": miss.sum(3),
        "amplitude": abs(parts).mean(3),
        "rescued": (miss[:, :, 0] & ~miss[:, :, 1]).sum(2),
        "introduced": (~miss[:, :, 0] & miss[:, :, 1]).sum(2),
    }


def screen(rate, bits, pair):
    def margin(keep):
        avg = rate[0][..., keep].mean(-1)
        controls = np.delete(avg, [7, 8, 15, 21, 22, 23], axis=1)
        return avg[:, 15] - controls.max(-1)

    gap = margin(np.ones(64, dtype=bool))
    leave = np.stack([margin((pair != j).all(1)) for j in range(8)])
    mean = rate.mean(-1)
    gain = mean[0, :, 15] - mean[0, :, 0]
    accuracy = bits[0].mean((2, 3))
    recovery = accuracy[:, 15] - accuracy[:, 0]
    return {
        "gap": gap,
        "leave": leave,
        "mean": mean,
        "gain": gain,
        "recovery": recovery,
        "transport": np.asarray(
            (gain >= np.array([-0.005, 0.03]) - 1e-12).all()
            and recovery[1] >= 0.15 - 1e-12
        ),
        "unique": (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12),
    }


def report():
    if PINS[6994] != LOCK:
        raise ValueError("Changed paired predictions")
    p = io.load(src.DEST, LOCK)
    history = io.load(old.policy.live.DEST, PINS[6985])
    mass = io.load(old.live.DEST, PINS[6986])["mass"][[0, 10]]
    reference = io.load(old.DEST, PINS[6992])
    panel = io.load(old.src.DEST, PINS[6988])
    law = io.load(old.live.old.base.echo.DEST, PINS[6926])
    mix = np.einsum("epn,ng->epg", mass, history["h"][0, :, None] == p["grid"]) / 2
    rate, target, bits = old.earlier.metrics(
        p, reference["side"], panel["pathSign"], law["mu"], mix
    )
    for key, x in (("rate", rate), ("target", target), ("bitRate", bits)):
        np.testing.assert_allclose(
            x[:, :, :15], reference[key][[0, 10], 0], rtol=0, atol=1e-12
        )
    return {
        "run": 6995,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6985, 6986, 6988, 6992, 6994)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": src.METHODS,
        "environments": ["design", "commonFault"],
        "layout": "Two worlds under free acquisition. R6992 rates without rule dimension. Component diagnostics count all unweighted original flat rows by model, mode, part and bit. Rescued and introduced compare M to its odd part. Gap for split odd versus all independent comparators.",
    }, {
        "rate": rate,
        "target": target,
        "bitRate": bits,
        **diagnose(p["parts"]),
        **screen(rate, bits, panel["pair"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
