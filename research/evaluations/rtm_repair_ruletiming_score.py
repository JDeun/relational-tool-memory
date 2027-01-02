"""R7361. Matched edit counts and a transferred direct comparator."""

import numpy as np
import rtm_repair_ruletiming_policy as p

io, PINS = p.io, p.PINS
LOCK = "0b37bdf50166430fe6bb71db34f0869915b8d39c670b506e704f0997ca0a2b68"
COMMIT = "e5a475629a8cdd4667bc4550c62a93152e921a68"
DEST = p.file(7361, "score")


def paired(idx, raw, rate, selected):
    slot = idx[:, :2] @ np.array([2, 1])
    sign = 0.5 - idx[:, 2]
    method = np.stack(
        [raw[i, :, :, :, [3, int(col)]] for i, col in enumerate(selected)]
    )
    np.testing.assert_array_equal(method[:, :, :, 0], method[:, :, :, 1])
    # For each readout take both the timing-aware and randomized mixture.
    mix = np.stack([rate[k][:, slot] for k in ("mix", "shuffled")], -1)
    ticket = 0.5 + np.einsum(
        "ethpc,mrht,t->metpcr", mix, method[:, :, :, 0], sign, optimize=True
    )
    return np.stack([ticket[:, :, idx[:, 0] == g].mean(2) for g in range(8)], axis=2)


def gates(groups, passed):
    fresh = groups[1, ..., 0, 0, 0]
    diff = fresh - groups[1, ..., 0, 1, 0]
    baseline = fresh - groups[1, ..., 0, 0, 1]

    def wins(d):
        mean = d.mean(1)
        return (
            passed
            & (mean.mean(1) >= 0.01 - 1e-12)
            & ((mean.sum(1, keepdims=True) - mean).min(1) > 7e-12)
        )

    return {
        "timing": wins(diff) & (diff.mean(2).min(1) >= -0.01 - 1e-12),
        "transfer": wins(baseline),
    }


def inputs():
    if LOCK != PINS[7360]:
        raise ValueError("Changed comparisons")
    old = io.load(p.fresh.src.archive.DEST, PINS[7339])
    d = io.load(p.fresh.src.DEST, PINS[7354])
    past = io.load(p.once.p.DEST, PINS[7351])
    new = io.load(p.fresh.DEST, PINS[7357])
    return (
        (old["index"], d["index"]),
        (past["raw"], new["raw"][0]),
        io.load(p.DEST, LOCK),
        new["passed"],
    )


def report():
    indices, banks, f, passed = inputs()
    groups = np.stack(
        [
            paired(idx, raw, {k: f[k][j] for k in ("mix", "shuffled")}, f["selected"])
            for j, (idx, raw) in enumerate(zip(indices, banks, strict=True))
        ]
    )
    return {
        "run": 7361,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7339, 7351, 7354, 7357, 7360)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Groups by panel, backbone, environment, operation, bounded/adaptive, original/random timing, internal/direct transferred from R7352.",
    }, {"groups": groups, **gates(groups, passed)}


if __name__ == "__main__":
    io.save(DEST, *report())
