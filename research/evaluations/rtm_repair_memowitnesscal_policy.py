"""R8008. Calibrate agreement on earlier tools, conditioning on the untouched source."""

import numpy as np
import rtm_repair_memowitness_policy as dev
import rtm_repair_memowitnesshold_policy as hold

io, PINS, src = hold.io, hold.PINS, hold.src
REG = "65f74542cc69bfa1331b8215b91598294fb5ccd0"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memowitnesscal-{label}.json"


DEST = file(8008, "policy")
RULES = ("calibrated", "audit", "tie witness", "witness", "retain")
READERS = (
    "internal",
    "external",
    "constant",
    "wide",
    "statewide",
    "disabled",
    "ridge",
    "drop joint",
)


def calibrate(w):
    # Use only one ordering, one of the two conflicting values as the
    # original and the other (correct) value as the refreshed record.
    counts = np.zeros((2, 2), int)
    for wrong, s, t in np.ndindex(2, 2, 2):
        h, b = (1 - t, wrong ^ t) if s == 0 else (wrong ^ t, 1 - t)
        a = w[:, 0, h, b, s]
        counts[wrong] += [(a > 0).sum(), (a != 0).sum()]
    return counts


def policy(counts):
    if (
        counts.shape != (2, 2)
        or np.any(counts < 0)
        or np.any(counts[:, 0] > counts[:, 1])
    ):
        raise ValueError("Bad calibration counts")
    good, bad = (counts[:, 0] + 1) / (counts[:, 1] + 2)
    h, b, k, s, w = np.indices((13, 13, 13, 2, 3))
    i, j = np.where(s == 0, h, b), np.where(s == 0, b, h)
    q = ((13 - j) * good + (j + 1) * bad) / 14
    # w=0 prefers the recorded value, 1 is indeterminate, 2 prefers fresh.
    old = (13 - i) * (1 + k) * np.where(w == 0, q, np.where(w == 2, 1 - q, 1))
    new = (1 + i) * (13 - k) * np.where(w == 2, q, np.where(w == 0, 1 - q, 1))
    return np.stack(
        (
            new - old > 1e-12,
            i > k,
            (i > k) | ((i == k) & (w == 2)),
            (w == 2) | ((w == 1) & (i > k)),
            np.zeros_like(i, bool),
        ),
        -1,
    ).astype(np.int8)


def endpoints(raw, d):
    ep = hold.unpack(raw["endpoint"])
    x, y, _, _ = hold.ridge_parts(d)
    z = ep[..., [0, 1, 2, 5, 6, 7, 0, 8]].copy()
    z[..., 6] = np.concatenate((x, y), -1)
    for order, slot in np.ndindex(2, 2):
        r = d["runs"][:, order ^ slot]
        mask = r[:, 1] == r[:, 2]
        view = z[:, :, order, ..., slot, :, :]
        view[:, mask, ..., 1, :] = view[:, mask, ..., 0, :]
    a = dev.sign(z)
    np.testing.assert_array_equal(a[..., 0, 0, :], a[..., 1, 0, :])
    return a


def report():
    w = io.load(dev.DEST, PINS[7999])["witness"]
    counts = calibrate(w)
    d = io.load(src.DEST, PINS[8002])
    votes = np.stack(
        [
            endpoints(io.load(src.file(n, label), PINS[n]), d)
            for n, label in enumerate(src.MODELS, 8003)
        ]
    )
    return {
        "run": 8008,
        "registration": REG,
        "sources": [PINS[n] for n in (7999, 8002, 8003, 8004)],
        "rules": RULES,
        "readers": READERS,
        "layout": "Dev-only counts by untouched error, columns correct and decisive. Action by past, recent, refreshed audit counts, slot, witness (-1,0,1), rule. Votes by model, profile, tool, order, versions, slot, endpoint, reader.",
    }, {
        "counts": counts,
        "action": policy(counts),
        "witness": d["witness"],
        "endpoints": votes,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
