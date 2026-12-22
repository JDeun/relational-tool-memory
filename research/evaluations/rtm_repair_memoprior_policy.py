"""R7494. Lock readouts for every observable pair before weighting source errors."""

import numpy as np
import rtm_repair_memopos_data as src
from rtm_repair_memobind_policy import choose

io, PINS = src.io, src.PINS
REG = "d8c8d0ca38e77b037cf5f6e672e62260b796c2c1"
RATES = np.array([[0.05, 0.35], [0.10, 0.25], [0.20, 0.20], [0.25, 0.10], [0.35, 0.05]])
METHODS = (
    "difference two",
    "difference one",
    "both",
    "past",
    "probe",
    "known better source",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoprior-{label}.json"


DEST = file(7494, "policy")


def action(n_past, n_probe, threshold):
    if threshold not in (1, 2) or not (0 <= n_past <= 4 and 0 <= n_probe <= 4):
        raise ValueError("Invalid audit counts")
    if abs(n_past - n_probe) < threshold:
        return 0
    return 1 if n_past < n_probe else 2


def calibration(runs, executed):
    # Reruns for both possible rules are generated outside the policy.
    # Only the past and probe results on the four calibration tools enter a fold.
    if not np.array_equal(runs[..., 0], executed[..., 0]):
        raise ValueError("Different rerun inputs")
    groups = np.arange(32).reshape(4, 8).T
    table = np.empty((8, 4, 2, 2, 2), bool)
    for index, items in enumerate(groups):
        for j, i in enumerate(items):
            for t, w, bad in np.ndindex(2, 2, 2):
                before = runs[i, t, 1 + (w ^ bad)]
                verified = executed[i, t, 1 + w]
                table[index, j, t, w, bad] = before != verified
    if not (table == [False, True]).all():
        raise ValueError("The exact-recheck model does not apply")
    return groups, table


def paths(d, z):
    x = z["paths"]
    phi = d["testPhi"]
    if (
        x.shape != (2, 32, 2, 2, 2, 2, 2, 16)
        or x.dtype.kind != "i"
        or not np.isin(x, (-1, 0, 1)).all()
        or phi.shape[:3] != (32, 3, 2)
    ):
        raise ValueError("Invalid potential responses")
    out = np.empty((3, 32, 2, 2, 2, 2, 2, 2, 2, 3), np.int8)
    gap = (phi[:, :2] * (phi[:, 2, 0] - phi[:, 2, 1])[:, None, None, :]).sum(-1)
    for w, a, b in np.ndindex(2, 2, 2):
        method = ((0, 13), (8, 14))[a][b]
        pair = x[..., w, method]
        past = x[..., w ^ a, 15]
        check = x[..., w ^ b, 9]
        out[:2, ..., w, a, b, :] = np.stack([pair, past, check], axis=-1)
        u, v = gap[:, 0, w ^ a], gap[:, 1, w ^ b]
        out[2, ..., w, a, b, :] = choose(np.stack([(u + v) / 2, u, v], -1))[
            :, None, None, None, None, :
        ]
    # Changing latent truth while retaining the same two displayed records cannot
    # change a decision. No true world bit is available to the deployed rule.
    if not np.array_equal(out[..., 0, :, :, :], out[..., 1, ::-1, ::-1, :]):
        raise ValueError("Response depends on a hidden world given the same records")
    return out


def report():
    from rtm_repair_memopos_control import entries as controls
    from rtm_repair_memopos_sequence import entries as sequence

    d = io.load(src.DEST, PINS[7488])
    z = io.load(src.file(7491, "policy"), PINS[7491])
    observed = np.asarray([row[2:4] for row in sequence() + controls()])
    groups, table = calibration(d["runs"][:, :2], observed)
    plan = np.array(
        [[[action(a, b, k) for k in (2, 1)] for b in range(5)] for a in range(5)]
    )
    return {
        "run": 7494,
        "registration": REG,
        "sources": [PINS[7488], PINS[7491]],
        "layout": "Independent error flags in each source. Same observable histories must yield the same actions across worlds. Only four disjoint items per fold used for two exact checks per item.",
    }, {
        "votes": paths(d, z),
        "plan": plan,
        "groups": groups,
        "disagreements": table,
        "rates": RATES,
        "methods": np.array(METHODS),
        "actualReruns": observed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
