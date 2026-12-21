"""R7362. Cross-check timing, transfer and analytic factorization of expected gains."""

import numpy as np
import rtm_repair_ruletiming_score as s
from rtm_repair_reproduce import compare
from rtm_repair_ruletiming_check import verify

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7362, "verify")


def replay(idx, raw, f, selected):
    groups = np.empty((2, 12, 8, 2, 2, 2))
    for g, model in np.ndindex(8, 2):
        rows = idx[:, 0] == g
        route = 2 * g + idx[rows, 1]
        truth = (1 - 2 * idx[rows, 2])[:, None]
        for r, m in enumerate([3, *selected[model : model + 1]]):
            votes = raw[model, :, 0, :, m][:, rows].T
            credit = np.where(votes == 0, 0.5, votes == truth)
            for c, key in enumerate(["mix", "shuffled"]):
                groups[model, :, g, :, c, r] = np.einsum(
                    "etsp,ts->ep", f[key][:, route], credit
                ) / len(truth)
    return groups


def decompose(idx, raw, policy):
    cat = policy["category"][:, 0, 0]
    if (cat == 1).any() or (cat == 2).any():
        return False, np.zeros((2, 12, 8))
    usable = cat == 0
    diff = np.zeros((2, 12, 8))
    for slot in np.flatnonzero(usable):
        rows = (idx[:, 0] * 2 + idx[:, 1]) == slot
        trend = (
            (raw[:, 0, 0, :, 3] - raw[:, 1, 0, :, 3])[:, rows]
            @ (0.5 - idx[rows, 2])
            / 16
        )
        diff[:, :, slot // 2] += trend[:, None] * policy["gain"][usable.sum() - 1]
    return True, diff


def check(g, passed):
    delta = g[1, ..., 0, 0, 0, None] - np.stack(
        [g[1, ..., 0, 1, 0], g[1, ..., 0, 0, 1]], -1
    )
    decision = (delta.mean((1, 2)) >= 0.01 - 1e-12) & passed[:, None]
    for j in range(8):
        decision &= np.delete(delta, j, axis=2).mean((1, 2)) > 1e-12
    decision[:, 0] &= delta[..., 0].mean(2).min(1) >= -0.01 - 1e-12
    return {"groups": g, "timing": decision[:, 0], "transfer": decision[:, 1]}


def report():
    indices, banks, f, passed = s.inputs()
    before = io.load(p.once.DEST, PINS[7352])["groups"]
    now = io.load(p.fresh.src.file(7358, "score"), PINS[7358])["groups"][0]
    cols = before[..., 4, 6:].mean((1, 2))
    np.testing.assert_array_equal(
        f["selected"],
        [
            next(i for i, v in enumerate(row, 6) if v >= max(row) - 1e-12)
            for row in cols
        ],
    )
    groups = []
    valid = []
    diff = []
    for j, (idx, raw, policy, original) in enumerate(
        zip(indices, banks, p.inputs(), [before, now], strict=True)
    ):
        row = {k: f[k][j] for k in ("mix", "shuffled", "rates", "edit", "volume")}
        verify(policy, row)
        value = replay(idx, raw, row, f["selected"])
        np.testing.assert_allclose(
            value[..., 0, 0], original[..., 3][..., [4, 0]], rtol=0, atol=1e-12
        )
        groups.append(value)
        ok, delta = decompose(idx, raw, policy)
        if ok:
            np.testing.assert_allclose(
                delta, original[..., 4, 3] - original[..., 1, 3], rtol=0, atol=1e-12
            )
        valid.append(ok)
        diff.append(delta)
    y = check(np.stack(groups), passed)
    compare(io.load(s.DEST, PINS[7361]), y)
    return {
        "run": 7362,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7357, 7358, 7360, 7361)],
        "layout": "Per-slot volume error, analytic bounded-minus-fixed contribution where applicable, independent transfer and timing gates.",
    }, {
        "balance": abs(f["edit"].mean(1) - f["volume"].mean(1)).max(1),
        "valid": np.array(valid),
        "factor": np.stack(diff),
        "timing": y["timing"],
        "transfer": y["transfer"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
