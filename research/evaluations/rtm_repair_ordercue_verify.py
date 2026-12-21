"""R7338. Compare signed rank directions directly and audit the environment-blind fit."""

import numpy as np
import rtm_repair_ordercue_score as s
from rtm_repair_peercheck_counts import reduce_votes
from rtm_repair_peercheck_verify import paths
from rtm_repair_reproduce import compare

io, p, PINS = s.io, s.p, s.PINS
DEST = p.file(7338, "verify")


def blind(a):
    j = np.empty((8, 2), int)
    delta = np.empty((14, 8, 2))
    for i, m in np.ndindex(8, 2):
        z = a[:, :, 0, m]
        fit = z[:12, np.arange(8) != i, 4:].mean((0, 1))
        k = int(np.flatnonzero(fit.max() - fit <= 1e-12)[0])
        j[i, m] = k
        delta[:, i, m] = z[:, i, 2] - z[:, i, 4 + k]
    ok = delta[:12].mean((0, 1)) >= 0.01 - 1e-12
    for t in range(8):
        ok &= np.delete(delta[:12], t, 1).mean((0, 1)) > 1e-12
    return j, delta, ok


def report():
    f, results = s.inputs()
    obs = p.p.observations()
    q = f["q"]
    np.testing.assert_array_equal(q[:, 0], obs["q"])
    np.testing.assert_array_equal(q[:, 2], 0.5)
    np.testing.assert_array_equal(q[:, 1] + q[:, 3], 1)
    score = np.zeros((8, 4))
    for n, d in enumerate(p.panels()):
        for slot in range(16):
            y = d["historyExample"][4 * slot : 4 * slot + 4, 1]
            order = (
                np.where(y[:2] < y[2:], 1, -1) * d["receipt"][4 * slot : 4 * slot + 2]
            )
            for w, h in enumerate(p.H):
                a, b = order * h
                if q[n, 1, w, slot] != int(a != b):
                    raise ValueError("Parity cue mismatch")
                diff = (q[n, :, w, slot] - 0.5) * h.prod()
                score[n] += np.where(abs(diff) <= 1e-12, 0.5, diff > 0) / 64
    mean = p.peer.fit()[1]
    for k in range(4):
        expected = np.stack(
            [
                p.peer.decisions(x, m, mean)
                for x, m in zip(q[:, k], obs["matches"], strict=True)
            ]
        )
        paths(
            {"state": expected, "mean": mean, "matches": obs["matches"], "q": q[:, k]}
        )
        np.testing.assert_array_equal(
            expected[..., :2], f["state"][..., 2 * k : 2 * k + 2]
        )
    idx, raw = s.base.panels()
    # Replay with the separate seven-panel implementation in overlapping slices.
    left, right = (
        reduce_votes(idx[i : i + 7], raw[i : i + 7], f["state"][i : i + 7])
        for i in (0, 1)
    )
    for k in left:
        np.testing.assert_allclose(left[k][:, 1:], right[k][:, :-1], atol=1e-12, rtol=0)
    out = {k: np.concatenate([x, right[k][:, -1:]], 1) for k, x in left.items()}
    j, g, ok = map(np.stack, zip(*(blind(a) for a in results), strict=True))
    compare(
        io.load(s.DEST, PINS[7337]),
        {**out, "parity": score, "chosen": j, "gap": g, "passed": ok},
    )
    return {
        "run": 7338,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*s.SOURCES, 7337)],
        "layout": "Checked order, peer decisions, overlapping per-panel votes and environment-blind gains.",
    }, {"parity": score, "passed": ok}


if __name__ == "__main__":
    io.save(DEST, *report())
