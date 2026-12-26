"""R6147. Audit every receipt and recover the score from the complementary causes."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_fork_score as fork
import rtm_repair_vote_detail as detail

transfer = detail.transfer
score = detail.score
actions = score.actions
plan = score.plan
io = plan.io
PINS = plan.PINS


def verify(v, t, a, z, b, d, truth):
    eq = np.testing.assert_array_equal
    near = np.testing.assert_allclose
    eq(truth[:, :3], t["receipt"] == "")
    for i, src in enumerate(plan.SOURCES):
        s = str(i)
        report = truth[:, None, :3] ^ t["error" + s][None, :, src]
        eq(t["report" + s], report)
        seen = a["seen" + s]
        trace = a["trace" + s]
        for r, j in np.ndindex(4, 5):
            tr = trace[r, j]
            actual = np.take_along_axis(report, tr, axis=-1)
            eq(seen[r, j], np.where(tr < 0, -1, actual))
        eq(a["success" + s], a["first" + s] == truth[None, None, :, None, 3:])
        eq(a["success" + s], a["text" + s][a["index" + s]] == "")
        for r, rate in enumerate(plan.RATES):
            q = float(rate)
            majority = 3 * q * q - 2 * q**3 if i == 0 else q
            mixed = i == 0 and 0 < q < 0.5
            n = 0 if q == 0.5 else 2 + 2 * q * (1 - q) if mixed else 1
            near(z["failure"][i, r], [0.5, q, majority, majority, majority], atol=1e-12)
            near(z["purchases"][i, r], [0, 1, 3, len(set(src)), n])
            near(d["copyFee"][i, r], [0, 0, 0.04 * i, 0, 0], atol=1e-12)
            near(
                b["cost"][i, r, 4], majority + 0.04 * (1 if i else 2 + 2 * q * (1 - q))
            )
            if mixed:
                eq(
                    trace[r, 4, ..., 2] >= 0,
                    np.broadcast_to(
                        t["error" + s][:, 0] != t["error" + s][:, 1],
                        trace[r, 4, ..., 2].shape,
                    ),
                )
    near(z["saving"], [0.0258875, 0.01])
    eq(z["passed"], [True, True])
    print(
        "Verified all action receipts",
        sum(a["index" + str(i)].size for i in range(2)),
        "calibrated savings",
        z["saving"],
        "assumed .10",
        b["saving"],
    )


def main():
    mods = (
        (6141, plan),
        (6142, actions.env),
        (6143, actions),
        (6144, score),
        (6145, transfer),
        (6146, detail),
    )
    for n, m in mods:
        replay.compare(m.DEST, PINS[n], m.report()[1])
    verify(
        *(io.load(m.DEST, PINS[n]) for n, m in mods),
        io.load(fork.DEST, PINS[6139])["target"],
    )


if __name__ == "__main__":
    main()
