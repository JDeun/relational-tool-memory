"""R7735. Compare sparse, dense and constant verification schedules."""

import numpy as np
import rtm_repair_memosparse_policy as p
from rtm_repair_memogap_score import expected_oracle
from rtm_repair_memopairgoal_score import decode, interval

io, PINS = p.io, p.PINS
LOCK = "287b35d3702a8ba6a93063aaef338bc8281834f467061bb7ab463a07b71a351e"
COMMIT = "79c8b458b51227ba2ae9f6c89112532865f3cbad"
DEST = p.file(7735, "score")


def check(z):
    if z["truth"].shape != (48, 512, 64, 2) or z["reverse"].shape != (48, 512, 64, 8):
        raise ValueError("Need both rate panels")
    audit = z["audit"]
    np.testing.assert_array_equal(audit, p.schedule())
    np.testing.assert_array_equal(z["reverse"] & audit, False)
    np.testing.assert_array_equal(z["age"], p.gap.age(audit[:, 0]))
    np.testing.assert_array_equal(z["reverse"][..., 2], False)
    np.testing.assert_array_equal(
        z["switch"], np.tile(np.repeat([64, 32, 25, 39], 2), 6)
    )
    np.testing.assert_array_equal(z["rate"], np.repeat(p.RATES, 8))
    for k in (0, 1, 3, 4, 5, 6):
        a = p.gap.age(audit[:, k])
        np.testing.assert_array_equal(
            z["reverse"][:, :, :, k], (a == 1) & (z["belief"][:, :, :, k] > 0.5 + 1e-12)
        )
    for k in (1, 2, 7):
        np.testing.assert_array_equal(z["pick"][..., 0, :], z["pick"][..., k, :])


def evaluate(x, z):
    check(z)
    truth, pick, flip = z["truth"], z["pick"], z["reverse"]
    correct = truth[..., None, :] == pick
    records = correct.all(-1)
    relation = (correct[..., 0] == correct[..., 1]) ^ flip
    restore = records.mean(1)
    parity = relation.mean(1)
    response = decode(x["vote"], truth, pick, flip)
    d = z["belief"] - 0.5
    direction = np.where(abs(d) <= 1.0e-12, 0, np.sign(d))
    identified = ((1 + direction * (1 - 2 * z["cause"][:, None, :, None])) / 2).mean(1)

    def summarize(rows):
        fixed = rows[z["switch"][rows] == 64]
        moved = rows[z["switch"][rows] < 64]

        def later(a):
            return np.stack([a[i, :, z["switch"][i] :].mean(1) for i in moved])

        def means(a):
            return np.stack(
                (
                    a[fixed].mean((0, 1)),
                    np.stack([a[i, z["switch"][i] :].mean(0) for i in moved]).mean(0),
                )
            )

        q = relation[fixed].mean(2)
        after = later(relation)
        ci = np.stack(
            [interval(q[..., 0] - q[..., j]) for j in (3, 4, 5, 6)]
            + [interval(after[..., 0] - after[..., j]) for j in (1, 5, 6)]
        )
        answer = response[fixed].mean(0)
        passed = (
            (ci[:3, 0] > 0).all()
            and (ci[:2, 1] >= 0.02).all()
            and ci[4, 1] >= 0.01
            and ci[5, 1] >= -0.01
            and (answer[0, :, 0] > answer[3:5, :, 0]).all()
        )
        return {
            "records": means(restore),
            "relations": means(parity),
            "causes": means(identified),
            "ci": ci,
            "answer": answer,
            "passed": np.array(passed),
        }

    sets = [summarize(a) for a in np.arange(48).reshape(2, 24)]
    return dict(
        restore=restore,
        parity=parity,
        response=response,
        oracle=expected_oracle(z),
        **{k: np.stack([s[k] for s in sets]) for k in sets[0]},
    )


def report():
    if LOCK != PINS[7734]:
        raise ValueError("Revised choices")
    return {
        "run": 7735,
        "registration": p.REG,
        "sources": [PINS[7722], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Original and novel rates. Within each, fixed conditions and equally weighted post-switch intervals. CI on fixed versus policies 3,4,5,6 then post-switch versus 1,5,6.",
    }, evaluate(io.load(p.src.file(7722, "policy"), PINS[7722]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
