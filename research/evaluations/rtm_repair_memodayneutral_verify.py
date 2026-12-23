"""R8797. Independent scalar reconstruction with both source assignments."""

import numpy as np
import rtm_repair_memodayneutral_data as data


def report():
    lock, score = data.read(8795), data.read(8796)
    eq = np.testing.assert_array_equal
    for i, (study, n) in enumerate(data.STUDIES):
        future = study.read(n)["future"]
        choice = study.read(n + 1)["choice"]
        target = study.read(n + 5)["target"]
        for m in range(2):
            raw = study.read(n + 2 + m)["scores"].astype(float)
            joint = np.zeros((3, 2), int)
            hits = np.zeros_like(joint)
            follow = np.zeros((3, 2, 2), int)
            for p in range(64):
                for j, ab in enumerate(future[p]):
                    low, high = sorted(ab)
                    x = raw[p, :, j, high] - raw[p, :, j, low]
                    for k in range(3):
                        for arm, a in enumerate((1, 3)):
                            ok = []
                            for b in (0, 1):
                                ref = (0, x[0], x[a + 1 - b])[k]
                                answer = high if x[a + b] > ref else low
                                if answer != lock["pred"][i, m, k, p, arm, b, j]:
                                    raise ValueError("Incorrect source reading")
                                ok.append(answer == ab[b])
                                follow[k, arm, b] += ok[-1]
                                if b == choice[p]:
                                    hits[k, arm] += answer == target[p, j]
                            joint[k, arm] += all(ok)
                    for a in (5, 6):
                        observed = high if x[a] > x[0] else low
                        if observed != lock["repair"][i, m, p, a - 5, j]:
                            raise ValueError("Incorrect repair")
            eq(follow, score["follow"][i, m])
            eq(hits, score["hits"][i, m])
            eq(joint, score["joint"][i, m])
            eq(
                score["gain"][i, m],
                joint[1, 0] - joint[0, 0] >= 13 and hits[1, 0] >= hits[0, 0],
            )
            eq(score["retained"][i, m], joint[2, 0] - joint[1, 0] <= 5)
            idx = np.arange(64)
            repaired = lock["pred"][i, m, 1, idx, 0, choice]
            damaged = lock["pred"][i, m, 1, idx, 0, 1 - choice]
            eq(
                score["restored"][i, m],
                [
                    (damaged == lock["repair"][i, m, :, 0]).sum(),
                    (repaired == lock["repair"][i, m, :, 1]).sum(),
                ],
            )
    return {
        "run": 8797,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8795, 8797)]
        + [data.PINS[n + j] for _, n in data.STUDIES for j in (0, 1, 2, 3, 5)],
        "layout": "All four task and backbone pairs verified by order-level margins.",
    }, {
        "candidate": np.asarray(score["gain"].all()),
        "retained": np.asarray(score["retained"].all()),
    }


if __name__ == "__main__":
    data.io.save(data.file(8797, "verify"), *report())
