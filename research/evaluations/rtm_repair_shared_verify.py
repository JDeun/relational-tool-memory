"""R6095. Audit mapping alternatives, read-once propagation, and paired decisions."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_shared_check as check
import rtm_repair_shared_score as score

actions = score.actions
plan = score.plan
io = score.io
PINS = score.PINS


def verify(v, a, z):
    p, q = v["p"], v["q"]
    for n in (0, 1):
        np.testing.assert_array_equal(p[:, :, n], q[:, :, 1 - n])
    np.testing.assert_array_equal(p[:, :, 2:6], q[:, :, 6:10])
    np.testing.assert_array_equal(p[:, :, 6:10], q[:, :, 2:6])
    target = score.data.schedule()[12:] < 2
    np.testing.assert_array_equal(a["exact"], a["choice"] == target)
    actual = a["probe"][a["probeIndex"]] == ""
    for index in np.ndindex(v["selected"].shape):
        i, r, t, h, k = index
        left = p[i, r, h, k]
        right = q[i, r, h, k]
        off = v["off"][i, k]
        conflict = [j for j in range(4) if (left[j] >= 0.5) != (off[j] >= 0.5)]
        if t == 0:
            chosen = max(range(4), key=lambda j: abs(left[j] - right[j]))
        elif conflict:
            chosen = max(conflict, key=lambda j: abs(left[j] - 0.5) + abs(off[j] - 0.5))
        else:
            chosen = min(range(4), key=lambda j: abs(left[j] - 0.5))
        y = bool(actual[index])
        if v["selected"][index] != chosen or y != target[k, chosen]:
            raise ValueError("Wrong probe or unsupported outcome")
        l, rhs = (
            float(x[chosen]) if y else 1 - float(x[chosen]) for x in (left, right)
        )
        blend = rhs / (l + rhs) if l + rhs > 0 else 0.5
        if abs(a["weight"][index] - blend) > 1e-12:
            raise ValueError("Unverified posterior")
        for j, prob in enumerate(
            (left, right if rhs > l else left, (1 - blend) * left + blend * right)
        ):
            wanted = prob >= 0.5
            wanted[chosen] = y
            if not np.array_equal(wanted, a["choice"][i, r, t, j, h, k]):
                raise ValueError("Wrong corrective action")
    for name, decision in check.verify(a["exact"]).items():
        np.testing.assert_array_equal(decision, z[name])


def main():
    for n, mod in ((6092, plan), (6093, actions), (6094, score)):
        replay.compare(mod.DEST, PINS[n], mod.report()[1])
    v = io.load(plan.DEST, PINS[6092])
    a = io.load(actions.DEST, PINS[6093])
    z = io.load(score.DEST, PINS[6094])
    verify(v, a, z)
    print(
        "Verified",
        v["selected"].size,
        "probes and",
        a["choice"].size,
        "repairs. Candidate",
        z["candidate"],
        "unique",
        z["unique"],
    )


if __name__ == "__main__":
    main()
