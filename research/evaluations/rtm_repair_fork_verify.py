"""R6140. Verify the finite construction independently of the planning routine."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_fork_score as score

plan = score.plan
actions = score.actions
data = score.data
PINS = data.PINS
io = data.io


def verify(a, v, b, z):
    x = np.concatenate([a["old"], a["query"]])
    assert len(set(map(tuple, x))) == 16
    np.testing.assert_array_equal(x.sum(-1) % 2, np.repeat([0, 1], 8))
    patterns = []
    for axes, bit in plan.HYPOTHESES:
        sign = np.prod(1 - 2 * x[:, axes], axis=1) * (1 - 2 * bit)
        patterns.append(sign > 0)
    patterns = np.array(patterns)
    assert len(np.unique(patterns, axis=0)) == 20
    distinct = np.unique(patterns[:, :8], axis=0)
    distances = np.count_nonzero(distinct[:, None] != distinct, axis=-1)
    assert len(distinct) == 14 and distances[distances > 0].min() == 4
    pairs = data.data.identical.pairs()
    for i, (k, r, corrupt) in enumerate(data.CONDITIONS):
        pair = pairs[k]
        left, right, rev = data.RULES[r]
        truth = (x[:, left] == x[:, right]) != bool(rev)
        np.testing.assert_array_equal(a["auditReceipt"][i] == "", truth[:8])
        np.testing.assert_array_equal(z["target"][i], truth[8:])
        np.testing.assert_array_equal(z["corrected"][i], truth[:8])
        assert z["minimum"][i] == int(corrupt >= 0) and z["restoredMinimum"][i] == 0
        for j in range(4):
            for value in (0, 1):
                assert truth[:8][x[:8, j] == value].sum() == 2
        scores = [sum(row[:8] != a["stored"][i]) for row in patterns]
        ids = [j for j, s in enumerate(scores) if s == min(scores)]
        assert len(ids) == 2 and all(len(plan.HYPOTHESES[j][0]) == 2 for j in ids)
        assert not set(plan.HYPOTHESES[ids[0]][0]).intersection(
            plan.HYPOTHESES[ids[1]][0]
        )
        np.testing.assert_array_equal(np.flatnonzero(v["keep"][i]), ids)
        good = patterns[ids]
        assert (good[0, :8] == good[1, :8]).all() and (good[0, 8:] != good[1, 8:]).all()
        expected = np.full((3, 8), 0.5)
        for arm, allowed in enumerate((range(8), range(16))):
            index = min(
                allowed, key=lambda j: (int(good[0, j] == good[1, j]), tuple(x[j]))
            )
            assert v["selected"][i, arm] == index
            probe = b["probe"][i, arm] == ""
            assert truth[index] == probe
            selected = [j for j in ids if patterns[j, index] == probe]
            np.testing.assert_array_equal(np.flatnonzero(b["keep"][i, arm]), selected)
            expected[arm + 1] = patterns[selected, 8:].mean(0)
        np.testing.assert_array_equal(expected, b["prob"][i])
        np.testing.assert_array_equal(b["held"][i], np.arange(8) != index - 8)
        for col, j in enumerate(np.flatnonzero(b["held"][i])):
            for arm in range(3):
                fix = int(expected[arm, j] < 0.5)
                msg = data.data.base.observe(pair, int(not truth[j + 8]), 2, fix)
                assert msg == b["repair"][i, arm, col]
                assert (msg == "") == z["exact"][i, arm, col]
        np.testing.assert_array_equal(z["loss"][i], [0.25, 0.25, 0.0])
    assert z["passed"].all()
    return len(distinct)


def main():
    mods = ((6136, data), (6137, plan), (6138, actions), (6139, score))
    for n, m in mods:
        replay.compare(m.DEST, PINS[n], m.report()[1])
    a, v, b, z = [io.load(m.DEST, PINS[n]) for n, m in mods]
    print("Distinct histories", verify(a, v, b, z), "settings", len(z["passed"]))
    print(
        "Held success",
        z["exact"].sum((0, 2)).tolist(),
        "per arm",
        z["exact"][:, 0].size,
    )


if __name__ == "__main__":
    main()
