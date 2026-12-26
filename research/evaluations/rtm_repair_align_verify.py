"""R6109. Replay aligned and suppressed propagation from each observed copy."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_align_score as score

plan = score.plan
actions = score.actions
io = score.io
PINS = score.PINS


def verify(v, raw, z):
    cards = v["cards"]
    target = plan.fresh.schedule() < 2
    np.testing.assert_array_equal(raw["exact"], raw["choice"] == target)
    if np.any(v["selected"] < 0) or v["selected"].max() > 3:
        raise ValueError("Unexpected inspection")
    for m, h, k in np.ndindex(v["selected"].shape):
        index = v["selected"][m, h, k]
        y = raw["yes"][m, h, k]
        if y != target[k, index]:
            raise ValueError("Incorrect receipt")
        left, right = cards[h, k, index]
        for t in range(4):
            x0, x1 = cards[h, k, t]
            sign = 0
            if left and right and left != right:
                if (x0, x1) == (left, right):
                    sign = 1
                elif (x0, x1) == (right, left):
                    sign = -1
            if sign != raw["orientation"][m, h, k, t]:
                raise ValueError("Incorrect record association")
            for r in range(5):
                a, b = (v[key][m, r, h, k] for key in ("p", "q"))
                rev = (b[index] > a[index]) if y else (1 - b[index] > 1 - a[index])
                item = a[t] >= 0.5
                hard = (b if rev else a)[t] >= 0.5
                aligned = (
                    hard
                    if sign == 1
                    else ((a if rev else b)[t] >= 0.5 if sign == -1 else item)
                )
                hidden = item
                if v["separate"][h, t]:
                    hard = aligned = hidden = v["off"][m, k, t] >= 0.5
                expected = [item, hard, aligned, hidden] if t != index else [y] * 4
                if not np.array_equal(expected, raw["choice"][m, r, :, h, k, t]):
                    raise ValueError("Incorrect repair or hidden-link propagation")
    old = io.load(score.previous.actions.DEST, PINS[6102])
    exact = raw["exact"].copy()
    exact[:, :, 3] = exact[:, :, 2]
    exact[:, 0, 1] = old["exact"][:, 0, 1]
    check = score.previous.independent
    result = check.verify(exact)
    for key, value in result.items():
        np.testing.assert_array_equal(value, z[key])
    correct = raw["exact"][:, 0, 1:3, 16:].sum((-3, -1))
    difference = correct[:, 1] - correct[:, 0]
    np.testing.assert_array_equal(
        result["candidate"] & check._clear(difference, 5), z["passed"]
    )
    np.testing.assert_allclose(
        difference.mean(-1) / 48, z["extraGain"], rtol=0, atol=1e-14
    )
    # Reversing a shared set of both labels leaves all relative alignments intact.
    for idx in v["selected"]:
        orig, swapped = [
            plan.orientation(s.reshape(-1, 4, 2), idx.ravel())
            for s in (cards, cards[..., ::-1])
        ]
        np.testing.assert_array_equal(orig, swapped)
    return (raw["orientation"] == 0).sum()


def main():
    for n, mod in ((6106, plan), (6107, actions), (6108, score)):
        replay.compare(mod.DEST, PINS[n], mod.report()[1])
    v, raw, z = (
        io.load(m.DEST, PINS[n])
        for n, m in ((6106, plan), (6107, actions), (6108, score))
    )
    missing = verify(v, raw, z)
    print(
        "Replayed inspections",
        raw["yes"].size,
        "field repairs",
        raw["choice"].size,
        "unidentified visible records",
        missing,
    )
    print("Policy", z["passed"], "unique", z["unique"])


if __name__ == "__main__":
    main()
