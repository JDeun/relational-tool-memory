"""R6011. Reconstruct event reports, posterior odds, repairs, costs and Brier scores."""

import numpy as np
import rtm_dispatch_verify as ref
import rtm_identifier_verify as replay
import rtm_patch_breakdown as breakdown
import rtm_patch_weights as profile

s = breakdown.s
d = s.d


def check(v, r, diag, *, feed=s.plan.feed, number=6005, cases=s.CASES):
    order = np.argsort(s.plan.feed.source.base.mix())
    ids = np.r_[order, 96 + order]
    choice = np.take(v["decisions"], ids, axis=4)
    x = v["sender"][..., ids].reshape(2, 9, 2, 4, 48, 4)
    fs = d.io.load(feed.DEST, d.PINS[number])
    error = cases[0][1]
    ratio = (1 - error) / error
    for i, name in enumerate(d.feed.MODELS):
        baseline = (1 + fs[name + "_prior"]) / 2
        for bit, likelihood in enumerate((1 / ratio, ratio)):
            odds = baseline / (1 - baseline) * likelihood
            post = odds / (1 + odds)
            np.testing.assert_allclose(
                2 * post - 1, fs[name + "_axes"][bit, :, 0], atol=1e-12, rtol=0
            )
            for h, q in enumerate((1 / 14, 5 / 14, 9 / 14, 13 / 14)):
                prob = q * post + (1 - q) * (1 - post)
                np.testing.assert_allclose(
                    np.where(fs[name + "_axes"][bit, :, 1] > 0, prob, 1 - prob),
                    v["sender"][i, 2, bit, h],
                    atol=1e-12,
                    rtol=0,
                )
    np.testing.assert_array_equal(r["wires"][:, :, 0], r["wires"][:, :, 2])
    np.testing.assert_array_equal(
        r["wires"][:, :, 0] != r["wires"][:, :, 1], r["witness"]
    )
    np.testing.assert_array_equal(r["witness"], np.tile([0, 1], (4, 1)))
    bits, status = ref.counterfactuals()
    np.testing.assert_array_equal(r["two"][..., 2], 0)
    # Keep the physical branch, including unselected actions, independent of weights.
    for field in (0, 1):
        rows = choice[:, :, :, :, 96 * field : 96 * field + 96]
        np.testing.assert_array_equal(rows, r["choice"][:, :, field])
        for f, state in np.ndindex(4, 4):
            probe, no, yes = np.moveaxis(rows[..., f, :], -1, 0)
            if np.any(probe == 0):
                raise ValueError("Missing target inspection")
            answer = bits[f, probe, state]
            action = np.where(answer, yes, no)
            value = status[f, state, action, np.arange(96) // 4]
            for key, expected in (
                ("bit", answer),
                ("action", action),
                ("status", value),
            ):
                np.testing.assert_array_equal(
                    expected, r[key][:, :, field, ..., f, state]
                )
    mass = np.stack([profile.weights(*case) for case in cases])
    np.testing.assert_allclose(mass, r["mass"], atol=1e-12, rtol=0)
    # Check the two-stage fees and probability scores without using the scorer.
    counts = np.zeros_like(r["freq"])
    loss = np.zeros_like(diag["loss"])
    for b, h, j, t in np.ndindex(2, 4, 4, 4):
        result = r["status"][:, :, :, b, h, j::4, :, t].reshape(2, 9, 48, 4)
        weight = mass[:, b, h, j, t][None, None, :, None]
        for k in range(4):
            counts[..., k] += weight * (result == k).sum(-1)[:, :, None, :] / 64
        if t in (1, 2):
            loss += weight * (x[:, :, b, h, :, j][:, :, None, :] - (t == 2)) ** 2 / 11.2
    for arm in (4, 8):
        counts[:, arm] = (7 * counts[:, arm] + np.array([1, 0, 0, 0])) / 8
    np.testing.assert_allclose(loss, diag["loss"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(counts, r["freq"], rtol=0, atol=1e-12)
    pair = counts @ np.array([0.0, 1.0, 2.0, 0.65]) + 0.0675
    gap = abs(pair - r["pair"]).max()
    if gap > 1e-12:
        raise ValueError("Cost mismatch")
    np.testing.assert_allclose(pair.mean(-1), r["cost"], rtol=0, atol=1e-12)
    endpoint = diag["endpoints"][:, 0]
    target = pair[:, 8, 0].mean(-1)
    np.testing.assert_allclose(
        endpoint[:, 0] + diag["cross"] * (endpoint[:, 1] - endpoint[:, 0]), target
    )
    np.testing.assert_allclose(
        endpoint @ np.array([1 - error, error]), pair[:, 0, 0].mean(-1)
    )
    rates = counts.mean(-2)
    for i in range(2):

        def wins(k, j, stress, i=i):
            diff = pair[i, j] - pair[i, k]
            z = diff[0]
            se = np.linalg.norm(z - z.mean()) / np.sqrt(48 * 47)
            return (
                z.mean() >= 0.005
                and z.mean() > 2 * se
                and rates[i, k, 0, 2] <= rates[i, j, 0, 2] + 1e-12
                and (not stress or np.all(diff[1:].mean(-1) >= -0.005 - 1e-12))
            )

        if (
            all(wins(0, j, True) for j in (1, 2, 3, 5, 6)) != r["keep"][i]
            or wins(2, 3, False) != r["prior"][i]
        ):
            raise ValueError("Gate mismatch")
    return gap


def main():
    for n, mod in ((6005, s.plan.feed), (6008, s.plan), (6009, s), (6010, breakdown)):
        replay.compare(mod.DEST, d.PINS[n], mod.report()[1])
    v = d.io.load(s.plan.DEST, d.PINS[6008])
    r = d.io.load(s.DEST, d.PINS[6009])
    diag = d.io.load(breakdown.DEST, d.PINS[6010])
    print(
        "Checked",
        r["status"].size,
        "outcomes,",
        r["pair"].size,
        "costs, max error",
        check(v, r, diag),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
