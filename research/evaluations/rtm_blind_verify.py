"""R6028. Independent state reconstruction after hidden reliability estimation."""

import numpy as np
import rtm_blind_score as s
import rtm_dispatch_verify as direct
import rtm_identifier_verify as replay
import rtm_patch_weights as alt

d = s.d
obs = s.plan.feed.obs


def verify(v, r, h):
    bits, status = direct.counterfactuals()
    np.testing.assert_array_equal(r["bits"], bits.transpose(0, 2, 1))
    np.testing.assert_array_equal(r["raw"][..., 0], status[..., :24])
    np.testing.assert_array_equal(r["two"][..., 2], 0)
    # Each selected probe, action, and status for either possible report.
    for f, t in np.ndindex(4, 4):
        k, a, b = np.moveaxis(v["decisions"][..., f, :], -1, 0)
        answer = bits[f, k, t]
        selected = np.where(answer, b, a)
        np.testing.assert_array_equal(answer, r["bit"][..., f, t])
        np.testing.assert_array_equal(selected, r["action"][..., f, t])
        np.testing.assert_array_equal(status[f, t, selected, 0], r["status"][..., f, t])
    np.testing.assert_array_equal(h["witness"], np.tile([0, 1], (4, 1)))
    # Independently recover assignment of observations and verified role.
    draws = np.random.default_rng(601902).random((48, 16, 3))
    inv = np.argsort(obs.perm())
    rates = np.zeros_like(r["conditional"])
    for g, (switch, error) in enumerate(obs.WORLDS):
        w = alt.weights(switch, error)
        for c, assigned in enumerate((g, g ^ 1)):
            np.testing.assert_allclose(r["mass"][c, assigned], w, rtol=0, atol=1e-12)
        rows = inv[12 * g : 12 * (g + 1)]
        a, b, order = draws[12 * g : 12 * (g + 1)].transpose(2, 0, 1)
        displayed = 2 * (order < 0.5).astype(int) - 1
        truth = displayed * np.where(a < switch, -1, 1)
        np.testing.assert_array_equal(h["truth"][rows], truth)
        np.testing.assert_array_equal(
            h["signal"][rows], truth * np.where(b < error, -1, 1)
        )
        np.testing.assert_array_equal(
            h["past"][:, rows], np.sign(h["role"][:, 0, None, :16]) * displayed
        )
        # Resolve the action id directly from nominal correctness and ordered actors.
        # Sum families and physical states independently for both possible deployments.
        for ok, b, hist, j in np.ndindex(2, 2, 4, 4):
            m = ok if j < 2 else 1 - ok
            ids = 4 * rows + 2 * m + 1 - (j % 2)
            y = np.take(r["status"][:, :, b, hist], ids, axis=2)
            for c in (0, 1):
                state = r["mass"][c, g, b, hist, j]
                for k in range(4):
                    rates[:, :, c, g, :, ok, k] += ((y == k) * state).sum((-1, -2)) / 64
    targets = np.array([0, 0, 0, 0, 0, 48, 32, 80, 0, 0])[
        None, :, None, None, None, None, None
    ]
    rates = (rates * (384 - targets) + targets * np.array([1, 0, 0, 0])) / 384
    err = abs(rates - r["conditional"]).max()
    if err > 1e-12:
        raise ValueError("Conditional frequency differs")
    loss = rates @ np.array([0.0, 1.0, 2.0, 0.65]) + 464 * 0.06 / 384
    pairs = np.empty_like(r["pair"])
    for i, j in np.ndindex(2, 48):
        ok = int(h["role"][i, 0, 16 + j] > 0)
        pairs[i, :, :, j] = loss[i, ..., ok].mean((2, 3))
    np.testing.assert_allclose(pairs, r["pair"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(pairs.mean(-1), r["cost"], atol=1e-12, rtol=0)
    for i in range(2):
        for candidate, controls, gate in (
            (2, (6, 5, 4, 3, 7), "keep"),
            (0, (1, 2, 3, 8), "unique"),
        ):
            accepted = True
            for j in controls:
                x, z = pairs[i, j] - pairs[i, candidate]
                se = np.linalg.norm(x - x.mean()) / np.sqrt(48 * 47)
                accepted = (
                    accepted
                    and x.mean() >= 0.005
                    and x.mean() > 2 * se
                    and z.mean() >= -0.005 - 1e-12
                )
                accepted = (
                    accepted
                    and r["rates"][i, candidate, 0, 2] <= r["rates"][i, j, 0, 2] + 1e-12
                )
            if accepted != r[gate][i]:
                raise ValueError("Decision gate mismatch")
    return err


def main():
    for n, module in (
        (6019, obs.text),
        (6022, obs),
        (6023, s.plan.feed),
        (6026, s.plan),
        (6027, s),
    ):
        replay.compare(module.DEST, d.PINS[n], module.report()[1])
    v = d.io.load(s.plan.DEST, d.PINS[6026])
    h = d.io.load(obs.DEST, d.PINS[6022])
    r = d.io.load(s.DEST, d.PINS[6027])
    print(
        "Verified", r["status"].size, "outcomes, max conditional gap", verify(v, r, h)
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
