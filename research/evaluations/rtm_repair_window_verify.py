"""R6169. Reproduce every action and compare time profiles to an independent law."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_window_detail as detail

score = detail.score
policy = detail.policy
history = score.history
io = detail.io
PINS = detail.PINS
eq = np.testing.assert_array_equal


def verify(p, b, h, s, d):
    fault, flip = np.indices((2, 2))
    mask = np.broadcast_to(p["buy"][..., None, None], b["success"].shape)
    eq(mask, b["probeIndex"] >= 0)
    eq(b["seen"], np.where(mask, 2 * (fault ^ flip) - 1, 0))
    eq(
        b["text"][b["probeIndex"][mask]] == "",
        np.broadcast_to(fault, mask.shape)[mask] == 1,
    )
    eq(b["text"][b["finalIndex"]] == "", b["success"])
    eq(np.where(mask, flip == 0, p["first"][..., None, None] == fault), b["success"])
    for i in range(1, 3):
        eq(p["buy"][i], p["buy"][0])
        eq(b["success"][i], b["success"][0])
    # Independently sum over possible prior conflicts. With disagreement
    # the base always buys, hence the conditional terminal error is .10.
    state = h["states"][:, 128:]
    latent = np.array([history.audit._latent(q) for q in (5, 12)], float)[state]
    prob, err = latent[..., 0], latent[..., 1]
    for j, n in enumerate(policy.WINDOWS):
        history.audit.verify(n, h[f"pmf{n}"], p[f"take{n}"])
        prior = h[f"pmf{n}"][..., ~p[f"take{n}"]].sum(-1)
        use = 1 - prior * (1 - prob)
        fail = prior * err + 0.1 * use
        metrics = np.stack([fail, use, fail + 0.04 * use], -1)
        np.testing.assert_allclose(
            s["value"][j],
            np.repeat(metrics[:, :, None, :], 3, axis=2),
            atol=1e-12,
            rtol=0,
        )
    np.testing.assert_allclose(d["avg"], s["value"].sum((1, 2)) / 768, atol=1e-12)
    cost = s["value"][..., 2]
    for j in range(3):
        x = cost[0, :, :, j]
        limit = cost[-1, :, :, j]
        tail = max(
            (x[r, k - 64 : k] - limit[r, k - 64 : k]).mean()
            for r in range(2)
            for k in (128, 256, 384)
        )
        checks = [cost[t, :, :, j].mean() - x.mean() >= 0.01 for t in (3, 4)] + [
            (x - limit).mean() <= 0.015,
            tail <= 0.01,
        ]
        eq(checks, d["rules"][0, j])
        assert all(checks) == d["passed"][j]
    print(
        "Verified checks",
        int(mask.sum()),
        "repairs",
        int(mask.size),
        "cost",
        d["avg"][:, 0, -1],
        "passed",
        d["passed"],
    )


def main():
    mods = (
        (6164, policy),
        (6165, score.actions),
        (6166, history),
        (6167, score),
        (6168, detail),
    )
    for n, m in mods:
        replay.compare(m.DEST, PINS[n], m.report()[1])
    verify(*(io.load(m.DEST, PINS[n]) for n, m in mods))


if __name__ == "__main__":
    main()
