"""R5901. Propagate only paid isolated replies across tools with equivalent initial alarms."""

import numpy as np
import rtm_priority_sharing_plan as plan
import rtm_priority_trial as trial

io = plan.io
DEST = plan.first.base.data.prior.file(5901, "sharing-score")


def losses(v, e, out):
    y = out["truth"][0].reshape(2, 12, 4)
    np.testing.assert_array_equal(out["truth"][1], 1 - out["truth"][0])
    np.testing.assert_array_equal(y[0], 1 - y[1])
    # Each tool is the only alert in some pattern. Each isolated potential
    # reply is measured for both priority orders and both code assignments.
    np.testing.assert_array_equal(v["request"][0], True)
    np.testing.assert_array_equal(out["probe"][1], 2)
    answers = out["probe"][0]
    np.testing.assert_array_equal(
        answers, np.broadcast_to(np.arange(2)[:, None], answers.shape)
    )
    reply = np.stack([answers[0, 1 - c, c, :] for c in (0, 1)])
    checked = np.take_along_axis(
        v["checked"], reply[None, None, :, :, None].astype(int), axis=2
    )
    paid = ((checked - y) ** 2).mean((-1, 2)) + plan.first.PRICE / 4
    quiet = ((v["quiet"][:, :, None] - y) ** 2).mean(-1)
    unalert = quiet[:, :, 0] * (1 - e["quiet"][0]) + quiet[:, :, 1] * e["quiet"][0]
    risk = ((v["other"][:, :, :, :, None] - y) ** 2).mean(-1)
    # The response law is exchangeable given the number of purchased alerts.
    # No policy sees the simulated prior or the unobserved state.
    expected = np.zeros((2, 5, 4, 3, 3, 12))
    for b, (bits, mass) in enumerate(zip(e["bits"], e["mass"], strict=True)):
        k = int((bits < 2).sum())
        for j, r in enumerate(e["rates"]):
            # Conditional probabilities multiplied by the probability of the
            # response branch. Both the reply identity and its likelihood matter.
            one = (1 - r) * mass[0] * 0.5 + r * mass[1] * e["risk"][b, 1]
            zero = (1 - r) * mass[0] + r * mass[1] - one
            expected[:, :, k, j] += (
                zero * risk[:, :, b, :, 0] + one * risk[:, :, b, :, 1]
            )
    return unalert, paid, expected


def evaluate(v, e, out):
    quiet, paid, open_risk = losses(v, e, out)
    grid = e["grid"].astype(bool)
    w = e["weight"]
    mask = v["mask"]
    if (mask & ~grid).any():
        raise ValueError("Only alerted tools may be inspected")
    n = mask.sum(-1)
    np.testing.assert_array_equal(
        n, np.broadcast_to(np.minimum(np.arange(4)[:, None], grid.sum(-1)), n.shape)
    )
    bought = np.einsum("ijagt,g->ijat", mask, w)
    absent = w @ (~grid)
    cost = (quiet[:, :, None, :] * absent + paid[:, :, None, :] * bought)[
        :, :, :, None, None, :
    ]
    cost = np.broadcast_to(cost, (2, 5, 4, 3, 3, 12)).copy()
    remaining = grid & ~mask
    total = absent + bought
    for k in range(4):
        weight = np.einsum("ijagt,ijag->ijat", remaining, (n == k) * w)
        cost += weight[:, :, :, None, None, :] * open_risk[:, :, None, k]
        total += weight
    np.testing.assert_allclose(total, 1, atol=2e-13, rtol=0)
    # At zero probes, nothing can identify the regime. With independent local
    # assignments, retaining the conditional mean 0.5 minimizes unobserved risk.
    np.testing.assert_allclose(
        cost[:, :, 0],
        np.broadcast_to(cost[:, :, 0, :1, :1], cost[:, :, 0].shape),
        atol=1e-12,
        rtol=0,
    )
    if (cost[:, :, :, 0] + 1e-12 < cost[:, :, :, 0, :1]).any():
        raise ValueError("Propagation advantage under independent assignments")
    # Jointly averaging over the three truth settings makes the adaptive
    # prior correct for the mean. It need not fix miscalibrated semantics.
    pooled = cost[:, :, 3].mean(2)
    policy = pooled[:, 1, :2] - pooled[:, 1, 2:3]
    internal = pooled[:, 1:, 2] - pooled[:, :1, 2]
    diff = np.concatenate([policy, internal], axis=1)
    delta = diff.mean(-1)
    se = diff.std(axis=-1, ddof=1) / np.sqrt(12)
    passed = (delta >= 0.005) & (delta - 2 * se > 0)
    return {
        "tool": cost,
        "mean": cost.mean(-1),
        "count": bought.sum(-1),
        "delta": delta,
        "se": se,
        "pass": passed,
        "decisions": np.array([passed[:, :2].all(), passed[:, 2:].all()]),
    }


def report():
    pins = plan.first.base.locks.PINS
    e = io.load(plan.state.DEST, pins[5899])
    v = io.load(plan.DEST, pins[5900])
    obs = trial.observe()
    old = io.load(plan.state.prior.DEST, pins[5895])
    for k, x in obs.items():
        np.testing.assert_array_equal(x, old[k])
    probe = trial.purchase(v["request"])
    targets = trial.targets()
    prev = io.load(plan.first.base.data.prior.file(5891, "retrieval-score"), pins[5891])
    for k, x in targets.items():
        np.testing.assert_array_equal(x, prev[k])
    out = {**probe, **targets}
    raw = evaluate(v, e, out)
    return {
        "run": 5901,
        "registration": plan.state.REG,
        "plan": pins[5900],
        "models": plan.first.base.primary.MODELS,
        "arms": plan.first.ARMS,
        "rules": plan.state.RULES,
        "rates": e["rates"].tolist(),
        "decisions": raw["decisions"].tolist(),
        "axes": "mean: model,reader,cap,true shared prior,transfer policy. delta: direct local and common versus direct adaptive, then other adaptive readers versus internal.",
    }, {**raw, **out}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
