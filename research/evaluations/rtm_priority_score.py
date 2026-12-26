"""R5897. Compare an isolated intervention to a repeated ambiguous observation."""

import numpy as np
import rtm_priority_plan as plan
import rtm_priority_trial as trial

obs = plan.obs
io = plan.io
DEST = plan.base.data.prior.file(5897, "priority-score")


def selected_mass(mask, grid, weight):
    """Integrate the other eleven reports without assuming independent selections."""
    if (
        mask.dtype != bool
        or mask.shape != (2, 5, 7, 4096, 12)
        or (mask.sum(-1) > plan.CAP).any()
        or mask[:, :, [1, 4, 5, 6]].any()
    ):
        raise ValueError("Invalid verification budget")
    np.testing.assert_array_equal(mask[:, :, 0], mask[:, :, 2])
    return np.stack(
        [
            np.einsum("ijkxt,xt->ijkt", mask, (grid == b) * weight[:, None])
            for b in range(2)
        ],
        axis=-2,
    )


def rebuild(p, world, seen, kind, reply):
    """Recompute using only the visible report, the active evidence and a fixed prior."""
    if seen not in (0, 1) or kind not in (0, 1) or reply not in (None, 0, 1):
        raise ValueError("Invalid or unobserved reply")
    order, flip = np.indices((2, 2))
    consistent = (order ^ flip) == seen
    if reply is not None:
        consistent &= (flip if kind == 0 else (order ^ flip)) == reply
    weights = world * consistent
    if not weights.sum() > 0:
        raise ValueError("Contradictory evidence")
    posterior = weights / weights.sum()
    q = posterior[:, 1].sum()
    return q + (1 - 2 * q) * p, posterior


def compare(tool):
    def pair(d):
        delta = d.mean(-1)
        se = d.std(-1, ddof=1) / np.sqrt(12)
        return delta, se, (delta >= 0.005) & (delta - 2 * se > 0)

    # Primary policy contrasts use direct reading and distinct strategies.
    policy = tool[:, 1, [1, 3]] - tool[:, 1, :1]
    internal = tool[:, 1:, 0] - tool[:, :1, 0]
    diff = np.concatenate([policy, internal], axis=1)
    delta, se, passed = pair(diff)
    return {
        "delta": delta,
        "se": se,
        "pass": passed,
        "decisions": np.array([passed[:, :2].all(), passed[:, 2:].all()]),
    }


def evaluate(v, e, a):
    target = a["truth"]
    np.testing.assert_array_equal(target[1], 1 - target[0])
    np.testing.assert_array_equal(target[:, 0], 1 - target[:, 1])
    replies = a["probe"]
    np.testing.assert_array_equal(replies[:, 0], replies[:, 1])
    np.testing.assert_array_equal(
        replies == 2,
        np.broadcast_to(~v["request"][:, None, None, None, :], replies.shape),
    )
    mass = selected_mass(v["mask"], e["grid"], e["weight"])
    cost = np.zeros((2, 5, 7, 12))
    restored = 0
    for s, c, t in np.ndindex(2, 2, 12):
        bit = e["observed"][0, s, c, t]
        y = target[0, c, 4 * t : 4 * t + 4]
        prior = v["initial"][:, :, :, bit, t]
        err = ((prior - y) ** 2).mean(-1)
        risk = err * e["alert"][bit]
        for j, kind in [(0, 0), (2, 1), (3, 0)]:
            spent = mass[:, :, j, bit, t]
            if not spent.any():
                continue
            b = int(replies[kind, 0, s, c, t])
            if kind == 0 and (b != c or bit ^ b != s):
                raise ValueError("Isolated check failed to distinguish causes")
            before = prior[:, :, j]
            args = (v["p"][:, :, t], e["world"], bit, kind)
            after, hypotheses = rebuild(*args, b)
            withdrawn, unverified = rebuild(*args, None)
            expected = before if kind else v["response"][:, :, b, t]
            np.testing.assert_array_equal(after, expected)
            np.testing.assert_array_equal(withdrawn, before)
            np.testing.assert_array_equal(unverified, e["conditional"][bit])
            assert np.count_nonzero(hypotheses) == 1 + kind
            recovered, weights = rebuild(*args, b)
            np.testing.assert_array_equal(recovered, after)
            np.testing.assert_array_equal(weights, hypotheses)
            restored += 1
            changed = ((after - y) ** 2).mean(-1) + plan.PRICE / 4
            risk[:, :, j] += spent * (changed - err[:, :, j])
        cost[:, :, :, t] += risk * e["conditional"][bit, s, c]
    # No repeat can distinguish the two causes. Its additional cost is known.
    count = mass.sum((-2, -1))
    means = cost.mean(-1)
    np.testing.assert_allclose(
        means[:, :, 2] - means[:, :, 1],
        count[:, :, 2] * plan.PRICE / 48,
        rtol=0,
        atol=1e-12,
    )
    # Blind to alerts, posterior-only and useful isolated checks admit a second,
    # analytic calculation using the conditional variance of the hidden code.
    loss = ((v["p"] - target[0, 0].reshape(12, 4)) ** 2).mean(-1)
    np.testing.assert_allclose(cost[:, :, 6], 0.1875 + 0.25 * loss, atol=1e-12, rtol=0)
    for j in (0, 1, 3):
        check = np.zeros_like(loss)
        for b, q in enumerate(e["q"]):
            base = q * (1 - q) + (1 - 2 * q) ** 2 * loss
            check += e["alert"][b] * base + mass[:, :, j, b] * (
                loss + plan.PRICE / 4 - base
            )
        np.testing.assert_allclose(check, cost[:, :, j], atol=1e-12, rtol=0)
    return {
        "tool": cost,
        "mean": means,
        "count": count,
        "mass": mass,
        "restoreChecks": np.array(restored),
        **compare(cost),
    }


def report():
    pin = plan.base.locks.PINS
    state = io.load(obs.DEST, pin[5895])
    v = io.load(plan.DEST, pin[5896])
    fixed = plan.prepare(v["p"], state["grid"], state["q"])
    for key in ("mask", "request", "initial", "response"):
        np.testing.assert_array_equal(fixed[key], v[key])
    probes = trial.purchase(v["request"])
    actual = trial.targets()
    prev = io.load(plan.base.data.prior.file(5891, "retrieval-score"), pin[5891])
    for k in actual:
        np.testing.assert_array_equal(prev[k], actual[k])
    raw = evaluate(v, state, {**probes, **actual})
    return {
        "run": 5897,
        "registration": obs.REG,
        "source": pin[5896],
        "initial": pin[5895],
        "models": plan.base.primary.MODELS,
        "arms": plan.ARMS,
        "rules": plan.RULES,
        "decisions": raw["decisions"].tolist(),
        "probeColumns": trial.PROBE_COLUMNS,
        "targetColumns": trial.TARGET_COLUMNS,
        "axes": "mean and count: model,reader,policy. delta and se: posterior and randomized conflict versus separate under direct, followed by four readers versus internal under separate. restoreChecks counts controller forecasts, not model reruns.",
    }, {**raw, **probes, **actual}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
