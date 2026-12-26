"""R5910. Integrate fallible checks over true flips, historical counts and reports."""

import numpy as np
import rtm_noisy_plan as plan
import rtm_prefix_locks as locks

io = plan.io
DEST = plan.base.data.prior.file(5910, "noisy-score")


def losses(v, events):
    p, m, pred = v["prob"], v["mask"], v["prediction"]
    answer = events["truth"]
    clean = events["reply"]
    if answer.shape != (3, 2, 2, 48) or not np.isin(answer, (0, 1)).all():
        raise ValueError("Expected both mappings of each target")
    np.testing.assert_array_equal(answer[:, :, 1], 1 - answer[:, :, 0])
    np.testing.assert_array_equal(answer[:, 1], 1 - answer[:, 0])
    np.testing.assert_array_equal(
        clean, np.where(v["original"][..., None, :], np.arange(2)[:, None], 2)
    )
    if (m & ~v["original"]).any():
        raise ValueError("Unpurchased report")
    if pred.shape != (2, *m.shape) or not ((pred >= 0) & (pred <= 1)).all():
        raise ValueError("Invalid probabilistic output")
    pre = plan.Q + (1 - 2 * plan.Q) * p
    for report in range(2):
        np.testing.assert_array_equal(
            pred[report][~m], np.broadcast_to(pre, m.shape)[~m]
        )
    risk = np.zeros(m.shape)
    actual = v["grid"][:, None, None, None, None, None]
    for flip, weight in enumerate((1 - plan.Q, plan.Q)):
        truth = answer[:, None, None, :, flip, :]
        observed = clean[..., flip, :]
        for report in range(2):
            # An unbought report has no predictive effect. Give it a point mass at 0.
            likelihood = np.where(
                m, np.where(observed == report, 1 - actual, actual), float(report == 0)
            )
            risk += weight * likelihood * (pred[report] - truth) ** 2
    risk += plan.PRICE * m
    # Combine the two orientations and four prompts before treating a tool as one unit.
    tools = risk.reshape(6, 9, 6, 3, 2, 2, 2, 12, 4).mean((6, 8))
    purchases = m.sum(axis=-1).mean(-1)
    avg = np.einsum("shj,phj...->sp...", v["weights"], tools)
    count = np.einsum("shj,phj...->sp...", v["weights"], purchases)
    by_rate = np.einsum("shj,phj...->spj...", v["weights"] * 6, tools.mean(-1))
    np.testing.assert_allclose(by_rate.mean(2), avg.mean(-1), rtol=0, atol=1e-12)
    np.testing.assert_allclose(avg[0, 0].mean(-1), events["before"], rtol=0, atol=1e-12)
    for i in (1, 5):
        np.testing.assert_allclose(by_rate[0, i, 0], events["post"], rtol=0, atol=1e-12)
    for i in (0, 1, 2, 5):
        np.testing.assert_allclose(avg[0, i], avg[1, i], rtol=0, atol=1e-12)
    # Pool only the common direct readout. Each internal row is suite-specific.
    direct = avg[..., 0, :].transpose(0, 1, 3, 2, 4).reshape(2, 6, 2, 36)
    paired = direct[:, :4] - direct[:, 4:5]
    diff = paired.mean(-1)
    se = paired.std(axis=-1, ddof=1) / 6
    passed = (diff >= 0.005) & (diff > 2 * se)
    return {
        "tool": avg,
        "count": count,
        "byRate": by_rate,
        "direct": direct.mean(-1),
        "delta": diff,
        "se": se,
        "passed": passed,
    }


def report():
    import rtm_noisy_archive as archive
    import rtm_noisy_audit as audit

    lock = locks.PINS[5909]
    v = io.load(plan.DEST, lock)
    events = archive.observations()
    raw = losses(v, events)
    error = audit.verify(v["prob"], v["mask"], v["rate"], raw["tool"], events["truth"])
    if not 0 <= error <= 1e-12:
        raise ValueError("Conditional variance audit failed")
    return {
        "registration": plan.REG,
        "run": 5910,
        "sources": [5857, 5874, 5891],
        "plan": lock,
        "policies": plan.POLICIES,
        "models": plan.base.primary.MODELS,
        "auditError": float(error),
        "passesStable": bool(raw["passed"][0].all()),
        "axes": "tool stable or independent,policy,suite,model,direct or suite internal,tool. count omits tool. byRate adds true error index after policy. direct and comparisons stable or independent,policy,model. delta control minus adaptive.",
    }, {**raw, **events}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
