"""R6016. Measure the value of prior experience separately when a probe disagrees."""

import numpy as np
import rtm_doubt_plan as plan
import rtm_patch_score as s

d = plan.d
DEST = d.file(6016, "doubt-score")
CASES = (
    (0.25, 0.25, False),
    (0.0, 0.25, False),
    (0.5, 0.25, False),
    (1.0, 0.25, False),
    (0.25, 0.1, False),
    (0.25, 0.5, False),
    (0.25, 0.25, True),
)


def groups(x, y, mass, choice):
    order = np.argsort(s.plan.feed.source.base.mix())
    z = np.stack([x[name + "_prior"] for name in d.feed.MODELS]).reshape(2, 2, 96)[
        :, :, order
    ]
    prior = np.sign(z)
    if not prior.all():
        raise ValueError("An exact tie requires separate reporting")
    same = prior[:, :, None, :] == np.array([-1, 1])[:, None]
    # model, field, report, history, item, family, physical state
    w = (
        np.broadcast_to(np.tile(mass, (1, 1, 24, 1))[:, :, :, None, :], y[:, 2].shape)
        / 3072
    )
    change = (choice[:, 2] != choice[:, 3]).any(-1)
    exact = y[:, [2, 3]] == 0
    silent = y[:, [2, 3]] == 2
    gain = s.d.policy.p.COST[y[:, 3]] / 100 - s.d.policy.p.COST[y[:, 2]] / 100
    outcome = []
    for mask in (same, ~same):
        weight = w * mask[:, :, :, None, :, None, None]

        def avg(z, weight=weight):
            return (weight * z).reshape(2, -1).sum(-1)

        outcome.append(
            np.stack(
                [
                    avg(1),
                    avg(gain),
                    avg(exact[:, 0] & ~exact[:, 1]),
                    avg(~exact[:, 0] & exact[:, 1]),
                    avg(silent[:, 0] & ~silent[:, 1]),
                    avg(~silent[:, 0] & silent[:, 1]),
                    avg(change[..., None]),
                ],
                -1,
            )
        )
    return np.stack(outcome, axis=1)


def report():
    v = d.io.load(plan.DEST, d.PINS[6015])
    for k, z in plan.report()[1].items():
        np.testing.assert_array_equal(v[k], z)
    probe = s.intervention.probe()
    r = s.execute(v, probe["witness"])
    mass = np.stack([s.weights(*case) for case in CASES])
    pair, rate = s.cost(r["status"], mass)
    stats = s.judge(pair, rate)
    old = d.io.load(s.DEST, d.PINS[6009])
    for k in ("status", "choice", "action"):
        np.testing.assert_array_equal(old[k][:, [1, 4, 8]], r[k][:, [1, 4, 8]])
    x = d.io.load(plan.feed.DEST, d.PINS[6012])
    detail = groups(x, r["status"], mass[0], r["choice"])
    np.testing.assert_allclose(detail[:, :, 0].sum(1), 1, rtol=0, atol=1e-12)
    gain = stats["cost"][:, 3, 0] - stats["cost"][:, 2, 0]
    np.testing.assert_allclose(detail[:, :, 1].sum(1), gain, rtol=0, atol=1e-12)
    changed = (v["decisions"][:, 2] != v["decisions"][:, 3]).any(-1).sum((1, 2, 3, 4))
    stats["prediction"] = np.array([(changed > 0).all(), (gain >= 0.005).any()])
    missed = old["cost"][:, :, 4] - stats["cost"][:, :, 0]
    return {
        "run": 6016,
        "registration": plan.feed.REG,
        "sources": [d.PINS[n] for n in (6009, 6012, 6015)],
        "arms": s.plan.ARMS,
        "models": d.feed.MODELS,
        "cases": CASES,
        "candidate": bool(stats["keep"].all()),
        "layout": "As R6009. Group contributions: model,agree/disagree, mass,cost saved,gained exact,lost exact,added silent,avoided silent,decision changed. Error 25 percent in both runs for calibrationGain.",
    }, {
        **probe,
        **r,
        **stats,
        "pair": pair,
        "freq": rate,
        "mass": mass,
        "groups": detail,
        "changed": changed,
        "calibrationGain": missed,
        "two": s.reference.targeted({"double": np.array([[0, 1], [2, 0]])}),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
