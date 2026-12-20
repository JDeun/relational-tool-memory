"""R6009. Compare one shared role test with a second check on a single target."""

import numpy as np
import rtm_clause_outcome as task
import rtm_dispatch_witness_score as reference
import rtm_patch_plan as plan
import rtm_patch_probe as intervention

d = plan.d
DEST = d.file(6009, "patch-score")
CASES = (
    (0.25, 0.10, False),
    (0.0, 0.1, False),
    (0.5, 0.1, False),
    (1.0, 0.1, False),
    (0.25, 0.25, False),
    (0.25, 0.5, False),
    (0.25, 0.1, True),
)
CONTROLS = (1, 2, 3, 5, 6)


def weights(switch, error, flip):
    # Canonical ordering: +--+ if physical roles are as stated.
    h = d.policy.Q
    mass = np.zeros((2, 4, 4, 4))
    for change, prob in enumerate((1 - switch, switch)):
        align = np.array([1, -1, -1, 1]) * ((-1) ** (change + int(flip)))
        role = np.array([1, 1, 0, 0]) ^ change
        joint = d.policy.states(0.5 + np.outer(h - 0.5, align))
        report = np.where(np.arange(2)[:, None] == role, 1 - error, error)
        mass += prob * joint[None] * report[:, None, :, None]
    np.testing.assert_allclose(mass.sum((0, 3)), 1, atol=1e-12, rtol=0)
    return mass


def execute(v, witness):
    idx = np.argsort(plan.feed.source.base.mix())
    slices = []
    for b in (0, 1):
        for route in (0, 1):
            selected = np.stack(
                [v["decisions"][:, :, witness[f, route], :, :, f, :] for f in range(4)],
                axis=-2,
            )
            choice = np.take(selected, idx + 96 * b, axis=3)
            slices.append({"choice": choice, **task.execute(choice)})
    return {
        k: np.stack([z[k] for z in slices], 2).reshape(
            2, 9, 2, 2, *slices[0][k].shape[2:]
        )
        for k in slices[0]
    }


def average(y, mass):
    if y.shape != (2, 9, 2, 2, 4, 96, 4, 4):
        raise ValueError("Wrong outcome shape")
    grouped = y.reshape(2, 9, 2, 2, 4, 24, 4, 4, 4)
    return (
        np.einsum("macbhndfs,wbhds->mawcn", grouped, mass, optimize=True) / 64
    ).reshape(2, 9, len(mass), 48)


def cost(status, mass):
    amounts = d.policy.p.COST[status] / 100 + 0.06
    single = average(amounts, mass)
    pair = single + 0.06 / 8
    focused = list(plan.FOCUS)
    pair[:, focused] = (7 * single[:, focused] + 0.12) / 8
    rate = np.stack(
        [average((status == k).astype(float), mass) for k in range(4)], axis=-1
    )
    rate[:, focused] *= 7 / 8
    rate[:, focused, :, :, 0] += 1 / 8
    np.testing.assert_allclose(rate.sum(-1), 1, rtol=0, atol=1e-12)
    return pair, rate


def judge(pair, rate):
    risks = pair.mean(-1)
    rates = rate.mean(-2)
    diff = pair - pair[:, :1]
    se = diff.std(-1, ddof=1) / np.sqrt(48)
    delta = diff.mean(-1)
    valid = (
        (delta[:, :, 0] >= 0.005)
        & (delta[:, :, 0] > 2 * se[:, :, 0])
        & (rates[:, :, 0, 2] + 1e-12 >= rates[:, :1, 0, 2])
        & (delta[:, :, 1:] >= -0.005 - 1e-12).all(-1)
    )
    keep = valid[:, CONTROLS].all(-1)
    old = pair[:, 3, 0] - pair[:, 2, 0]
    prior = (
        (old.mean(-1) >= 0.005)
        & (old.mean(-1) > 2 * old.std(-1, ddof=1) / np.sqrt(48))
        & (rates[:, 3, 0, 2] + 1e-12 >= rates[:, 2, 0, 2])
    )
    predict = risks[:, [4, 8], 0].min(-1)[:, None] - risks[:, [2, 3], 0] >= 0.01
    return {
        "cost": risks,
        "rates": rates,
        "se": se,
        "delta": delta,
        "keep": keep,
        "prior": prior,
        "prediction": predict,
        "valid": valid,
    }


def report():
    v = d.io.load(plan.DEST, d.PINS[6008])
    for k, z in plan.report()[1].items():
        np.testing.assert_array_equal(z, v[k])
    probe = intervention.probe()
    r = execute(v, probe["witness"])
    two = reference.targeted({"double": np.array([[0, 1], [2, 0]])})
    mass = np.stack([weights(*x) for x in CASES])
    pair, rate = cost(r["status"], mass)
    stats = judge(pair, rate)
    return {
        "run": 6009,
        "registration": plan.feed.REG,
        "source": d.PINS[6008],
        "arms": plan.ARMS,
        "models": d.feed.MODELS,
        "cases": CASES,
        "controls": CONTROLS,
        "candidate": bool(stats["keep"].all()),
        "layout": "Raw: model, arm, field, reported route, history, notice, tool, state. Cost: model, arm, scenario. Scenario triples: role reversal probability, report error probability, history reversal.",
    }, {**probe, **r, "two": two, "mass": mass, "pair": pair, "freq": rate, **stats}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
