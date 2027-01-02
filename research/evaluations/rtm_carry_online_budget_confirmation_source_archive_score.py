"""R5671. Select paid inspections before a fixed batch of future queries."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_archive_fit as old
import rtm_carry_online_budget_confirmation_source_archive_flow as paths
import rtm_carry_online_budget_confirmation_source_archive_policy as planner

source, check, REG, trial = old.source, old.check, old.REG, old.previous
LOCK = "609ec5887b13219f3bf0f0a2c96508af1a23d82e76a041c0f82a5368c566baad"
DEST = check.ROOT / "rtm-autoresearch-5671-confirmation-source-archive_score.json"
RAW = DEST.with_suffix(".npz")
L = np.array([1, 4, 8, 16, 64, 256])
PRICE = trial.policy.AUDIT_COST
PRICES = trial.PRICES
ARMS = (
    "learned",
    "none",
    "all",
    "exact",
    "individual",
    "direct",
    "directNone",
    "directAll",
)
MODES = ("learned", "exact", "individual", "direct")
FIELDS = (*trial.FIELDS, "oldMismatch", "oldMatch", "oldCostPerQuery", "total")
GATES = ("selective", "usesRelation", "unique")


def current(u, posterior, direct, price):
    # The stop estimate uses the method's own posterior. Cell losses are
    # retained separately to score a frozen policy under an external law.
    n = len(posterior)
    losses = np.empty((n, 4, len(trial.FIELDS)))
    choices = np.empty((n, len(direct)), np.int8)
    stop = np.empty(n)
    for j in range(0, n, 1024):
        sl = slice(j, j + 1024)
        table, risk, choice = trial.policy.choose(u, posterior[sl], price)
        stop[sl] = risk.min(2).mean(1)
        choices[sl] = choice
        losses[sl] = trial.conditional(table, choice, direct[:, 0], price)
    return stop, choices, losses


def fixed(states, child, worlds):
    none = np.zeros(len(states), np.int8)
    all_old = np.where(child[:, 0, 0] >= 0, 1, np.where(child[:, 1, 0] >= 0, 2, 0))
    mass = paths.flow(states, child, np.stack([none, all_old]), worlds)
    full = (states[:, 1] + states[:, 3]) == 16
    np.testing.assert_allclose(mass[1, :, full].sum(0), 1.0, atol=1e-12, rtol=0)
    return mass


def integrate(states, mass, cell, worlds, horizons):
    # A match or mismatch label is free, its link requires one paid inspection.
    horizons = np.asarray(horizons)
    if len(mass) not in (1, len(horizons)) or mass.shape[1:] != (
        len(worlds),
        len(states),
    ):
        raise ValueError("Unexpected policy flow")
    fresh = np.einsum("lws,wc,scf->lwf", mass, worlds, cell, optimize=True)
    opened = mass @ states[:, [1, 3]].astype(float)
    paid = PRICE * opened.sum(-1) / horizons[:, None]
    score = np.empty((*paid.shape, len(FIELDS)))
    score[..., :7] = fresh
    score[..., 7:9] = opened
    score[..., 9] = paid
    score[..., 10] = paid + score[..., 1]
    return score


def check_training(states, child, posterior, worlds, cell, actions, values):
    # Independent forward recursion must agree with risk predicted at the roots.
    m0, ma = fixed(states, child, worlds)
    roots = (states[:, 1] + states[:, 3]) == 0
    if not np.allclose(posterior.sum(1), 1.0, rtol=0, atol=1e-12):
        raise ValueError("Bad training posterior")
    flow = paths.flow(states, child, actions, worlds)
    costs = np.stack(
        [
            integrate(states, mass, cell, worlds, L)[..., -1].mean(1)
            for mass in (flow, m0[None], ma[None])
        ],
        -1,
    )
    expected = (values[:, roots] @ m0[:, roots].mean(0)) / L
    np.testing.assert_allclose(costs[:, 0], expected, rtol=0, atol=1e-12)
    if (costs[:, 0:1] > costs[:, 1:] + 1e-12).any():
        raise ArithmeticError("Bayes policy loses on its own population")
    return costs, float(np.abs(expected - costs[:, 0]).max())


def summarize(scores):
    if scores.shape != (3, 2, 6, 12, 8, 11) or not np.isfinite(scores).all():
        raise ValueError("Unmatched score table")
    np.testing.assert_allclose(scores[..., 2:5].sum(-1), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        scores[..., 10], scores[..., 1] + scores[..., 9], atol=1e-12, rtol=0
    )
    audits = scores[..., 7:9].sum(-1)
    np.testing.assert_allclose(audits[..., [1, 6]], 0.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(audits[..., [2, 7]], 16.0, atol=1e-12, rtol=0)
    if (audits > 16 + 1e-12).any() or (audits < 0).any():
        raise ValueError("Exceeded archive")
    mean = scores.mean((1, 2, 3))
    gain = mean[:, 1:, -1] - mean[:, :1, -1]
    flags = np.stack(
        (
            (gain[:, :2] >= 0.001).all(1),
            gain[:, 3] >= 0.01,
            (gain[:, [2, 4, 5, 6]] >= 0.0001).all(1),
        ),
        -1,
    )
    versus = scores[..., 1:, -1] - scores[..., :1, -1]
    harm = versus < -1e-12
    result = {
        "mean": mean.tolist(),
        "gain": gain.tolist(),
        "flags": flags.tolist(),
        "byLength": scores.mean((0, 1, 3)).tolist(),
        "byPrice": scores.mean((0, 3)).tolist(),
        "lossCounts": harm.sum((1, 3)).tolist(),
        "worstExcess": (-versus).max((1, 3)).tolist(),
    }
    for i, k in enumerate(GATES):
        result[k] = bool(flags[:, i].all())
    return result, flags


def report():
    source.prev.verify(old.DEST, LOCK)
    source.prev.verify(trial.DEST, old.LOCK)
    source.prev.verify(old.old.DEST, trial.LOCK)
    _, u, direct = old.old.binding()
    with np.load(old.RAW) as f:
        states, learned, exact, train = (
            f[k] for k in ("states", "prediction", "exact", "worlds")
        )
        np.testing.assert_array_equal(f["seeds"], old.SEEDS)
    with np.load(trial.RAW) as f:
        test = f["worlds"]
        baseline = f["scores"]
        np.testing.assert_array_equal(f["arms"], trial.ARMS)
    np.testing.assert_array_equal(states, old.grid())
    np.testing.assert_array_equal(test, old.old.law.worlds(trial.TEST_M, trial.TEST_TV))
    child = planner.graph(states)
    none, all_old = fixed(states, child, test)
    scores = np.empty((3, 2, len(L), len(test), len(ARMS), len(FIELDS)))
    actions = np.empty((3, 2, 4, len(L), len(states)), np.int8)
    queries = np.empty((3, 2, 4, len(states), 32), np.int8)
    training = []
    errors = []
    for i, price in enumerate(PRICES):
        for j in range(3):
            for h, (a, model, p) in enumerate(
                (
                    (0, u[j, 0], learned[j]),
                    (3, u[j, 0], exact),
                    (4, u[j, 1], learned[j]),
                    (5, direct, exact),
                )
            ):
                if a == 5 and j:
                    scores[j, i, :, :, 5:] = scores[0, i, :, :, 5:]
                    actions[j, i, h] = actions[0, i, h]
                    queries[j, i, h] = queries[0, i, h]
                    continue
                stop, query, cells = current(model, p, direct, price)
                action, value = planner.solve(states, child, p, stop, L, price=PRICE)
                actions[j, i, h], queries[j, i, h] = action, query
                mass = paths.flow(states, child, action, test)
                scores[j, i, :, :, a] = integrate(states, mass, cells, test, L)
                if a in (0, 5):
                    scores[j, i, :, :, a + 1] = integrate(
                        states, none[None], cells, test, L
                    )
                    scores[j, i, :, :, a + 2] = integrate(
                        states, all_old[None], cells, test, L
                    )
                if a == 5:
                    cost, err = check_training(
                        states, child, exact, train, cells, action, value
                    )
                    training.append(cost.tolist())
                    errors.append(err)
        print("checked price", price, flush=True)
    np.testing.assert_allclose(
        scores[:, :, :, :, 7, :7],
        np.broadcast_to(baseline[:, :, None, :, 6, :], scores[:, :, :, :, 7, :7].shape),
        rtol=0,
        atol=1e-12,
    )
    doc, flags = summarize(scores)
    doc.update(
        run=5671,
        registration=REG,
        source=LOCK,
        arms=ARMS,
        seeds=old.SEEDS,
        fields=FIELDS,
        prices=PRICES,
        horizons=L.tolist(),
        archivePrice=PRICE,
        training=training,
        recursionMax=errors,
        modes=MODES,
        gates=GATES,
        axes={
            "scores": "seed price horizon testWorld arm field",
            "actions": "seed price mode horizon state (0 stop 1 mismatch 2 match)",
            "queries": "seed price mode state case (0 skip 1 audit 2 sentinel)",
            "mean": "seed arm field",
            "byLength": "horizon arm field",
            "byPrice": "price horizon arm field",
            "training": "price horizon (direct,directNone,directAll)",
            "flags": "seed gate",
            "gain": "seed control total, control minus learned",
            "lossCounts": "seed horizon control (of 24 cells)",
            "worstExcess": "seed horizon control. maximum of learned minus control",
            "child": "state (mismatch,match) b",
        },
    )
    return doc, {
        "scores": scores,
        "child": child,
        "worlds": test,
        "actions": actions,
        "queries": queries,
        "flags": flags,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "source",
            "arms",
            "seeds",
            "fields",
            "prices",
            "horizons",
            "modes",
            "gates",
            "training",
        ),
    )
