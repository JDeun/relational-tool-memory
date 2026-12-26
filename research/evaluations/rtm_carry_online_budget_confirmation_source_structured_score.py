"""R5673. Compare coherent predictions with unstructured predictions and exact controls."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_structured as old

base, source, check, REG = old.old, old.source, old.check, old.REG
LOCK = "67c101fe3c0025c3a71d620424a44bd3b2db35dc74c6a809d62055bf18948d51"
DEST = check.ROOT / "rtm-autoresearch-5673-confirmation-source-structured_score.json"
RAW = DEST.with_suffix(".npz")
NEW_M = (0.12, 0.27, 0.48, 0.64, 0.86)
NEW_TV = ((0.82, 0.08), (0.18, 0.08), (0.42, 0.48), (0.72, 0.75))
ARMS = ("structured", *base.ARMS[1:], "unstructured")
MODES = ("structured", *base.MODES[1:], "unstructured")
GATES = (*base.GATES, "improves", "close")
PANELS = ("original", "fresh")


def summarize(scores):
    if (
        scores.shape[:3] != (3, 2, len(base.L))
        or scores.shape[3] not in (12, 20)
        or scores.shape[4:] != (9, 11)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Unpaired evaluation")
    np.testing.assert_allclose(scores[..., 2:5].sum(-1), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        scores[..., 10], scores[..., 1] + scores[..., 9], atol=1e-12, rtol=0
    )
    opened = scores[..., 7:9].sum(-1)
    np.testing.assert_allclose(opened[..., [1, 6]], 0.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(opened[..., [2, 7]], 16.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        scores[..., 9],
        opened * base.PRICE / base.L[None, None, :, None, None],
        atol=1e-12,
        rtol=0,
    )
    mean = scores.mean((1, 2, 3))
    gain = mean[:, 1:, -1] - mean[:, :1, -1]
    saved = opened[..., 8].mean((1, 2, 3)) - opened[..., 0].mean((1, 2, 3))
    flags = np.stack(
        (
            (gain[:, :2] >= 0.001).all(1),
            gain[:, 3] >= 0.01,
            (gain[:, [2, 4, 5, 6]] >= 0.0001).all(1),
            (gain[:, 7] >= 0.001) & (saved >= 1.0),
            gain[:, 4] > -0.001,
        ),
        axis=-1,
    )
    delta = scores[..., 1:, -1] - scores[..., :1, -1]
    summary = {
        "mean": mean.tolist(),
        "gain": gain.tolist(),
        "saved": saved.tolist(),
        "flags": flags.tolist(),
        "byLength": scores.mean((0, 1, 3)).tolist(),
        "lossCounts": (delta < -1e-12).sum((1, 3)).tolist(),
        "worstExcess": (-delta).max((1, 3)).tolist(),
    }
    for i, k in enumerate(GATES):
        summary[k] = bool(flags[:, i].all())
    return summary, flags


def compare(states, child, worlds, u, direct, net, previous, exact):
    # Select once per price and horizon, then integrate the same frozen decisions
    # against the old and the new populations. No world identifier enters solve.
    none, all_old = base.fixed(states, child, worlds)
    scores = np.empty((3, 2, len(base.L), len(worlds), len(ARMS), len(base.FIELDS)))
    actions = np.empty((3, 2, len(MODES), len(base.L), len(states)), np.int8)
    queries = np.empty((3, 2, len(MODES), len(states), 32), np.int8)
    for i, price in enumerate(base.PRICES):
        for j in range(3):
            for h, (a, model, p) in enumerate(
                (
                    (0, u[j, 0], net[j]),
                    (3, u[j, 0], exact),
                    (4, u[j, 1], net[j]),
                    (5, direct, exact),
                    (8, u[j, 0], previous[j]),
                )
            ):
                if a == 5 and j:
                    scores[j, i, :, :, 5:8] = scores[0, i, :, :, 5:8]
                    actions[j, i, h] = actions[0, i, h]
                    queries[j, i, h] = queries[0, i, h]
                    continue
                stop, query, cells = base.current(model, p, direct, price)
                action, _ = base.planner.solve(
                    states, child, p, stop, base.L, price=base.PRICE
                )
                actions[j, i, h], queries[j, i, h] = action, query
                mass = base.paths.flow(states, child, action, worlds)
                scores[j, i, :, :, a] = base.integrate(
                    states, mass, cells, worlds, base.L
                )
                if a in (0, 5):
                    scores[j, i, :, :, a + 1] = base.integrate(
                        states, none[None], cells, worlds, base.L
                    )
                    scores[j, i, :, :, a + 2] = base.integrate(
                        states, all_old[None], cells, worlds, base.L
                    )
        print("checked price", price, flush=True)
    return scores, actions, queries


def report():
    for path, sha in (
        (old.DEST, LOCK),
        (base.DEST, old.LOCK),
        (base.old.DEST, base.LOCK),
        (base.trial.DEST, base.old.LOCK),
    ):
        source.prev.verify(path, sha)
    _, u, direct = base.old.old.binding()
    with np.load(base.old.RAW) as f, np.load(old.RAW) as g:
        states, previous, exact = f["states"], f["prediction"], f["exact"]
        net = g["prediction"]
        np.testing.assert_array_equal(g["seeds"], old.SEEDS)
    first = base.old.old.law.worlds(base.trial.TEST_M, base.trial.TEST_TV)
    fresh = base.old.old.law.worlds(NEW_M, NEW_TV)
    worlds = np.vstack((first, fresh))
    if np.unique(worlds, axis=0).shape != (32, 4):
        raise ValueError("Reused test worlds")
    with np.load(base.RAW) as f:
        np.testing.assert_array_equal(f["arms"], base.ARMS)
        child = f["child"]
        scores, actions, queries = compare(
            states, child, worlds, u, direct, net, previous, exact
        )
        # All 5 unchanged arms, all actions and the query decisions must replay.
        ref = f["scores"]
        np.testing.assert_allclose(
            scores[:, :, :, :12][:, :, :, :, [8, 3, 5, 6, 7]],
            ref[:, :, :, :, [0, 3, 5, 6, 7]],
            atol=1e-12,
            rtol=0,
        )
        for name, v in (("actions", actions), ("queries", queries)):
            np.testing.assert_array_equal(v[:, :, [4, 1, 3]], f[name][:, :, [0, 1, 3]])
    doc = {
        "run": 5673,
        "source": LOCK,
        "registration": REG,
        "arms": ARMS,
        "modes": MODES,
        "seeds": old.SEEDS,
        "panels": PANELS,
        "gates": GATES,
        "fields": base.FIELDS,
        "prices": base.PRICES,
        "horizons": base.L.tolist(),
        "newMismatch": NEW_M,
        "newTV": NEW_TV,
        "axes": {
            "scores": "seed price horizon world (12 original then 20 fresh) arm field",
            "actions": "seed price mode horizon state",
            "queries": "seed price mode state case",
            "mean": "seed arm field",
            "flags": "seed gate",
            "gain": "seed control total, control minus structured",
            "saved": "seed, unstructured minus structured inspections",
            "byLength": "horizon arm field",
            "lossCounts": "seed horizon control",
            "worstExcess": "seed horizon control, maximum total loss excess over worlds and prices",
        },
    }
    raw = {"scores": scores, "actions": actions, "queries": queries, "worlds": worlds}
    for name, s in zip(
        PANELS, (scores[:, :, :, :12], scores[:, :, :, 12:]), strict=True
    ):
        doc[name], raw[name + "_flags"] = summarize(s)
    for k in GATES:
        doc[k] = all(doc[panel][k] for panel in PANELS)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "source",
            "registration",
            "arms",
            "modes",
            "seeds",
            "panels",
            "gates",
            "fields",
            "prices",
            "horizons",
        ),
    )
