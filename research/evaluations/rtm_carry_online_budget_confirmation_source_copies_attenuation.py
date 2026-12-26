"""R5754. Fit historical weights on disjoint policy parities, replay on the other half."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_copies_scale as scale
import rtm_carry_online_budget_confirmation_source_copies_value as value
import torch

score = value.score
DEST = score.path(5754, "copies_attenuation")
ARMS = (
    "insideByAgreement",
    "new",
    "insideShared",
    "blendByAgreement",
    "blendShared",
    "group",
    "direct",
)
SEED = 575400
KEYS = value.KEYS + ("grid", "bootstrapSeed", "draws", "margin")
DRAWS = 5000
MARGIN = 0.001


def choose(loss, fold, matches):
    # Fit all choices using only the other fold; the grid is increasing.
    choice = np.zeros((2, 5), dtype=int)
    for held in (0, 1):
        train = fold != held
        for j in range(5):
            idx = train if j == 4 else train & (matches == j)
            if not idx.any():
                raise ValueError("Missing fit stratum")
            choice[held, j] = loss[idx].sum(axis=0).argmin()
    return choice


def policies(v, grid):
    p = v["policies"]
    folds = np.array([int(a).bit_count() % 2 for a in p])
    np.testing.assert_array_equal(np.bincount(folds), [2048, 2048])
    matches = v["matches"]
    new, group = v["predictions"][:, 1, 2], v["predictions"][:, 1, 0]
    np.testing.assert_allclose(grid[:, 0], new, atol=1e-10, rtol=0)
    np.testing.assert_allclose(grid[:, -1], group, atol=1e-10, rtol=0)
    alpha = np.asarray(scale.GRID)[None, :, None]
    blend = (1 - alpha) * new[:, None] + alpha * group[:, None]
    choices = []
    methods = []
    for predictions in (grid, blend):
        loss = value.weighted(v, predictions)[..., 0].mean(axis=-1)
        fitted = choose(loss, folds, matches)
        choices.append(fitted)
        row = np.arange(len(folds))
        methods.extend(
            (
                predictions[row, fitted[folds, matches]],
                predictions[row, fitted[folds, 4]],
            )
        )
    inside, shared, external, pooled = methods
    return (
        np.stack((inside, new, shared, external, pooled, group, v["direct"]), axis=1),
        np.asarray(choices),
        folds,
    )


def report():
    torch.set_num_threads(1)
    v = value.inputs()
    grid = scale.predict(v["layout"], v["answers"])
    pred, idx, folds = policies(v, grid)
    weighted = value.weighted(v, pred)
    codes = v["policies"]
    per_policy = np.stack([weighted[codes == i].sum(axis=0) / 8 for i in range(64)])
    by_target = per_policy.mean(axis=0)
    means = by_target.mean(axis=1)
    brier = per_policy[..., 0].mean(axis=-1)
    delta = brier[:, 1:] - brier[:, :1]
    draw = np.random.Generator(np.random.PCG64(SEED)).integers(64, size=(DRAWS, 64))
    boot = delta[draw].mean(axis=1)
    interval = np.quantile(boot, (0.025, 0.975), axis=0).T
    diff = delta.mean(axis=0)
    wins = (diff >= MARGIN) & (interval[:, 0] > 0)
    summary = {
        "means": means,
        "byTarget": by_target,
        "difference": diff,
        "interval": interval,
        "wins": wins,
        "selected": np.asarray(scale.GRID)[idx],
    }
    return {
        "run": 5754,
        "registration": value.REG,
        "inputDigests": value.LOCKS,
        "arms": ARMS,
        "fields": value.FIELDS,
        "bootstrapSeed": SEED,
        "draws": DRAWS,
        "margin": MARGIN,
        "grid": scale.GRID,
        "passed": bool(wins[:2].all()),
        "beatsBlend": bool(wins[2]),
        "beatsDirect": bool(wins[-1]),
        "axes": {
            "selected": "inside, blend x held policy parity x agreement 0 to 3, shared",
            "byTarget": "arm, goal, field",
            "difference": "other arms minus insideByAgreement Brier",
            "policyScores": "policy, arm, goal, field",
        },
        **{k: a.tolist() for k, a in summary.items()},
    }, {
        **summary,
        "folds": folds,
        "policies": codes,
        "matches": v["matches"],
        "predictions": pred,
        "gridPredictions": grid,
        "policyScores": per_policy,
        "policyDifference": delta,
        "bootstrap": boot,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)
