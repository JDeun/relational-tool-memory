"""R5649. Estimate a guarded interpolation from historical verification bits."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_frontier as source
import rtm_carry_online_budget_confirmation_source_switch_fit as fit

prev, old, check = source.prev, source.old, source.check
REG = source.REG
LOCK = "b83c3fa7ef6ef25e52c4be0fc5a427ad05ac67509dde8231fcd44a66c87d8919"
DEST = check.ROOT / "rtm-autoresearch-5649-confirmation-source-switch.json"
RAW = DEST.with_suffix(".npz")
SIZES = (2048, 32768, 131072)
POLICIES = ("guarded", "unguarded")
GATES = ("improved", "safe", "both", "unique")


def sample(laws, actual):
    draws = np.empty((4, 4, 3, 64, 2673, 2), np.int32)
    for a, b in np.ndindex(4, 4):
        prob = laws[a, b].sum(1) @ np.stack([1 - actual[b], actual[b]], axis=1)
        for j, size in enumerate(SIZES):
            for r in range(64):
                rng = np.random.default_rng(
                    np.random.SeedSequence([5649, a, b, size, r])
                )
                draws[a, b, j, r] = rng.multinomial(size, prob.ravel()).reshape(2673, 2)
    np.testing.assert_array_equal(
        draws.sum((-1, -2)), np.broadcast_to(np.array(SIZES)[:, None], draws.shape[:-2])
    )
    return draws


def choose(scores, strength):
    if (
        scores.ndim != 6
        or scores.shape[-2:] != (17, 3)
        or strength.shape[:3] != scores.shape[:3]
        or strength.shape[-2] != scores.shape[3]
        or strength.ndim != 7
    ):
        raise ValueError("Need paired interpolation grids and estimates")
    if not ((0 <= strength) & (strength <= 1)).all():
        raise ValueError("Unknown strength")
    index = np.rint(strength * 16).astype(np.int8)
    seed, a, b, k = np.ogrid[tuple(slice(n) for n in scores.shape[:4])]
    values = scores[
        seed[..., None, None, None],
        a[..., None, None, None],
        b[..., None, None, None],
        k[..., None, None, :, None],
        index,
    ]
    return index, values


def summarize(values, idx, recent, ignore):
    if (
        values.shape != (3, 4, 4, 3, 64, 7, 2, 3)
        or idx.shape != values.shape[:-1]
        or recent.shape != (3, 4, 4, 3)
        or ignore.shape != recent.shape
    ):
        raise ValueError("Missing laws, draws, arms or fields")
    if not all(np.isfinite(v).all() for v in (values, recent, ignore)):
        raise ValueError("Incomplete scores")
    mean = values.mean((1, 2))
    saved = recent.mean((1, 2))[:, None, None, None, None, :2] - mean[..., :2]
    improvement = (saved >= 0.0001).all(-1)
    harm = (values[..., :2] - ignore[:, :, :, None, None, None, None, :2]).max((1, 2))
    safe = (harm <= 0.001).all(-1)
    better = (mean[:, :, :, 0:1, :, :2] < mean[:, :, :, 1:, :, :2]).all((3, 5))
    both = improvement & safe
    flags = np.stack(
        (
            improvement[:, :, :, 0],
            safe[:, :, :, 0],
            both[:, :, :, 0],
            both[:, :, :, 0] & better,
        ),
        axis=-1,
    )
    counts = flags.sum(2)
    doc = {
        "counts": counts.tolist(),
        "bothByArm": both.sum(2).tolist(),
        "mean": mean.mean((0, 2)).tolist(),
        "saved": saved.mean((0, 2)).tolist(),
        "lambda": (idx.mean((0, 1, 2, 4)) / 16).tolist(),
        "zero": (idx == 0).mean((0, 1, 2, 4)).tolist(),
        "recent": recent.mean((0, 1, 2)).tolist(),
        "ignore": ignore.mean((0, 1, 2)).tolist(),
        "transfer": bool((counts[:, -1, 0, 2] >= 60).all()),
        "unique": bool((counts[:, -1, 0, 3] >= 60).all()),
    }
    return doc, {
        "flags": flags,
        "mean": mean,
        "saved": saved,
        "maxHarm": harm,
        "both": both,
    }


def estimate(draws, predictions, fitted):
    result = np.empty((3, 4, 4, 3, 64, 7, 5))
    for i, a, b in np.ndindex(3, 4, 4):
        p = predictions[i, 1]
        result[i, a, b] = fit.estimate(
            draws[a, b], p[source.RESET], p[source.COLUMNS], fitted[i]
        )
    return result


def report():
    prev.verify(source.DEST, LOCK)
    prev.verify(old.DEST, source.LOCK)
    cost = json.loads(source.DEST.read_text())["cost"]
    doc = {
        "run": 5649,
        "registration": REG,
        "source": LOCK,
        "arms": source.ARMS,
        "families": old.FAMILIES,
        "rates": old.RATES,
        "fields": prev.score.FIELDS,
        "sizes": SIZES,
        "policies": POLICIES,
        "fit": fit.FIELDS,
        "guard": fit.GUARD,
        "gates": GATES,
        "cost": cost,
        "archiveCostPerCell": [m * cost for m in SIZES],
        "axes": {
            "draws": "family rate size repeat row bit",
            "estimates": "seed family rate size repeat arm fit",
            "index": "seed family rate size repeat arm policy, divide by 16 for used strength",
            "scores": "seed family rate size repeat arm policy field",
            "flags": "seed size repeat policy gate",
            "counts": "seed size policy gate",
            "both": "seed size repeat arm policy",
            "bothByArm": "seed size arm policy",
            "mean": "size arm policy field in JSON. NPZ preserves seed before size and repeat after size.",
            "saved": "as mean but losses only, recent minus candidate",
            "maxHarm": "seed size repeat arm policy loss",
            "lambda": "size arm policy",
            "zero": "size arm policy",
        },
    }
    with np.load(old.RAW) as f, np.load(source.RAW) as frontier:
        np.testing.assert_array_equal(frontier["arms"], source.ARMS)
        np.testing.assert_array_equal(frontier["grid"], source.front.GRID)
        draws = sample(f["laws"], f["actual"])
        raw = {"draws": draws}
        for name in check.MODELS:
            p = name + "_"
            estimates = estimate(draws, f[p + "predictions"], f["fitted"])
            index, scores = choose(frontier[p + "scores"], estimates[..., 3:])
            baseline = f[p + "scores"][:, 1]
            doc[name], metrics = summarize(
                scores,
                index,
                baseline[:, :, :, source.RESET],
                baseline[:, :, :, source.IGNORE],
            )
            arrays = {
                "estimates": estimates,
                "index": index,
                "scores": scores,
                **metrics,
            }
            raw.update({p + k: v for k, v in arrays.items()})
    for k in ("transfer", "unique"):
        doc[k] = all(doc[n][k] for n in check.MODELS)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "arms",
            "families",
            "rates",
            "fields",
            "sizes",
            "policies",
            "fit",
            "gates",
        ),
    )
