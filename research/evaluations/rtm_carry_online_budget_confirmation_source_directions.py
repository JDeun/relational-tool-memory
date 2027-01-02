"""R5663. Compress and whiten the three leading directions of each representation."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_component_shift as shift
import rtm_carry_online_budget_confirmation_source_whitening as white

old = shift.old
source, prev, check = old.source, old.prev, old.check
REG = "7230c39de0e081549c985af0db23f222ddcdf9ab"
LOCK = "bf208addee6468ac53283610be121dc22d7f5f1334d06575409830bc01c53d0d"
DEST = check.ROOT / "rtm-autoresearch-5663-confirmation-source-directions.json"
RAW = DEST.with_suffix(".npz")
ARMS = (*old.ARMS, "oldHidden", "oldLinearCounts")
GATES = ("improved", "beatsCounts", "unique")
FIELDS = old.old.FIELDS


def recover(features, project, eigenvalues, grid, pairs, mass):
    """Use the training rows for the target scales and unregularized decoder.

    On retained axes, Z.T @ Z / n = I / 3. Unused axes are zero. This
    yields the minimum-norm solve 3 Z.T Y / n including rank-deficient cases.
    """
    if (
        features.shape != (2673, 8)
        or project.shape != (64, 9, 3)
        or eigenvalues.shape != (64, 8)
        or grid.shape != (2673, 3)
        or mass.shape != (2673,)
        or pairs.shape != (64, 128, 2)
    ):
        raise ValueError("Expected complete catalogs and projections")
    if not ((mass >= 0).all() and abs(mass.sum() - 1) < 1e-12):
        raise ValueError("Bad evaluation weights")
    rows = pairs[..., 0]
    target = grid[rows].astype(float)
    center = target.mean(1, keepdims=True)
    scale = np.maximum(target.std(1, keepdims=True), 1e-8)
    y = (target - center) / scale
    axes = features[rows] @ project[:, :8, :] + project[:, 8:]
    keep = eigenvalues[:, :3] > 1e-10
    gram = axes.transpose(0, 2, 1) @ axes / 128
    np.testing.assert_allclose(
        gram, keep[:, :, None] * np.eye(3) / 3, atol=1e-7, rtol=0
    )
    weights = 3 * (axes.transpose(0, 2, 1) @ y) / 128
    reconstruction = project @ weights
    truth = (grid[None] - center) / scale
    estimate = features[None] @ reconstruction[:, :8, :] + reconstruction[:, 8:]
    mse = (mass[None, :, None] * (estimate - truth) ** 2).sum(1)
    if not np.isfinite(mse).all():
        raise ArithmeticError("Nonfinite reconstruction")
    return mse


def gates(scores):
    if scores.shape[-2:] != (14, 3) or not np.isfinite(scores).all():
        raise ValueError("Expected 14 arms")
    h = scores[..., 0, :2]
    improved = (scores[..., 12, :2] - h >= 0.0001).all(-1)
    wins = (scores[..., 1:, :2] > h[..., None, :]).all(-1)
    beats = improved & wins[..., 6] & wins[..., 12]
    return np.stack((improved, beats, beats & wins.all(-1)), axis=-1), wins


def trial(x, f, reference, cost):
    s = (3, 2, 2, 64)
    scores = np.empty((*s, 14, 3))
    scores[..., 8:, :] = reference[..., [8, 9, 10, 11, 0, 7], :]
    weights = np.empty((*s, 8, 9))
    spectra = np.empty((*s, 8, 8))
    mse = np.empty((*s, 8, 3))
    for j, e, n in np.ndindex(3, 2, 2):
        t = (j, e, n)
        pair = f["pairs"][e, n]
        rates = f["params"][t][:, 1:]
        law = f["laws"][e]
        mass = law.sum((1, 2))
        p = np.empty((64, 8, 2673))
        for a, feat in enumerate(x[j]):
            theta, project, eigen = white.fit(feat, pair, rates)
            weights[t][:, a] = theta
            spectra[t][:, a] = eigen
            p[:, a] = old.head.predict(feat, theta)
            mse[t][:, a] = recover(feat, project, eigen, old.mirror.GRID, pair, mass)
        scores[t][:, :8] = old.old.adjusted.score.evaluate(
            law, p, rates[:, None], f["actual"], cost
        )
    retained = spectra[..., 7, 2] > 1e-10
    errors = mse[..., 7, :][retained]
    if not len(errors) or errors.max() >= 1e-10:
        raise ArithmeticError("Failed full rank linear reconstruction")
    flags, wins = gates(scores)
    counts = flags.sum(3)
    summary = {
        "mean": scores.mean((0, 3)).tolist(),
        "reconstruction": mse.mean((0, 3)).tolist(),
        "allDirections": (spectra[..., 2] > 1e-10).sum((0, 3)).tolist(),
        "maxFullRankError": float(errors.max()),
        "counts": counts.tolist(),
        "controlWins": wins.sum(3).tolist(),
    }
    for i, k in enumerate(GATES):
        summary[k] = bool((counts[..., i] >= 60).all())
    return summary, {
        "scores": scores,
        "weights": weights,
        "eigenvalues": spectra,
        "mse": mse,
        "flags": flags,
        "wins": wins,
    }


def report():
    old.validate()
    prev.verify(old.DEST, shift.LOCK)
    prev.verify(shift.DEST, LOCK)
    doc = {
        "run": 5663,
        "registration": REG,
        "arms": ARMS,
        "sources": [shift.LOCK, LOCK],
        "fields": FIELDS,
        "gates": GATES,
        "trials": (5661, 5662),
        "cost": json.loads(shift.DEST.read_text())["cost"],
        "axes": {
            "prefix": "R5661_ or R5662_ followed by backbone",
            "scores": "seed environment noise repeat arm field",
            "weights": "seed environment noise repeat firstEightArms (8 weights,offset)",
            "eigenvalues": "seed environment noise repeat firstEightArms descending eigenvalue",
            "mse": "seed environment noise repeat firstEightArms segment",
            "flags": "seed environment noise repeat gate",
            "counts": "seed environment noise gate",
            "wins": "seed environment noise repeat control (all arms except hidden)",
            "controlWins": "seed environment noise control",
            "mean": "environment noise arm field",
            "reconstruction": "environment noise firstEightArms segment",
            "allDirections": "environment noise firstEightArms, count across seed repeat",
        },
    }
    raw = {}
    for run, path, prefix in [(5661, old.mirror.RAW, ""), (5662, shift.RAW, "input_")]:
        with np.load(path) as v, np.load(old.RAW if run == 5661 else shift.RAW) as b:
            f = {k: v[prefix + k] for k in ("pairs", "actual", "params", "laws")}
            np.testing.assert_array_equal(b["arms"], old.ARMS)
            for i, name in enumerate(check.MODELS):
                tag = f"R{run}_{name}"
                doc[tag], values = trial(
                    old.features(i), f, b[name + "_scores"], doc["cost"]
                )
                raw.update({tag + "_" + k: r for k, r in values.items()})
            np.testing.assert_array_equal(
                raw[f"R{run}_qwen_scores"][..., 6:8, :],
                raw[f"R{run}_gemma_scores"][..., 6:8, :],
            )
    for k in GATES:
        doc[k] = all(
            doc[f"R{run}_{name}"][k] for run in doc["trials"] for name in check.MODELS
        )
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(
        *report(),
        DEST,
        ("run", "registration", "sources", "arms", "gates", "fields", "trials"),
    )
