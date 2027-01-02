"""R5664. Read segment counts from all memory coordinates before adapting risk."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_decode as decode
import rtm_carry_online_budget_confirmation_source_direction as labels
import rtm_carry_online_budget_confirmation_source_directions as old

base, shift, white = old.old, old.shift, old.white
source, check, prev = old.source, old.check, old.prev
REG = "7fb64f41a994099153ff006a2d947758335a2769"
LOCK = "bc57305c3ec7b82484d3e242ca0e01bc48dc99c8a3489f92034a49a6ed17ca01"
DEST = check.ROOT / "rtm-autoresearch-5664-confirmation-source-decoded.json"
RAW = DEST.with_suffix(".npz")
ARMS = (*old.ARMS[:8], "component", "threeAxes", "componentCounts", "threeAxesCounts")
GATES = ("recovered", "improved", "unique")
FIELDS = old.FIELDS
GRID = base.mirror.GRID


def readout(features, pairs, rates, beta):
    """Project only the archive, then compose both maps into one affine readout."""
    rows, z = labels._responses(pairs, rates)
    counts = features[rows] @ beta[:, :8] + beta[:, 8:]
    sample = np.zeros((64, 128, 8))
    sample[:, :, :3] = counts
    axes, affine, eigen = white._project(sample)
    y = z - z.mean(1, keepdims=True)
    y[(z == z[:, :1]).all(1)] = 0.0
    xt = axes.transpose(0, 2, 1)
    w = np.linalg.solve(xt @ axes + white.ridge.PENALTY * np.eye(3), xt @ y[..., None])
    theta = (affine @ w)[..., 0]
    theta[:, -1] += 0.5
    np.testing.assert_array_equal(theta[:, 3:8], 0.0)
    composed = (beta @ theta[:, :3, None])[..., 0]
    composed[:, -1] += theta[:, -1]
    return composed, theta, eigen[:, :3]


def audit(features, composed, theta, beta, center, scale, mass):
    if mass.shape != (2673,) or not ((mass >= 0).all() and abs(mass.sum() - 1) < 1e-12):
        raise ValueError("Expected population weights")
    decoded = features[None] @ beta[:, :8] + beta[:, 8:]
    truth = (GRID[None] - center[:, None, :]) / scale[:, None, :]
    mse = (mass[None, :, None] * (decoded - truth) ** 2).sum(1)
    via = (decoded @ theta[:, :3, None])[..., 0] + theta[:, 8:]
    direct = composed[:, :8] @ features.T + composed[:, 8:]
    error = np.abs(direct - via).max(1)
    if not np.isfinite(mse).all() or not (error < 1e-8).all():
        raise ArithmeticError("Invalid composed readout")
    return mse, error


def gates(scores, mse):
    if (
        scores.shape[-2:] != (12, 3)
        or mse.shape != scores.shape[:-2] + (8, 3)
        or not np.isfinite(scores).all()
        or not ((mse >= 0) & np.isfinite(mse)).all()
    ):
        raise ValueError("Unmatched predictions or reconstruction errors")
    h = scores[..., 0:1, :2]
    recovered = (mse <= 0.01).all(-1)
    improved = (scores[..., 8:10, :2] - h >= 0.0001).all((-1, -2))
    wins = (scores[..., 1:, :2] > h).all(-1)
    return (
        np.stack((recovered[..., 0], improved, improved & wins.all(-1)), axis=-1),
        recovered,
        wins,
    )


def trial(x, f, prior, cost):
    s = (3, 2, 2, 64)
    raw = {
        k: np.empty((*s, 8, *shape))
        for k, shape in {
            "weights": (9,),
            "theta": (9,),
            "decoder": (9, 3),
            "mse": (3,),
            "error": (),
            "spectrum": (3,),
        }.items()
    }
    scores = np.empty((*s, 12, 3))
    scores[..., 8:, :] = prior[..., [12, 0, 13, 7], :]
    constant = np.empty((2, 2, 64, 3), bool)
    centers = np.empty((2, 2, 64, 3))
    scales = np.empty_like(centers)
    for j, e, n in np.ndindex(3, 2, 2):
        t = (j, e, n)
        pair = f["pairs"][e, n]
        rates = f["params"][t][:, 1:]
        law = f["laws"][e]
        mass = law.sum((1, 2))
        p = np.empty((64, 8, 2673))
        for a, feat in enumerate(x[j]):
            beta, center, scale, mask = decode.decoder(feat, GRID, pair)
            if j == a == 0:
                centers[e, n], scales[e, n], constant[e, n] = center, scale, mask
            else:
                for u, v in ((centers, center), (scales, scale), (constant, mask)):
                    np.testing.assert_array_equal(u[e, n], v)
            weights, theta, eigen = readout(feat, pair, rates, beta)
            p[:, a] = base.head.predict(feat, weights)
            mse, error = audit(feat, weights, theta, beta, center, scale, mass)
            for k, v in (
                ("weights", weights),
                ("theta", theta),
                ("decoder", beta),
                ("mse", mse),
                ("error", error),
                ("spectrum", eigen),
            ):
                raw[k][t][:, a] = v
        scores[t][:, :8] = base.old.adjusted.score.evaluate(
            law, p, rates[:, None], f["actual"], cost
        )
    flags, recovered, wins = gates(scores, raw["mse"])
    counts = flags.sum(3)
    full = ~constant.any(-1)
    direct = raw["mse"][..., 7, :][:, full]
    if not direct.size or direct.max() > 0.01:
        raise ArithmeticError("Direct recovery failed on nonconstant archive")
    d = {
        "mean": scores.mean((0, 3)).tolist(),
        "reconstruction": raw["mse"].mean((0, 3)).tolist(),
        "counts": counts.tolist(),
        "allRecovered": recovered.sum(3).tolist(),
        "controlWins": wins.sum(3).tolist(),
        "constant": constant.sum(2).tolist(),
        "directMax": float(direct.max()),
        "compositionMax": float(raw["error"].max()),
    }
    for i, k in enumerate(GATES):
        d[k] = bool((counts[..., i] >= 60).all())
    raw.update(
        scores=scores,
        flags=flags,
        wins=wins,
        recovered=recovered,
        constant=constant,
        centers=centers,
        scales=scales,
    )
    return d, raw


def report():
    base.validate()
    prev.verify(base.DEST, shift.LOCK)
    prev.verify(shift.DEST, old.LOCK)
    prev.verify(old.DEST, LOCK)
    parent = json.loads(old.DEST.read_text())
    doc = {
        "run": 5664,
        "registration": REG,
        "source": LOCK,
        "arms": ARMS,
        "fields": FIELDS,
        "gates": GATES,
        "trials": parent["trials"],
        "cost": parent["cost"],
    }
    axes = parent["axes"].copy()
    axes.pop("allDirections")
    axes.pop("eigenvalues")
    axes.update(
        decoder="as weights with appended segment, predicts standardized counts",
        theta="as weights, on decoded features",
        spectrum="seed environment noise repeat firstEightArms leading3",
        error="seed environment noise repeat firstEightArms",
        constant="environment noise repeat segment, JSON sums over repeat",
        centers="environment noise repeat segment",
        scales="same as centers",
        recovered="seed environment noise repeat firstEightArms",
        allRecovered="seed environment noise firstEightArms",
    )
    doc["axes"] = axes
    raw = {}
    with np.load(old.RAW) as g:
        np.testing.assert_array_equal(g["arms"], old.ARMS)
        for run, path, prefix in [
            (5661, base.mirror.RAW, ""),
            (5662, shift.RAW, "input_"),
        ]:
            with np.load(path) as v:
                f = {k: v[prefix + k] for k in ("pairs", "actual", "params", "laws")}
            for i, name in enumerate(check.MODELS):
                tag = f"R{run}_{name}"
                doc[tag], values = trial(
                    base.features(i), f, g[tag + "_scores"], doc["cost"]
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
        ("run", "registration", "source", "arms", "gates", "fields", "trials"),
    )
