"""R5658. Fresh paired histories on unseen, observationally identical environments."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_all_times as broad
import rtm_carry_online_budget_confirmation_source_learning as old
import rtm_carry_online_budget_confirmation_source_repeat_prior as prior
import rtm_carry_online_budget_confirmation_source_three_flip as flips

source, check, prev = old.source, old.check, old.prev
REG = "133aeff66c6cee52350198740085d7f85fdd13c6"
LOCK = "a5f8788ccd042304efe99fcec3af1ef89a8c8ec1f6bafc9c4335f82c7ed51538"
DEST = check.ROOT / "rtm-autoresearch-5658-confirmation-source-mirror.json"
RAW = DEST.with_suffix(".npz")
A = ((5, 34, 43), (11, 35, 42), (9, 33, 41))
B = tuple(map(flips.mirror, A))
PATHS = (A, B)
ARMS = (*source.ARMS, "recent")
GRID = np.indices(flips.SHAPE).reshape(3, -1).T


def distributions(q, paths_by_env=PATHS):
    signatures = np.array(
        [[flips.signature(row) for row in paths] for paths in paths_by_env]
    )
    np.testing.assert_array_equal(
        signatures[0] + signatures[1], np.tile(flips.LENGTHS, (3, 1))
    )
    if any(broad._prior()[tuple(sig)] != 0 for sig in signatures.reshape(-1, 3)):
        raise ValueError("In-support signature")
    laws = np.stack([flips.law(GRID, paths, q) for paths in paths_by_env])
    np.testing.assert_allclose(laws[0], laws[1, :, :, ::-1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        laws[0].sum((1, 2)), laws[1].sum((1, 2)), atol=1e-12, rtol=0
    )
    return signatures, laws


def generate(laws, q, fitted, *, run=5658):
    pairs = np.empty((2, 2, 64, 128, 2), np.int64)
    hist = np.zeros((2, 2, 64, 257), np.int64)
    for e, n, r in np.ndindex(2, 2, 64):
        x = flips.sample(laws[e], q, e, n, r, run=run)
        pairs[e, n, r] = x
        hist[e, n, r] = np.bincount(x[:, 1], minlength=257)
    np.testing.assert_array_equal(hist.sum(-1) * 256, 32768)
    params = np.stack([prior.estimate(hist, row) for row in fitted])
    return pairs, hist, params


def risk(laws, forecasts):
    if (
        laws.shape != (2, 2673, 3, 2)
        or forecasts.shape[-1] != 2673
        or not ((0 <= forecasts) & (forecasts <= 1)).all()
    ):
        raise ValueError("Wrong laws or forecasts")
    scores = []
    for law in laws:
        low, high = law.sum(1).T
        scores.append((forecasts**2 * low + (1 - forecasts) ** 2 * high).sum(-1))
    scores = np.stack(scores)
    bound = 0.25 + ((forecasts - 0.5) ** 2 * laws[0].sum((1, 2))).sum(-1)
    np.testing.assert_allclose(scores.mean(0), bound, rtol=0, atol=1e-12)
    return scores


def report():
    old.validate_sources()
    prev.verify(old.DEST, LOCK)
    parent = json.loads(old.DEST.read_text())
    assert parent["arms"] == list(ARMS) and parent["cost"] == 0.0015
    with np.load(old.base.RAW) as x:
        q = x["actual"][0]
        fitted = x["fitted"]
    sig, laws = distributions(q)
    pairs, hist, params = generate(laws, q, fitted)
    doc = {
        "run": 5658,
        "source": LOCK,
        "registration": REG,
        "cost": parent["cost"],
        "actual": q.tolist(),
        "arms": ARMS,
        "paths": PATHS,
        "signatures": sig.tolist(),
        "correlation": (0, 0.01),
        "archiveCost": parent["archiveCost"],
        "marginalMax": float(np.abs(laws[0].sum((1, 2)) - laws[1].sum((1, 2))).max()),
        "reverseMax": float(np.abs(laws[0] - laws[1, :, :, ::-1]).max()),
        "axes": {
            "pairs": "environment noise repeat history (row,k)",
            "laws": "environment row path class",
            "hist": "environment noise repeat k",
            "params": "seed environment noise repeat (prior,low,high)",
            "fixed": "environment seed arm",
            "predictions": "seed arm row",
            "meanFixed": "environment arm",
        },
    }
    raw = {
        "grid": GRID,
        "signatures": sig,
        "laws": laws,
        "pairs": pairs,
        "hist": hist,
        "fitted": fitted,
        "params": params,
    }
    with np.load(old.base.old.RAW) as expanded, np.load(old.base.trial.RAW) as origin:
        np.testing.assert_array_equal(expanded["arms"], source.ARMS)
        for i, name in enumerate(check.MODELS):
            _, live = old.read(i)
            np.testing.assert_array_equal(live["grid"], GRID)
            p = expanded[name + "_predictions"].copy()
            p[:, :4] = old.layout.forecasts(live)[:, :4, :, 0]
            recent = origin[name + "_predictions"][:, 1, source.RESET]
            p = np.concatenate((p, recent[:, None]), axis=1)
            scores = risk(laws, p)
            doc[name] = {
                "meanFixed": scores.mean(1).tolist(),
                "pooled": scores.mean((0, 1)).tolist(),
            }
            raw[name + "_predictions"] = p
            raw[name + "_fixed"] = scores
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(
        *report(),
        DEST,
        ("run", "registration", "source", "actual", "arms", "paths", "correlation"),
    )
