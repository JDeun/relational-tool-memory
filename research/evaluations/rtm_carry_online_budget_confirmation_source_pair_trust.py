"""R5682. Integrate forecast decisions over verified histories and fresh source votes."""

from math import comb

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_pool as old
import rtm_carry_online_budget_confirmation_source_profile_beta as beta
import rtm_carry_online_budget_confirmation_source_profile_cost as cost

Q = (0.1, 0.35, 0.5, 0.65, 0.9)
SIZES = (2, 3, 5, 8)
REGIMES = ("stay", "reverse")
MODES = (*beta.MODES, "unscaled", "ignore")


def mass(n, p):
    i = np.arange(n + 1)
    return np.array([comb(n, j) for j in i]) * p**i * (1 - p) ** (n - i)


def law(n):
    # Last axes correspond to pair hits, old hits and recent hits.
    w = np.stack(
        [
            np.einsum(
                "i,j,k->ijk", mass(n, q), mass(8, 1 - q if flip else q), mass(4, q)
            )
            for flip in (False, True)
            for q in Q
        ]
    )
    np.testing.assert_allclose(w.sum((1, 2, 3)), 1.0, rtol=0, atol=1e-12)
    return w.reshape(2, len(Q), n + 1, 9, 5)


def evaluate(p, y):
    # One seed. The simulator label only enters to index the realized
    # observations and losses, never the trust estimator or action selector.
    if (
        p.ndim != 3
        or p.shape[-1] != 32
        or y.shape != (32,)
        or not ((y == 0) | (y == 1)).all()
    ):
        raise ValueError("Invalid support")
    n = p.shape[1] - 1
    if n not in SIZES or not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Unexpected source count or probabilities")
    k = n * p[..., None, None]
    x = beta.predict(n, k, np.arange(9)[:, None], np.arange(5))
    raw = np.broadcast_to(p[..., None, None, None], (*x.shape[:-1], 1))
    pred = np.concatenate((x, raw, np.full_like(raw, 0.5)), axis=-1)
    truth = y[None, None, :, None, None, None]
    before = (pred - truth) ** 2
    opened, post0, post1 = cost._decision(pred, np.array(cost.PRICES))
    signal = cost.FLIP + (1 - 2 * cost.FLIP) * truth
    checked = (1 - signal) * (post0 - truth) ** 2 + signal * (post1 - truth) ** 2
    after = np.where(opened, checked[..., None], before[..., None])
    w = law(n)

    def average(z):
        # Average all 32 equiprobable cases first, then the outcome counts.
        return np.einsum("rqijk,aijkmp->rqamp", w, z.mean(2), optimize=True)

    begin = average(np.broadcast_to(before[..., None], after.shape))
    inspection = average(opened)
    end = average(after)
    return np.stack((begin, inspection, end, end + inspection * cost.PRICES), axis=-1)


source, check, REG = old.source, old.check, old.REG
LOCK = "f61b94ab52f204e4bab59bf7fed76269aed206c4939807c281cca44732e4b914"
DEST = check.ROOT / "rtm-autoresearch-5682-confirmation-source-pair_trust.json"
RAW = DEST.with_suffix(".npz")
ARMS = old.ARMS[:-1]
CONTROLS = old.CONTROLS
GATES = ("retain", "reverse", "recent", "adaptive", "close", "unique")


def summarize(s):
    if s.shape != (3, 4, 2, 5, 11, 5, 2, 4) or not np.isfinite(s).all():
        raise ValueError("Expected complete finite panels")
    np.testing.assert_allclose(
        s[..., 3], s[..., 2] + s[..., 1] * cost.PRICES, atol=1e-12, rtol=0
    )
    ignore = s[..., 4, :, :]
    np.testing.assert_allclose(
        ignore[..., 3],
        np.broadcast_to([0.1356, 0.25], ignore.shape[:-1]),
        rtol=0,
        atol=1e-12,
    )
    # Equal rates and their reversals exchange the old-hit distribution.
    np.testing.assert_allclose(
        s[:, :, 0, :, :, [1, 2, 3, 4]],
        s[:, :, 1, :, :, [1, 2, 3, 4]],
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        s[:, :, :, 2],
        np.broadcast_to(s[:, :, 0:1, 2], s[:, :, :, 2].shape),
        atol=1e-12,
        rtol=0,
    )
    mean = s.mean((1, 3, 6))
    avg = mean.mean(1)[..., 3]
    gap = mean[:, :, 0, 0, 3] - mean[:, :, 0, 2, 3]
    gain = avg[:, 0, 1] - avg[:, 0, 2]
    advantage = avg[:, [ARMS.index(k) for k in CONTROLS], 2] - avg[:, 0:1, 2]
    retain = gap[:, 0] >= -0.005
    reverse = gap[:, 1] >= 0.02
    recent = gain >= 0.001
    flags = np.stack(
        (
            retain,
            reverse,
            recent,
            retain & reverse & recent,
            np.abs(advantage[:, 0]) <= 0.001,
            (advantage >= 0.0001).all(-1),
        ),
        axis=1,
    )
    return {
        "mean": mean.tolist(),
        "gap": gap.tolist(),
        "gain": gain.tolist(),
        "advantage": advantage.tolist(),
        "flags": flags.tolist(),
        "byRate": s[:, :, :, :, 0].mean((1, 5)).tolist(),
        "bySize": s[:, :, :, :, 0].mean((3, 5)).tolist(),
    }, flags


def panel(pair, y):
    result = []
    for n in SIZES:
        hits = np.arange(n + 1)[:, None]
        ones = np.where(y, hits, n - hits)
        p = old.pool(pair, ones, n)
        direct = np.broadcast_to(ones / n, (3, 1, n + 1, 32))
        f = np.concatenate((p, direct), axis=1)
        result.append(np.stack([evaluate(values, y) for values in f]))
    return np.stack(result, axis=1)


def report():
    source.prev.verify(old.DEST, LOCK)
    cases, y, _ = old.inputs()
    raw = {"cases": cases}
    doc = {
        "run": 5682,
        "registration": REG,
        "source": LOCK,
        "names": old.NAMES,
        "seeds": old.old.live.fusion.SEEDS,
        "rates": Q,
        "regimes": REGIMES,
        "sizes": SIZES,
        "modes": MODES,
        "arms": ARMS,
        "controls": CONTROLS,
        "gates": GATES,
        "prices": cost.PRICES,
        "fields": cost.FIELDS,
        "oldCount": 8,
        "recentCount": 4,
        "axes": {
            "scores": "seed size regime rate arm mode price field",
            "mean": "seed regime arm mode field",
            "byRate": "seed regime rate mode field for hidden",
            "bySize": "seed size regime mode field for hidden",
            "law": "regime rate hits oldHits recentHits",
            "flags": "seed gate",
            "gap": "seed regime all minus mixed",
            "gain": "seed recent minus mixed",
            "advantage": "seed control minus hidden for mixed",
        },
    }
    flags = []
    for n in SIZES:
        raw["law" + str(n)] = law(n)
    with np.load(old.RAW) as v:
        np.testing.assert_array_equal(cases, v["cases"])
        for i, name in enumerate(old.NAMES):
            pair = v[name + "_pair"]
            np.testing.assert_array_equal(pair, old.catalog(i, cases))
            scores = panel(pair, y)
            doc[name], f = summarize(scores)
            flags.append(f)
            raw[name + "_scores"] = scores
            raw[name + "_flags"] = f
            print(name, "checked", flush=True)
    np.testing.assert_array_equal(
        raw["qwen_scores"][:, :, :, :, -1], raw["gemma_scores"][:, :, :, :, -1]
    )
    for key, value in zip(GATES, np.stack(flags).all((0, 1)), strict=True):
        doc[key] = bool(value)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "source",
            "registration",
            "names",
            "seeds",
            "rates",
            "regimes",
            "sizes",
            "modes",
            "arms",
            "controls",
            "gates",
            "prices",
            "fields",
            "oldCount",
            "recentCount",
        ),
    )
