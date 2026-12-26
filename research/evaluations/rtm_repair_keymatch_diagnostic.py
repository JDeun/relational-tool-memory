"""R6823. Diagnostic interventions on retrieval and historical priority quality only."""

import numpy as np
import rtm_repair_keymatch_data as src
import rtm_repair_replica_data as past

io, PINS = src.io, src.PINS
REG = "b5bdf57675857f1fb2120e2585122886930afc4a"
DEST = src.file(6823, "diagnostic")
SEED = 682301
NAMES = (
    "observed",
    "trueHistoricalPriority",
    "trueMatchingPair",
    "trueCurrentPriority",
)


def hit(p, first):
    z = (p - 0.5) * np.where(first, 1, -1)
    return np.where(abs(z) <= 1e-12, 0.5, (z > 0).astype(float))


def interval(mass, pairs):
    index = pairs.transpose(1, 0, 2, 3).reshape(2, 12, 2)
    per = mass[:, index].mean(-1)
    draws = np.random.default_rng(SEED).integers(12, size=(10000, 2, 12))
    samples = np.stack([per[:, k, draws[:, k]] for k in range(2)])
    return np.quantile(samples.mean((0, -1)), [0.025, 0.975], axis=1)


def diagnose(weights, p, indices, old_first, pairs, h, edge):
    if (
        weights.shape != (2, 48, 4)
        or indices.shape != (48, 4)
        or p.shape != (2, 48)
        or old_first.shape != (48,)
        or pairs.shape != (6, 2, 2, 2)
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(48))
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError("Invalid historical keys or query weights")
    np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-12, rtol=0)
    new_first = np.zeros(48, bool)
    new_first[pairs[..., 0]] = True
    keys = old_first[indices]
    same = keys == new_first[:, None]
    np.testing.assert_array_equal(same.sum(1), np.full(48, 2))
    pp = p[:, indices]
    mass = (same * weights).sum(-1)
    r = (pp * weights).sum(-1)
    true_p = (keys * weights).sum(-1)
    right = (pp * same).sum(-1) / 2
    prob = np.stack((r, true_p, right, np.broadcast_to(new_first, r.shape)), axis=1)
    x, y = np.moveaxis(h.sum(-1), -1, 0)
    prob = prob[..., None, None, None]
    score = prob * x - (1 - prob) * y
    choice = (score > 1e-12).astype(np.int8) - (score < -1e-12)
    path = 0.61375 + 0.21375 * choice * edge[None, None, :, None]
    rates = path.mean((2, 3, 4, 5))
    return {
        "matchMass": mass,
        "mean": mass.mean(-1),
        "interval": interval(mass, pairs),
        "pastHit": hit(p, old_first),
        "currentHit": hit(r, new_first),
        "rate": rates,
        "probability": prob[..., 0, 0, 0],
        "path": path,
        "predictions": np.stack(
            (mass.mean(-1) > 0.5, rates[:, 2] > rates[:, 1]), axis=1
        ),
    }


def report():
    a = io.load(src.DEST, PINS[6817])
    y = io.load(past.file(6596, "score"), PINS[6596])
    b = io.load(src.file(6820, "score"), PINS[6820])
    u = io.load(src.file(6821, "verify"), PINS[6821])
    if not u["passed"].all():
        raise ValueError("Unverified reader")
    weights = np.stack(
        [
            io.load(src.file(6818 + j, name), PINS[6818 + j])["weight"]
            .reshape(48, 2, 4, -1)
            .mean((1, 3))
            for j, name in enumerate(src.MODELS)
        ]
    )
    out = diagnose(
        weights,
        a["p"],
        a["index"],
        y["topic"] == 0,
        b["pairs"],
        a["history"],
        b["edge"],
    )
    np.testing.assert_allclose(
        out["path"][:, 0], b["path"][:, src.ARMS.index("average")], atol=1e-12, rtol=0
    )
    return {
        "run": 6823,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[n] for n in (6596, 6817, 6818, 6819, 6820, 6821)],
        "models": src.MODELS,
        "arms": NAMES,
        "layout": "Mean attention to the two same-priority memories by model and ticket. Resample 12 opposite-priority pairs per language. Expected recoveries by model and diagnostic substitution. Labels used only after sealing predictions. Interventions are not deployable systems or bounds.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
