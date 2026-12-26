"""R6827. Reselect the strongest alternative in every paired bilingual draw."""

import numpy as np
import rtm_repair_keyfit_policy as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6827, "decision")
SEED = 682401


def compare(path, mass, pairs):
    if (
        path.shape != (2, 6, 48, 2, 2, 16)
        or mass.shape != (2, 48)
        or pairs.shape != (6, 2, 2, 2)
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(48))
        or not all(
            np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1 for x in (path, mass)
        )
    ):
        raise ValueError("Missing paired comparisons")
    ix = pairs.transpose(1, 0, 2, 3).reshape(2, 12, 2)
    levels = path.mean((3, 4, 5))[:, :, ix].mean(-1)
    rate = levels.mean((-1, -2))
    delta = levels[:, :1] - levels[:, 1:]
    lead = delta.mean((-1, -2))
    best = rate[:, 1:].argmax(-1) + 1
    counts = np.random.default_rng(SEED).multinomial(
        12, np.full(12, 1 / 12), size=(10000, 2)
    )
    draws = counts.reshape(-1, 24) @ delta.reshape(-1, 24).T / 24
    draws = draws.reshape(-1, 2, 5)
    assignment = mass[:, ix].mean(-1).reshape(2, 24)
    sampled = counts.reshape(-1, 24) @ assignment.T / 24

    def interval(x):
        return np.quantile(x, [0.025, 0.975], axis=0)

    gain = lead.min(-1)
    band = interval(draws.min(-1))
    quality = mass.mean(-1)
    passes = (gain >= 0.003 - 1e-12) & (band[0] > 0) & (quality > 0.5)
    return {
        "rate": rate,
        "languageRate": levels.mean(-1),
        "lead": lead,
        "interval": interval(draws),
        "best": best,
        "advantage": gain,
        "advantageInterval": band,
        "mean": quality,
        "massInterval": interval(sampled),
        "predictions": np.stack(
            (lead[:, 0] > 0, lead[:, 3] > 0, quality > 0.5), axis=-1
        ),
        "modelPass": passes,
        "screen": np.asarray(passes.all()),
    }


def report():
    u = io.load(src.file(6826, "verify"), PINS[6826])
    if u["passed"].dtype.kind != "b" or not u["passed"].all():
        raise ValueError("Verification failed")
    x = io.load(src.file(6825, "score"), PINS[6825])
    return {
        "run": 6827,
        "registration": REG,
        "sources": [PINS[n] for n in (6824, 6825, 6826)],
        "seed": SEED,
        "readers": src.READERS,
        "layout": "Model by reader. Lead excludes primary from comparisons. Opposite requests resampled together by language, 10000 paired draws. Advantage against best of five on every draw. Predictions vs rotated, vs uniform, and same-priority mass above half. Development only.",
    }, compare(x["path"], x["mass"], x["pairs"])


if __name__ == "__main__":
    io.save(DEST, *report())
