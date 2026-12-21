"""R6834. Paired decision with the best comparator reselected in every draw."""

import numpy as np
import rtm_repair_contrast_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6834, "decision")
SEED = 682804


def interval(sample):
    return np.quantile(sample, [0.025, 0.975], axis=0)


def compare(path, mass, hit, pairs):
    if (
        path.shape != (2, 10, 48, 2, 2, 16)
        or mass.shape != (2, 5, 48)
        or hit.shape != (2, 10, 48)
        or pairs.shape != (6, 2, 2, 2)
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(48))
        or not all(
            np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1 + 1e-12
            for a in (path, mass, hit)
        )
    ):
        raise ValueError("Unpaired inputs")
    ids = pairs.transpose(1, 0, 2, 3).reshape(2, 12, 2)
    recovery = path.mean((3, 4, 5))
    rng = np.random.default_rng(SEED)
    weight = (
        rng.multinomial(12, np.full(12, 1 / 12), size=(10000, 2)).reshape(-1, 24) / 24
    )

    def resample(values):
        return (weight @ values[:, :, ids].mean(-1).reshape(-1, 24).T).reshape(
            len(weight), 2, values.shape[1]
        )

    rate = recovery.mean(2)
    by_language = recovery[:, :, ids].mean((-1, -2))
    delta = recovery[:, :1] - recovery[:, 1:]
    lead = delta.mean(-1)
    advantage = lead.min(1)
    draws = resample(delta)
    band = interval(draws.min(-1))
    quality = mass.mean(2)
    mass_band = interval(resample(mass))
    guard = by_language[:, 0] - by_language[:, src.READERS.index("neutral")]
    passed = (
        (advantage >= 0.003 - 1e-12)
        & (band[0] > 0)
        & (mass_band[0, :, 0] > 0.5)
        & (guard >= -0.003 - 1e-12).all(-1)
    )
    return {
        "rate": rate,
        "languageRate": by_language,
        "lead": lead,
        "interval": interval(draws),
        "advantage": advantage,
        "advantageInterval": band,
        "best": 1 + rate[:, 1:].argmax(-1),
        "mass": quality,
        "massInterval": mass_band,
        "correct": hit.sum(-1),
        "hitInterval": interval(resample(hit)),
        "guard": guard,
        "predictions": np.stack(
            (lead[:, 0] > 0, lead[:, 1] > 0, quality[:, 0] > 0.5), axis=1
        ),
        "modelPass": passed,
        "screen": np.asarray(passed.all()),
    }


def report():
    v = io.load(src.file(6833, "verify"), PINS[6833])
    if v["passed"].dtype.kind != "b" or not v["passed"].all():
        raise ValueError("Independent verification failed")
    a = io.load(src.file(6832, "score"), PINS[6832])
    return {
        "run": 6834,
        "registration": REG,
        "sources": [PINS[n] for n in (6831, 6832, 6833)],
        "seed": SEED,
        "readers": src.READERS,
        "layout": "Model by reader, lead excludes contrast. Mass by four fitted readers and output matching. Hit counts give half credit for ties. Repeated paired draws of 12 opposed request pairs per language, shared path conditions fixed. Guard is primary vs equal sources for English and Korean. Predictions compare single, late and 50 percent matched mass.",
    }, compare(a["path"], a["mass"], a["hit"], a["pairs"])


if __name__ == "__main__":
    io.save(DEST, *report())
