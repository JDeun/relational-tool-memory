"""R6841. Test for additional recovery due to nonlinear residual propagation."""

import numpy as np
import rtm_repair_impulse_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6841, "decision")
SEED = 683501
N = 3072


def summarize(score, policy):
    path, choice, pairs = score["path"], policy["choice"], score["pairs"]
    if (
        path.shape != (2, 12, 48, 2, 2, 16)
        or choice.shape != path.shape
        or not np.isin(choice, [-1, 0, 1]).all()
        or not np.isfinite(path).all()
        or path.min() < 0
        or path.max() > 1
        or pairs.shape != (6, 2, 2, 2)
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(48))
        or tuple(src.READERS[1:8]) != src.CONTROLS
    ):
        raise ValueError("Invalid registered comparison")
    ids = pairs.transpose(1, 0, 2, 3).reshape(2, 12, 2)
    levels = path.mean((3, 4, 5))[:, :, ids].mean(-1)
    bylang = levels.mean(-1)
    rate = bylang.mean(-1)
    deltas = levels[:, :1] - levels
    lead = deltas.mean((-1, -2))
    paired = np.random.default_rng(SEED).multinomial(
        12, np.full(12, 1 / 12), size=(10000, 2)
    )
    draws = paired.reshape(-1, 24) @ deltas.reshape(-1, 24).T / 24
    draws = draws.reshape(-1, 2, 12)
    band = np.quantile(draws, [0.025, 0.975], axis=0)
    adv_band = np.quantile(draws[:, :, 1:8].min(2), [0.025, 0.975], axis=0)
    gap = lead[:, 1:8].min(1)
    guard = bylang[:, :1] - bylang[:, 1:8]
    count = (choice != choice[:, :1]).sum((2, 3, 4, 5))
    bound = 0.4275 * count / N
    if np.any(abs(lead) > bound + 1e-12):
        raise ValueError("Reward difference exceeds disagreement bound")
    off = lead[:, 3] >= 0.003 - 1e-12
    safety = (guard >= -0.005 - 1e-12).all((1, 2))
    passed = (
        (gap >= 0.01 - 1e-12) & (adv_band[0] > 0) & off & safety & (count[:, 11] == 0)
    )
    pred = np.stack(
        (
            count[:, 1] / N > 0.01,
            abs(lead[:, 1]) < 0.003,
            lead[:, 6] > 0,
            lead[:, 10] > 0,
        ),
        axis=1,
    )
    return {
        "rate": rate,
        "languageRate": bylang,
        "lead": lead,
        "interval": band,
        "guard": guard,
        "best": 1 + rate[:, 1:8].argmax(-1),
        "advantage": gap,
        "advantageInterval": adv_band,
        "offPass": off,
        "languagePass": safety,
        "modelPass": passed,
        "screen": np.asarray(passed.all()),
        "predictions": pred,
        "correct": score["hit"].sum(-1),
        "disagreement": count,
        "upper": bound,
        "directError": abs(policy["z"] - policy["approx"]),
    }


def report():
    v = io.load(src.file(6840, "verify"), PINS[6840])
    if (
        not v["passed"].all()
        or not v["restored"].all()
        or v["maxCheckError"] > 0.002
        or v["maxBaseError"] > 0.002
    ):
        raise ValueError("Restoration or reconstruction failed")
    a = io.load(src.file(6839, "score"), PINS[6839])
    u = io.load(src.file(6838, "policy"), PINS[6838])
    return {
        "run": 6841,
        "registration": REG,
        "sources": [PINS[n] for n in (6838, 6839, 6840)],
        "readers": src.READERS,
        "models": src.MODELS,
        "controls": src.CONTROLS,
        "seed": SEED,
        "layout": "Paired request contrasts, same 12 draws per language, 10000 replicates. Best control reselected per draw. Absolute differences in z before probability clipping. Maximum possible gain preserving signs at fixed utility scale. All 3072 actions per model share 48 tickets.",
    }, summarize(a, u)


if __name__ == "__main__":
    io.save(DEST, *report())
