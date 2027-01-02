"""R6875. Separate adapter superiority from the effect of changing the audit pool."""

import numpy as np
import rtm_repair_riskwrite_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6875, "decision")
SEED = 686808


def evaluate(score, policy, verify):
    rate = score["rate"]
    choice = policy["answers"]
    if (
        rate.shape != (2, 128, 3, 2, 12, 8)
        or not np.isfinite(rate).all()
        or rate.min() < -1e-12
        or rate.max() > 1 + 1e-12
        or choice.shape != (*rate.shape, 2)
        or not np.isin(choice, [0, 1]).all()
        or not np.all((score["error"] >= 0) & (score["error"] < 1e-12))
        or not verify["passed"]
    ):
        raise ValueError("Invalid score")
    for k in ("Live", "Base", "Gradient", "Ordinary", "Score"):
        limit = 1e-4 if k == "Gradient" else 0.002
        if not 0 <= verify["max" + k + "Error"] <= limit:
            raise ValueError("Outside verification tolerance")
    for v in (rate, choice):
        np.testing.assert_array_equal(v[:, :, :, :, 0], v[:, :, :, :, 11])
    task = rate.mean(-1)
    bycase = task.mean(1)
    guard = bycase[..., 0] - bycase[..., 1:7].max(-1)
    overall = bycase.mean(1)
    delta = task[..., 0:1].mean(2) - task[..., 1:7].mean(2)
    advantage = delta.mean(1).min(-1)
    side = task[..., 3] - task[..., 9]
    gain = side.mean(1)
    draws = np.random.default_rng(SEED).multinomial(
        128, np.full(128, 1 / 128), size=(2, 10000)
    )

    def boot(z):
        return np.stack(
            [
                (w @ a.reshape(128, -1) / 128).reshape(10000, *a.shape[1:])
                for w, a in zip(draws, z, strict=True)
            ],
            axis=1,
        )

    band = np.quantile(boot(delta).min(-1), [0.025, 0.975], axis=0)
    side_band = np.quantile(boot(side), [0.025, 0.975], axis=0)
    passes = (
        (advantage >= 0.01 - 1e-12) & (band[0] > 0) & (guard.min(1) >= -0.01 - 1e-12)
    )
    pool = (
        (gain[:, 2] >= 0.05 - 1e-12)
        & (side_band[0, :, 2] > 0)
        & (gain[:, 0] >= -0.02 - 1e-12)
    )
    count = (choice != choice[:, :, :, :, :1]).sum((1, 2, 5, 6))
    return {
        "rate": overall,
        "byCase": bycase,
        "best": 1 + overall[..., 1:7].argmax(-1),
        "gap": advantage,
        "interval": band,
        "caseGuard": guard,
        "localGain": gain,
        "localInterval": side_band,
        "passed": passes,
        "localPassed": pool,
        "screen": np.asarray(passes.all()),
        "localScreen": np.asarray(pool.all()),
        "disagreement": count,
    }


def report():
    score = io.load(src.file(6873, "score"), PINS[6873])
    policy = io.load(src.file(6872, "policy"), PINS[6872])
    audit = io.load(src.file(6874, "verify"), PINS[6874])
    return {
        "run": 6875,
        "registration": REG,
        "sources": [PINS[n] for n in (6872, 6873, 6874)],
        "models": src.MODELS,
        "readers": src.READERS,
        "cases": src.CASES,
        "seed": SEED,
        "layout": "Means by panel, model and reader. ByCase inserts transfer after panel. Paired environment intervals with strongest direct control reselected in 10000 replicates. LocalGain compares analytical target vs outside audits. Disagreements count 6144 decisions per panel and model.",
    }, evaluate(score, policy, audit)


if __name__ == "__main__":
    io.save(DEST, *report())
