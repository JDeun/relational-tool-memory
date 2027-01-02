"""R6861. Test two fixed-risk transfer predictions on matched inspections."""

import numpy as np
import rtm_repair_pairwrite_data as text
import rtm_repair_parity_bound as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6861, "decision")
SEED = 685703


def evaluate(score, pairs):
    rate = score["rate"]
    if (
        rate.shape != (5, 3, 2, 2, 48, 64)
        or not np.isfinite(rate).all()
        or rate.min() < -1e-12
        or rate.max() > 1 + 1e-12
        or pairs.shape != (6, 2, 2, 2)
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(48))
    ):
        raise ValueError("Unexpected library replay")
    np.testing.assert_array_equal(rate[3, 0], rate[3, 2])
    np.testing.assert_array_equal(rate[0, 0], rate[0, 1])
    index = pairs.transpose(1, 0, 2, 3).reshape(2, 12, 2)
    paired = rate.mean(-1)[..., index].mean(-1).reshape(5, 3, 2, 2, 24)
    delta = np.stack((paired[3, 0] - paired[3, 1], paired[1, 0] - paired[1, 2]))
    rng = np.random.default_rng(SEED)
    draw = rng.multinomial(12, np.full(12, 1 / 12), size=(10000, 2)).reshape(-1, 24)
    samples = (draw @ delta.reshape(-1, 24).T / 24).reshape(-1, 2, 2, 2)
    interval = np.quantile(samples, [0.025, 0.975], axis=0)
    lead = delta.mean(-1)
    passed = (lead >= 0.005 - 1e-12) & (interval[0] > 0)
    return {
        "mean": paired.mean(-1),
        "oracle": score["oracle"].mean((-1, -2)),
        "lead": lead,
        "interval": interval,
        "passed": passed,
        "screen": passed.all((1, 2)),
    }


def report():
    v = io.load(src.file(6860, "verify"), PINS[6860])
    a = io.load(src.file(6859, "score"), PINS[6859])
    u = io.load(src.file(6858, "policy"), PINS[6858])
    np.testing.assert_array_equal(u["answers"][3, 0], u["answers"][3, 2])
    if not v["passed"] or v["maxError"] > 1e-12 or a["maxError"] > 1e-12:
        raise ValueError("Reconstruction failed")
    pairs = io.load(text.file(6848, "score"), PINS[6848])["pairs"]
    return {
        "run": 6861,
        "registration": REG,
        "sources": [PINS[n] for n in (6848, 6858, 6859, 6860)],
        "seed": SEED,
        "comparisons": ["halfAgainstStable", "tenthAgainstMarginal"],
        "models": text.MODELS,
        "layout": "Expected uninspected accuracy by risk, method, panel and model. Leads and paired 95 percent bands by comparison, panel and model. All draw units keep opposite requests together and hold their histories fixed.",
    }, evaluate(a, pairs)


if __name__ == "__main__":
    io.save(DEST, *report())
