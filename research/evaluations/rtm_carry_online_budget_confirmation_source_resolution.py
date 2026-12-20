"""R5641. Test information recovery with 48 observations and three stored totals."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_split as split
import rtm_carry_online_budget_confirmation_source_twins as twins

prev, check = twins.prev, twins.check
REG = "f3a1a9559b157231273987f79d2a28c9aa6978fe"
LOCK = "43df97c567e6037db3c4948bdd5c30b69a1161ec74f89d62207077609aeaeb1e"
DEST = check.ROOT / "rtm-autoresearch-5641-confirmation-source-resolution.json"
RAW = DEST.with_suffix(".npz")
LAYOUTS = ("16_16_16", "16_16_8_8", "32_8_8")
RATES = ("true", "seed0", "seed1", "seed2")


def merged(rows):
    x = rows.astype(np.int64, copy=False)
    return (x[:, 0] + x[:, 1]) * 81 + x[:, 2] * 9 + x[:, 3]


def reduce(joint, index):
    out = np.zeros((int(index.max()) + 1, *joint.shape[1:]))
    np.add.at(out, index, joint)
    return out


def joints(rows, q, coarse_grid):
    result = np.stack(
        [split.distribution(rows, q, paths, np.full(3, 1 / 3)) for paths in twins.PATHS]
    )
    for sub, ref in zip(result, twins.laws(coarse_grid, q), strict=True):
        np.testing.assert_allclose(
            reduce(sub, split.coarse(rows)), ref, rtol=0, atol=1e-12
        )
    return result


def predictions(laws, rows):
    common = laws.mean(0).sum(1)

    def compute(index):
        probs = reduce(common, index)
        return (probs[:, 1] / probs.sum(1))[index]

    result = np.stack(
        [
            compute(idx)
            for idx in (split.coarse(rows), np.arange(len(rows)), merged(rows))
        ]
    )
    np.testing.assert_allclose(result[0], 0.5, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result[1], result[2], atol=1e-12, rtol=0)
    return result


def qualify(scores):
    if scores.shape != (4, 3, 3, 3) or not np.isfinite(scores).all():
        raise ValueError("Need rates, laws, layouts, metrics")
    gains = scores[:, :, :1, :2] - scores[:, :, 1:, :2]
    return gains, (gains >= 0.0001).all(-1), (gains > 0).all(-1)


def report():
    prev.verify(twins.DEST, LOCK)
    _, data = check.load(0)
    actual = data["q"]
    rates = np.stack([actual, *[check.policy.controls(data, i)[0] for i in range(3)]])
    rows = split.grid()
    truth = joints(rows, actual, data["grid"])
    forecasts = []
    scores = []
    for q in rates:
        p = predictions(joints(rows, q, data["grid"]), rows)
        forecasts.append(p)
        panels = np.stack(
            [
                [
                    prev.score.evaluate(law, prob, q, actual, float(data["cost"]), 1.0)
                    for prob in p
                ]
                for law in truth
            ]
        )
        scores.append(np.concatenate((panels, panels.mean(0, keepdims=True)), axis=0))
    scores, forecasts = map(np.stack, (scores, forecasts))
    np.testing.assert_allclose(scores[:, :, 1], scores[:, :, 2], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        scores[0, 2, 0, :2],
        twins.bounds(actual, float(data["cost"])),
        atol=1e-12,
        rtol=0,
    )
    gains, flags, strict = qualify(scores)
    variance = ((forecasts[0, 1:] - 0.5) ** 2) @ truth.mean(0).sum((1, 2))
    np.testing.assert_allclose(gains[0, 2, :, 0], variance, atol=1e-12, rtol=0)
    doc = {
        "run": 5641,
        "registration": REG,
        "source": LOCK,
        "rates": RATES,
        "laws": twins.LAWS,
        "layouts": LAYOUTS,
        "fields": prev.score.FIELDS,
        "paths": twins.PATHS,
        "checkCost": float(data["cost"]),
        "scores": scores.tolist(),
        "gains": gains.tolist(),
        "variance": variance.tolist(),
        "maxPredictionGap": float(abs(forecasts[:, 1] - forecasts[:, 2]).max()),
        "maxScoreGap": float(abs(scores[:, :, 1] - scores[:, :, 2]).max()),
        "flags": flags.tolist(),
        "strict": strict.tolist(),
        "information": bool(flags[:, 2].all()),
        "improvesBoth": bool(strict[:, :2].all()),
        "axes": {
            "scores": "rate law layout field",
            "truth": "lawAB splitRow path class",
            "predictions": "rate layout splitRow",
            "gains": "rate law splitLayout loss",
            "flags": "rate law splitLayout. Both gains at least 0.0001.",
            "strict": "rate law splitLayout. Both gains positive.",
        },
    }
    return doc, {
        "rows": rows,
        "q": rates,
        "truth": truth,
        "predictions": forecasts,
        "scores": scores,
        "gains": gains,
        "flags": flags,
        "strict": strict,
    }


def save(doc, raw):
    prev.old.check_arrays(
        RAW,
        {
            **{
                k: doc[k]
                for k in ("run", "registration", "rates", "laws", "layouts", "fields")
            },
            **raw,
        },
    )
    doc["raw"] = check.sha(RAW)
    buf = json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(buf)
    if DEST.read_text() != buf:
        raise ValueError("Different replay")
    print(check.sha(DEST))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    save(*report())
