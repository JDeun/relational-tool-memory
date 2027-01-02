"""R5659. Estimate the direction of trust without observing the test environment."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_direction as direction
import rtm_carry_online_budget_confirmation_source_mirror as old
import rtm_carry_online_budget_confirmation_source_prior_score as prior

source, check, prev = old.source, old.check, old.prev
adjusted = old.old.old
REG = old.REG
LOCK = "89a9e23256ba272cc5a9e3de1d2012d22f244f87f0f5cf18207b477476f25d78"
DEST = check.ROOT / "rtm-autoresearch-5659-confirmation-source-signed.json"
RAW = DEST.with_suffix(".npz")
ARMS = (*old.ARMS, "linear", "neutral")
GATES = ("neutral", "recent", "transfer", "unique", "positiveOnly", "previous")
CONTROLS = (1, 2, 3, 4, 5, 6, 8)
FIELDS = prior.FIELDS


def policy(p, index, linear):
    if (
        p.shape != (8, 2673)
        or index.shape != (64, 8)
        or index.dtype.kind not in "iu"
        or not (np.abs(index.astype(float)) <= 16).all()
        or linear.shape != (64, 2673)
    ):
        raise ValueError("Expected registered arm, row and repeat axes")
    result = np.empty((64, 10, 2673))
    result[:, :8] = 0.5 + index[..., None] / 16 * (p[None] - 0.5)
    result[:, 8] = linear
    result[:, 9] = 0.5
    if not ((result >= 0) & (result <= 1)).all():
        raise ValueError("Invalid probability")
    return result


def score(law, actual, cost, p, pairs, fitted, linear):
    rates = fitted[:, 1:]
    index, stats = direction.estimate(p, pairs, rates)
    signed = policy(p, index, linear)
    result = adjusted.score.evaluate(law, signed, rates[:, None], actual, cost)
    # Replacing a negative sign by zero is exactly the neutral forecast.
    positive = np.where(index[..., None] < 0, result[:, 9:10], result[:, :8])
    np.testing.assert_allclose(
        result[:, 9],
        prior.evaluate(0.5 * np.ones(64), rates, 0.5, actual, cost),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result[:, :8][index == 0],
        np.broadcast_to(result[:, 9:10], (64, 8, 3))[index == 0],
        rtol=0,
        atol=1e-12,
    )
    strengths = adjusted.join.strength(pairs, p[7], p[:7], fitted)
    blend = np.rint(16 * strengths[..., 3]).astype(np.int8)
    original = adjusted.forecasts(p[7], p[:7], fitted, blend)
    previous = adjusted.score.evaluate(law, original, rates[:, None], actual, cost)
    frequency = prior.evaluate(fitted[:, 0], rates, 0.5, actual, cost)
    return {
        "index": index,
        "stats": stats,
        "scores": result,
        "positive": positive,
        "previous": previous,
        "frequency": frequency,
        "blend": blend,
    }


def decisions(scores, positive, previous):
    if (
        scores.shape[-2:] != (10, 3)
        or positive.shape != scores.shape[:-2] + (8, 3)
        or previous.shape != positive.shape
        or not all(np.isfinite(x).all() for x in (scores, positive, previous))
    ):
        raise ValueError("Expected three scores for all signed and comparison arms")
    h = scores[..., 0, :2]

    def better(x, margin=0.0001):
        return (x[..., :2] - h >= margin).all(-1)

    neutral = better(scores[..., 9, :])
    recent = better(scores[..., 7, :])
    transfer = neutral & recent
    wins = (scores[..., CONTROLS, :2] > h[..., None, :]).all(-1)
    flags = np.stack(
        [
            neutral,
            recent,
            transfer,
            transfer & wins.all(-1),
            better(positive[..., 0, :]),
            better(previous[..., 0, :]),
        ],
        axis=-1,
    )
    return flags, wins


def evaluate(f, name, actual, cost):
    values = {}
    for j, e, n in np.ndindex(3, 2, 2):
        params = f["params"][j, e, n]
        pairs = f["pairs"][e, n]
        p = f[name + "_predictions"][j]
        linear = direction.linear(old.GRID, pairs, params[:, 1:])
        result = score(f["laws"][e], actual, cost, p, pairs, params, linear)
        for k, x in result.items():
            if k not in values:
                values[k] = np.empty((3, 2, 2, *x.shape), dtype=x.dtype)
            values[k][j, e, n] = x
    flags, wins = decisions(values["scores"], values["positive"], values["previous"])
    values.update(flags=flags, wins=wins)
    counts = flags.sum(3)
    directions = np.stack(
        [
            (values["index"] < 0).sum(3),
            (values["index"] == 0).sum(3),
            (values["index"] > 0).sum(3),
        ],
        -1,
    )
    summary = {
        k: values[k].mean((0, 3)).tolist()
        for k in ("scores", "positive", "previous", "frequency")
    }
    summary.update(
        counts=counts.tolist(),
        directions=directions.tolist(),
        controlWins=wins.sum(3).tolist(),
        strength=(values["index"].mean((0, 3)) / 16).tolist(),
        transfer=bool((counts[..., 2] >= 60).all()),
        unique=bool((counts[..., 3] >= 60).all()),
    )
    return summary, values


def report():
    prev.verify(old.DEST, LOCK)
    d = json.loads(old.DEST.read_text())
    doc = {
        k: d[k]
        for k in (
            "registration",
            "actual",
            "cost",
            "paths",
            "correlation",
            "archiveCost",
        )
    }
    assert d["registration"] == REG and d["arms"] == list(old.ARMS)
    doc.update(
        run=5659,
        source=LOCK,
        arms=ARMS,
        fields=FIELDS,
        gates=GATES,
        fit=direction.FIELDS,
        controls=[ARMS[i] for i in CONTROLS],
        axes={
            "scores": "environment noise arm field. NPZ prepends seed and inserts repeat after noise",
            "positive": "as scores for first 8 arms, restrict sign",
            "previous": "as scores for first 8 arms, R5657",
            "frequency": "as scores without arm",
            "flags": "seed environment noise repeat gate",
            "counts": "seed environment noise gate",
            "index": "seed environment noise repeat firstEightArms in sixteenths",
            "stats": "as index plus fit",
            "blend": "as index for first 7 R5657 arms",
            "directions": "seed environment noise firstEightArms (negative,zero,positive)",
            "controlWins": "seed environment noise control. NPZ wins adds repeat before control",
            "strength": "environment noise firstEightArms",
        },
    )
    raw = {}
    with np.load(old.RAW) as f:
        np.testing.assert_array_equal(f["actual"], doc["actual"])
        np.testing.assert_array_equal(f["grid"], old.GRID)
        for name in check.MODELS:
            doc[name], values = evaluate(f, name, f["actual"], doc["cost"])
            raw.update({name + "_" + k: v for k, v in values.items()})
    for k in ("transfer", "unique"):
        doc[k] = all(doc[n][k] for n in check.MODELS)
    for k in ("frequency", "scores"):
        a, b = [raw[name + "_" + k] for name in check.MODELS]
        if k == "scores":
            a, b = a[..., 8:, :], b[..., 8:, :]
        np.testing.assert_array_equal(a, b)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "source",
            "actual",
            "arms",
            "fields",
            "gates",
            "fit",
            "controls",
            "correlation",
        ),
    )
