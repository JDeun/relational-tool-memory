"""R5826. Evaluate the purchased evidence under unseen reliability changes."""

import numpy as np
import rtm_failure_log_probes as probes

plan, io = probes.plan, probes.io
REG = probes.REG
LOCK = "93850cbeecfb2b07374324e61ea4f18dc23f68bc"
ACTUAL = "0097fe2ffa416485b044909cb3e6f9df5fca443b8ed37b430b03ea1250ea7d8c"
DEST = io.ROOT / "rtm-autoresearch-5826-failure-log-transfer-score.json"


def integrate(law, forecast, actions, observed, targets, buy):
    if actions.shape != (len(buy), 8) or not np.isin(actions, [0, 1, 2]).all():
        raise ValueError("Invalid checks")
    if (
        law.shape != forecast.shape
        or law.shape != (*actions.shape, 3)
        or targets.shape != (*law.shape, 2)
        or observed.shape != law.shape
        or not ((law >= 0) & (forecast > 0)).all()
    ):
        raise ValueError("Unexpected conditional distributions")
    for a in (law, forecast):
        np.testing.assert_allclose(a.sum(-1), 1, rtol=0, atol=1e-12)
    purchased = actions[..., None]
    expected = np.where(
        purchased == 0, 2, np.where(purchased == 1, targets[..., 0], targets[..., 1])
    )
    if not np.array_equal(observed, expected):
        raise ValueError("Unpaid or incorrect observation")
    cost = probes.cause.FEE * (actions != 0)
    for cause in range(3):
        weights = forecast * (observed == observed[..., cause : cause + 1])
        weights /= weights.sum(-1, keepdims=True)
        forecast_bits = (weights[..., None] * targets).sum(-2)
        cost += law[..., cause] * ((forecast_bits - targets[..., cause, :]) ** 2).mean(
            -1
        )
    return cost.mean(-1) + probes.cause.FEE * buy / 8


def analyze(loss):
    if loss.shape != (2, 13, 8192) or not np.isfinite(loss).all():
        raise ValueError("Expected all blinded batches and arms")
    diff = loss[:, 1:] - loss[:, :1]
    gain = diff.mean(-1)
    se = diff.std(-1, ddof=1) / np.sqrt(diff.shape[-1])
    passed = ((gain >= 0.0001) & (gain - 3 * se > 0)).all(-1)
    return {"test": loss.mean(-1), "gain": gain, "se": se, "passed": passed}


def targets(x, messages):
    n = len(x["tool"])
    branches = np.empty((n, 8, 2, 2), np.uint8)
    for i, j, k in np.ndindex(n, 8, 2):
        tool = x["tool"][i]
        tag = probes.marker(("earlier", "later")[k], 8 * i + j)
        for bit in (0, 1):
            branches[i, j, k, bit] = probes.visible(
                probes.fresh.NAMES[tool], tag, False, bool(bit), messages[tool]
            )
    result = np.stack(
        [branches[:, :, col][:, :, probes.cause.PAIRS[:, col]] for col in (0, 1)],
        axis=-1,
    )
    np.testing.assert_array_equal(
        result, np.broadcast_to(probes.cause.PAIRS, result.shape)
    )
    return result


def truth_law(x, h, messages):
    # A controlled diagnostic already carries information about its case.
    # The latent law must be conditioned on that observation before scoring.
    match = h["diagnostic"][..., None] == probes.cause.PAIRS[:, 0]
    reliability = h["current"][:, None, None]
    joint = h["law"] * np.where(match, reliability, 1 - reliability)
    np.testing.assert_array_equal(x["log"], h["diagnostic"] ^ ~h["order"][:, None])
    for i, j in np.ndindex(x["log"].shape):
        k = x["tool"][i]
        value = probes.visible(
            probes.fresh.NAMES[k],
            probes.marker("trace", 8 * i + j),
            not h["order"][i],
            bool(h["diagnostic"][i, j]),
            messages[k],
        )
        if value != x["log"][i, j]:
            raise ArithmeticError("Inconsistent source message")
    return joint / joint.sum(-1, keepdims=True)


def report():
    x, v, h, messages = probes.read()
    observations = io.load(probes.DEST, ACTUAL)
    prior = probes.cause.prior(x["history"].reshape(-1, 12)).reshape(-1, 8, 3)
    law = truth_law(x, h, messages)
    y = targets(x, messages)
    buy = v["pay"]
    np.testing.assert_array_equal(observations["reply"], np.where(buy, h["order"], 2))
    loss = np.empty_like(buy, dtype=float)
    for idx in np.ndindex(buy.shape[:2]):
        forecast = probes.after(
            prior, x["log"], v["reliability"][idx], buy[idx], observations["reply"][idx]
        )
        chosen = observations["actions"][idx]
        np.testing.assert_array_equal(probes.cause.choose(forecast), chosen)
        loss[idx] = integrate(
            law, forecast, chosen, observations["observed"][idx], y, buy[idx]
        )
        alt = probes.transfer.base.actual(law, forecast) + buy[idx] * 0.04 / 8
        np.testing.assert_allclose(loss[idx], alt, atol=1e-12, rtol=0)
    np.testing.assert_allclose(loss[0, 7:], loss[1, 7:], rtol=0, atol=1e-12)
    stats = analyze(loss)
    mse = (v["reliability"] - h["current"]) ** 2

    def by_cell(x):
        return np.stack([x[..., h["cell"] == i].mean(-1) for i in range(4)], axis=-1)

    by = by_cell(loss)
    harm = by[:, 0, 1] - by[:, plan.kern.ARMS.index("ignore"), 1]
    stats.update(
        {
            "byCell": by,
            "harm": harm,
            "warning": harm > 0.001,
            "checkRate": buy.mean(-1),
            "mse": mse.mean(-1),
            "stateRate": (observations["actions"] != 0).mean((-1, -2)),
            "cellMse": by_cell(mse),
            "cellRate": by_cell(buy),
        }
    )
    return (
        {
            "run": 5826,
            "registration": REG,
            "lock": LOCK,
            "probes": ACTUAL,
            "plan": probes.SOURCE,
            "models": plan.MODELS,
            "arms": plan.kern.ARMS,
            "cells": plan.blind.CELLS,
            "bothPass": bool(stats["passed"].all()),
            "axes": "loss=model,arm,batch; gain=control minus interaction; law conditional on observed diagnostic; byCell=model,arm,condition; harm=interaction minus ignore on null; targets=batch,case,cause,bit",
            **{k: v.tolist() for k, v in stats.items()},
        },
        {"loss": loss, "conditionalLaw": law, "targets": y, **h, **stats},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
