"""R5829. Test reduction in overconfidence and unique contribution of memory separately."""

import numpy as np
import rtm_failure_log_mixture_probes as probes
import rtm_failure_log_transfer_score as ref

mix, io = probes.mix, probes.io
REG = probes.REG
LOCK = "cb64c125b51dbb1499146336bae6a94e9d5e3a86"
ACTUAL = "93bb5745a42cd374b29e7968869bd8cc1c05810a8cb6bc2385f5d45657818e80"
DEST = io.ROOT / "rtm-autoresearch-5829-failure-log-mixture-score.json"
SINGLE = mix.ARMS.index("single_interaction")
IGNORE = mix.ARMS.index("ignore")


def analyze(loss, cell):
    if (
        loss.shape != (2, len(mix.ARMS), 8192)
        or not np.isfinite(loss).all()
        or not np.array_equal(np.bincount(cell), np.full(4, 2048))
    ):
        raise ValueError("Incomplete comparison")
    gap = loss[:, 1:] - loss[:, :1]
    gain = gap.mean(-1)
    se = gap.std(-1, ddof=1) / np.sqrt(loss.shape[-1])
    test = loss.mean(-1)
    by = np.stack([loss[..., cell == i].mean(-1) for i in range(4)], axis=-1)
    harm = by[:, :, 1] - by[:, IGNORE : IGNORE + 1, 1]
    reduced = (harm[:, SINGLE] > 0) & (harm[:, 0] <= harm[:, SINGLE] / 2)
    passed = reduced & (harm[:, 0] <= 0.001) & (test[:, 0] < test[:, SINGLE])
    architecture = ((gain >= 0.0001) & (gain - 3 * se > 0)).all(-1)
    return {
        "test": test,
        "byCell": by,
        "harm": harm,
        "gain": gain,
        "se": se,
        "reduced": reduced,
        "passed": passed,
        "architecture": architecture,
    }


def report():
    x, h, v, messages = probes.read()
    obs = io.load(probes.DEST, ACTUAL)
    np.testing.assert_array_equal(obs["reply"], np.where(v["pay"], h["order"], 2))
    law = ref.truth_law(x, h, messages)
    targets = ref.targets(x, messages)
    loss = np.empty_like(v["pay"], dtype=float)
    for i, forecast in probes.reapply(x, v, obs["reply"]):
        checks = obs["checks"][i]
        np.testing.assert_array_equal(checks, probes.probes.cause.choose(forecast))
        loss[i] = ref.integrate(
            law, forecast, checks, obs["observed"][i], targets, v["pay"][i]
        )
        other = (
            probes.probes.transfer.base.actual(law, forecast) + 0.04 * v["pay"][i] / 8
        )
        np.testing.assert_allclose(other, loss[i], atol=1e-12, rtol=0)
    for a in (*range(7, 13), *range(14, 19)):
        np.testing.assert_allclose(loss[0, a], loss[1, a], rtol=0, atol=1e-12)
    stats = analyze(loss, h["cell"])
    stats["rate"] = v["pay"].mean(-1)
    stats["itemRate"] = (obs["checks"] != 0).mean((-1, -2))
    stats["byRate"] = np.stack(
        [v["pay"][..., h["cell"] == i].mean(-1) for i in range(4)], axis=-1
    )
    return (
        {
            "run": 5829,
            "registration": REG,
            "lock": LOCK,
            "source": ACTUAL,
            "models": mix.plan.MODELS,
            "arms": mix.ARMS,
            "cells": mix.plan.blind.CELLS,
            "policyPass": bool(stats["passed"].all()),
            "structurePass": bool(stats["architecture"].all()),
            "axes": "loss=model,arm,batch; gain=other minus primary; harm=null loss minus ignore; byCell and byRate=model,arm,condition",
            **{k: v.tolist() for k, v in stats.items()},
        },
        {"loss": loss, "conditional": law, "targets": targets, **h, **stats},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
