"""R5835. Test a price calibrated on development groups and matched controls."""

import numpy as np
import rtm_failure_log_adjusted_probes as probes
import rtm_failure_log_transfer_score as ref

io, task = probes.io, probes.task
REG = task.REG
LOCK = "ab10ebc20a387153b58d94bafa6e431e9f4dc6e2"
SOURCE = "7e6f0e944f024cdb6c4321954a107340f6636254ac23e4baef2ac4b563410b56"
DEST = io.ROOT / "rtm-autoresearch-5835-failure-log-adjusted-score.json"
SINGLE = task.ARMS.index("single_interaction")
IGNORE = task.ARMS.index("ignore")


def analyze(loss, cell, rate):
    if (
        loss.shape != (2, len(task.ARMS), 8192)
        or not np.isfinite(loss).all()
        or not np.array_equal(np.bincount(cell), np.full(4, 2048))
    ):
        raise ValueError("Missing conditions or outcomes")
    test = loss.mean(-1)
    gap = loss[:, 1:] - loss[:, :1]
    gain = gap.mean(-1)
    se = gap.std(-1, ddof=1) / np.sqrt(loss.shape[-1])
    by = np.stack([loss[..., cell == i].mean(-1) for i in range(4)], axis=-1)
    excess = by[:, :, 1] - by[:, IGNORE : IGNORE + 1, 1]
    passed = (
        (excess[:, SINGLE] > 0)
        & (excess[:, 0] <= 0.001)
        & (excess[:, 0] <= excess[:, SINGLE] / 2)
        & (test[:, 0] < test[:, SINGLE])
        & (rate[:, 0] > 0)
    )
    arch = ((gain >= 0.0001) & (gain - 3 * se > 0)).all(-1)
    return {
        "test": test,
        "gain": gain,
        "se": se,
        "byCell": by,
        "harm": excess,
        "passed": passed,
        "architecture": arch,
    }


def report():
    x, h, v, messages = probes.read()
    obs = io.load(probes.DEST, SOURCE)
    law = ref.truth_law(x, h, messages)
    y = ref.targets(x, messages)
    np.testing.assert_array_equal(obs["reply"], np.where(v["pay"], h["order"], 2))
    loss = np.empty_like(v["pay"], dtype=float)
    for i, forecast in probes.reapply(x, v, obs["reply"]):
        chosen = obs["checks"][i]
        np.testing.assert_array_equal(probes.probes.cause.choose(forecast), chosen)
        loss[i] = ref.integrate(
            law, forecast, chosen, obs["observed"][i], y, v["pay"][i]
        )
        other = (
            task.penalty.base.actual(law, forecast)
            + task.penalty.base.fee * v["pay"][i] / 8
        )
        np.testing.assert_allclose(other, loss[i], rtol=0, atol=1e-12)
    for a in (*range(7, 13), *range(14, 19)):
        for i in (a, a + 19):
            np.testing.assert_allclose(loss[0, i], loss[1, i], rtol=0, atol=1e-12)
    stats = analyze(loss, h["cell"], v["pay"].mean(-1))
    stats["rate"] = v["pay"].mean(-1)
    stats["stateRate"] = (obs["checks"] != 0).mean((-1, -2))
    stats["byRate"] = np.stack(
        [v["pay"][..., h["cell"] == i].mean(-1) for i in range(4)], axis=-1
    )
    return (
        {
            "run": 5835,
            "registration": REG,
            "lock": LOCK,
            "source": SOURCE,
            "models": probes.mix.plan.MODELS,
            "arms": task.ARMS,
            "cells": probes.mix.plan.blind.CELLS,
            "policyPass": bool(stats["passed"].all()),
            "structurePass": bool(stats["architecture"].all()),
            "axes": "loss=model,arm,batch; gain=other minus adjusted interaction; harm=null minus ignore; byCell and byWeight=model,arm,condition",
            **{k: v.tolist() for k, v in stats.items()},
        },
        {"loss": loss, "conditional": law, "targets": y, **h, **stats},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
