"""R5749. Score both targets after locking the predictions and control arms."""

import argparse

import numpy as np
import rtm_carry_online_budget_confirmation_source_scope_score as prev
import rtm_carry_online_budget_confirmation_source_scope_twin_forecast as run
import rtm_carry_online_budget_confirmation_source_scope_twin_metrics as metrics

score = run.score
FORECAST = "2a4a786e5a0bb801f1ce6ce28879bce9d151ea64318f488364c9b2173a268b53"
COMMIT = "470ad3670f803f0ce81960bab4366694bee6991e"
DEST = score.path(5749, "twin_score")
KEYS = prev.KEYS + ("controls",)


def acquire():
    if DEST.exists() or DEST.with_suffix(".npz").exists():
        raise FileExistsError("Use the sealed outcomes")
    provider = run.tools.Provider(outcomes=True)
    target, causes, exceptions = [], [], []
    for i in range(run.tools.EPISODES):
        target.append(provider.targets(i))
        cause, exception = provider.reveal(i)
        causes.append(cause)
        exceptions.append(exception)
    return np.array(target), np.array(causes), np.array(exceptions)


def report(fresh):
    score.source.prev.verify(run.DEST, FORECAST)
    with np.load(run.DEST.with_suffix(".npz")) as source:
        v = {k: source[k] for k in source.files}
    np.testing.assert_array_equal(v["ids"], np.arange(metrics.N))
    if tuple(v["arms"]) != metrics.ARMS or metrics.ARMS != run.ARMS:
        raise ValueError("Unregistered forecast arms")
    if run.tools.EPISODES != metrics.N or v["registration"].item() != run.REG:
        raise ValueError("Inconsistent forecast protocol")
    bits = np.array(
        [prev.recover(a, b[:9]) for a, b in zip(v["layout"], v["answers"], strict=True)]
    )
    if fresh:
        target, causes, exceptions = acquire()
    else:
        score.verify_pair(DEST)
        with np.load(DEST.with_suffix(".npz")) as sealed:
            target, causes, exceptions = (
                sealed["target"],
                sealed["causes"],
                sealed["exceptions"],
            )
    doc, raw = metrics.evaluate(
        v["predictions"],
        target,
        bits,
        v["layout"],
        causes,
        exceptions,
        v["outside"],
        v["answers"],
    )
    raw["ids"] = v["ids"]
    doc.update(
        run=5749,
        registration=run.REG,
        predictionsDigest=FORECAST,
        forecastCommit=COMMIT,
        targetOutputs=int(target.size),
        causeOrder=run.memory.CAUSES,
        axes={
            "targetValues": "episode, arm, target, field",
            "byTarget": "target, arm, field",
            "byCause": "original scope, arm, field",
            "byException": "exception bit, arm, field",
            "pairs": "original scenario, exception bit gives episode index",
            "detectionConfusion": "exception bit, disagreement flag",
            "difference": "cost of control minus cost of T-only per controls",
            "targetDifference": "target, control",
            "bootstrap": "policy resample, control",
        },
    )
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire", action="store_true")
    score.source.store_results(*report(parser.parse_args().acquire), DEST, KEYS)
