"""R5752. Obtain both held-out implementations under each conditional effect."""

import argparse

import numpy as np
import rtm_carry_online_budget_confirmation_source_copies_forecast as run
import rtm_carry_online_budget_confirmation_source_copies_metrics as metrics
import rtm_carry_online_budget_confirmation_source_scope_score as prev

score = run.score
DEST = score.path(5752, "copies_score")
COMMIT = "b3cfd1b24ef61be6509b63491a0ae7b906a3c3ce"
FORECAST = "f4db1f44b301f9fa142d9a087210a6bcf2500dc5f3f5d3a58c34ca8b7aa821aa"
KEYS = (
    "run",
    "registration",
    "predictionsDigest",
    "forecastCommit",
    "arms",
    "copies",
    "fields",
)


def targets(layout, policy):
    if DEST.exists() or DEST.with_suffix(".npz").exists():
        raise FileExistsError("Use archived outcomes")
    target = np.empty((len(policy), 2, 2), dtype=np.int64)
    for i, ((s, axis), bits) in enumerate(zip(layout, policy, strict=True)):
        rows = run.tools.descriptors(int(s), int(axis))[2]
        o = (int(bits) >> (4 + int(axis))) & 1
        for z in range(2):
            for j, row in enumerate(rows):
                target[i, z, j] = run.tools._execute(
                    row, int(bits), o ^ z, f"goal-{i}-{z}-{j}", target=True
                )
    return target


def report(fresh):
    score.source.prev.verify(run.DEST, FORECAST)
    with np.load(run.DEST.with_suffix(".npz")) as src:
        v = {key: src[key] for key in src.files}
    np.testing.assert_array_equal(v["ids"], np.arange(run.N))
    if (
        tuple(v["arms"]) != metrics.ARMS
        or tuple(v["copies"]) != (1, 3, 5)
        or v["registration"].item() != run.REG
    ):
        raise ValueError("Mismatched frozen inputs")
    policy = np.array(
        [prev.recover(a, b[:9]) for a, b in zip(v["layout"], v["answers"], strict=True)]
    )
    if fresh:
        target = targets(v["layout"], policy)
    else:
        score.verify_pair(DEST)
        with np.load(DEST.with_suffix(".npz")) as saved:
            target = saved["target"]
    doc, raw = metrics.evaluate(
        v["predictions"],
        target,
        v["layout"],
        v["answers"],
        v["restoreError"],
        v["corruptedShift"],
    )
    doc.update(
        run=5752,
        registration=run.REG,
        predictionsDigest=FORECAST,
        forecastCommit=COMMIT,
        targetOutputs=target.size,
        targetAxes="episode, imposed effect Z, goal",
    )
    raw.update(target=target, ids=v["ids"])
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire", action="store_true")
    score.source.store_results(*report(parser.parse_args().acquire), DEST, KEYS)
