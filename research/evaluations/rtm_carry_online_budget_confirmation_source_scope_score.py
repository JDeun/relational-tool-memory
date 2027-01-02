"""R5745. Open parser targets only after the scope predictions are pinned."""

import argparse
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_scope_run as run

score = run.score
FORECAST = "f90f895d449245e4e6c99c55ebeb99de1230c6a4fc2b9a2ecd85bd1e170480fa"
COMMIT = "9e48f4089c2246e23b9d5974c49839873ed42c42"
DEST = score.path(5745, "scope_score")
KEYS = (
    "run",
    "registration",
    "predictionsDigest",
    "forecastCommit",
    "arms",
    "fields",
    "fee",
    "margin",
    "draws",
    "bootstrapSeed",
)


def recover(layout, evidence):
    """Reconstruct the six-bit stratum from the nine observations, without the target."""
    s, axis = map(int, layout)
    base = [0] * 4
    for i, result in enumerate(evidence[:4]):
        base[(s + i) % 4] = int(result)
    effects = [0] * 2
    effects[axis] = int(evidence[4] ^ evidence[0])
    effects[1 - axis] = int(evidence[7] ^ evidence[0])
    if any(evidence[4 + i] ^ evidence[i] != effects[axis] for i in range(3)):
        raise ValueError("Inconsistent original contrast")
    if (evidence[8] ^ evidence[1]) != effects[1 - axis]:
        raise ValueError("Inconsistent second axis")
    return sum(value << j for j, value in enumerate(base + effects))


def acquire():
    if DEST.exists() or DEST.with_suffix(".npz").exists():
        raise FileExistsError("Use the sealed outcomes")
    provider = run.tools.Provider(outcomes=True)
    target = []
    mechanism = []
    for i in range(run.tools.EPISODES):
        target.append(provider.targets(i))
        mechanism.append(provider.reveal(i))
    return np.array(target), np.array(mechanism)


def report(fresh):
    score.source.prev.verify(run.DEST, FORECAST)
    with np.load(run.DEST.with_suffix(".npz")) as source:
        v = {k: source[k] for k in source.files}
    np.testing.assert_array_equal(v["ids"], np.arange(2048))
    if v["actions"].shape != (2048, 2) or np.any(
        v["actions"][:, 0] == v["actions"][:, 1]
    ):
        raise ValueError("Probe schedule")
    policies = np.array(
        [recover(a, b) for a, b in zip(v["layout"], v["evidence"], strict=True)]
    )
    if fresh:
        target, mechanism = acquire()
    else:
        score.verify_pair(DEST)
        with np.load(DEST.with_suffix(".npz")) as sealed:
            target, mechanism = sealed["target"], sealed["mechanism"]
    rows = np.column_stack((policies, v["layout"], mechanism))
    expected = set(product(range(64), range(4), range(2), range(4)))
    if set(map(tuple, rows)) != expected:
        raise ValueError("Factorial coverage mismatch")
    errors = v["stateError"].max(-1)
    doc, raw = run.metrics.evaluate(
        v["predictions"],
        target,
        mechanism,
        policies,
        v["predicted"],
        errors,
        np.full(len(target), v["actions"].shape[1], int),
    )
    raw["layout"] = v["layout"]
    raw["ids"] = v["ids"]
    damaged = (v["damaged"] - target) ** 2
    raw["damagedBrier"] = damaged
    doc.update(
        run=5745,
        registration=run.REG,
        predictionsDigest=FORECAST,
        forecastCommit=COMMIT,
        targetOutputs=int(target.size),
        causes=run.CAUSES,
        identifiedAfterOne=int(v["survivors"][:, 0, 1].sum()),
        identifiedAfterTwo=int(v["survivors"][:, 1, 1].sum()),
        changedOnCorruption=int(
            (abs(v["predictions"][:, 0] - v["damaged"]).max(-1) > 1e-7).sum()
        ),
        damagedBrier=float(damaged.mean()),
        correctionUnknown=int((v["badCause"] < 0).sum()),
        callsByPosition=np.stack(
            [np.bincount(x, minlength=3) for x in v["actions"].T]
        ).tolist(),
        axes={
            "values": "episode, method, field",
            "byCause": "cause, method, field",
            "difference": "control minus selected including status fees, arms[1:]",
            "policyDifference": "policy, control minus selected",
            "bootstrap": "sample, control minus selected",
            "damagedBrier": "episode, target, squared error before correction",
        },
    )
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire", action="store_true")
    score.source.store_results(*report(parser.parse_args().acquire), DEST, KEYS)
