"""R5661. Trust different components of frozen memory with a matched ridge readout."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_readout as readout
import rtm_carry_online_budget_confirmation_source_signed as old
import rtm_carry_online_budget_confirmation_source_state_ridge as head

source, prev, check = old.source, old.prev, old.check
mirror = old.old
live = mirror.old
REG = "4cecd0dbb793760bb4b27f808459909e53fcbedf"
LOCK = "b8efebb1973a21c420e2ecc816a6225733b80ae9b6ce4f471607c032fdc0aea3"
DEST = check.ROOT / "rtm-autoresearch-5661-confirmation-source-component.json"
RAW = DEST.with_suffix(".npz")
ARMS = (
    "hidden",
    "preMLP",
    "direct",
    "off",
    "cut",
    "reset",
    "counts",
    "linearCounts",
    "signed",
    "recent",
    "linear",
    "neutral",
)
CONTROL = (1, 2, 3, 4, 5, 6, 7, 10)
GATES = ("transfer", "component", "unique")


def validate():
    prev.verify(mirror.DEST, old.LOCK)
    prev.verify(old.DEST, LOCK)
    prev.verify(live.DEST, mirror.LOCK)
    live.validate_sources()


def features(i):
    _, v = live.read(i)
    np.testing.assert_array_equal(v["names"], ARMS[:6])
    grid = v["grid"]
    np.testing.assert_array_equal(grid, mirror.GRID)
    x = readout.raw_features(grid)
    y = x.copy()
    y[:, 3:] = 0.0
    states = np.stack([v[f"states_{j}"] for j in range(3)])
    result = np.concatenate(
        (states, np.broadcast_to([x, y], (3, 2, len(grid), 8))), axis=1
    )
    if result.shape != (3, 8, 2673, 8) or not np.isfinite(result).all():
        raise ValueError("Broken state catalog")
    return result


def decisions(scores):
    if scores.shape[-2:] != (12, 3) or not np.isfinite(scores).all():
        raise ValueError("Expected 12 complete arms")
    h = scores[..., 0:1, :2]
    improve = (scores[..., 8:, :2] - h >= 0.0001).all(-1)
    transfer = improve[..., 1] & improve[..., 3]
    component = transfer & improve[..., 0]
    wins = (scores[..., CONTROL, :2] > h).all(-1)
    unique = component & wins.all(-1)
    return np.stack((transfer, component, unique), axis=-1), wins


def readouts(x, pairs, rates):
    weights = np.stack([head.fit(arm, pairs, rates) for arm in x], axis=1)
    p = np.stack([head.predict(arm, weights[:, j]) for j, arm in enumerate(x)], axis=1)
    return weights, p


def evaluate(x, inputs, baseline, cost):
    scores = np.zeros((3, 2, 2, 64, 12, 3))
    weights = np.empty((3, 2, 2, 64, 8, 9))
    scores[..., 8:, :] = baseline[..., [0, 7, 8, 9], :]
    for j, e, n in np.ndindex(3, 2, 2):
        t = (j, e, n)
        rates = inputs["params"][t][:, 1:]
        weights[t], p = readouts(x[j], inputs["pairs"][e, n], rates)
        scores[t][:, :8] = old.adjusted.score.evaluate(
            inputs["laws"][e], p, rates[:, None], inputs["actual"], cost
        )
    np.testing.assert_allclose(scores[..., 11, 0], 0.25, rtol=0, atol=1e-12)
    flags, wins = decisions(scores)
    delta = scores[..., 8, :2] - scores[..., 0, :2]
    counts = flags.sum(3)
    mean = scores.mean((0, 3))
    doc = {
        "mean": mean.tolist(),
        "counts": counts.tolist(),
        "controlWins": wins.sum(3).tolist(),
        "delta": delta.mean((0, 3)).tolist(),
        "improved": (delta >= 0.0001).all(-1).sum(3).tolist(),
    }
    for i, k in enumerate(GATES):
        doc[k] = bool((counts[..., i] >= 60).all())
    return doc, {
        "scores": scores,
        "weights": weights,
        "flags": flags,
        "wins": wins,
        "delta": delta,
    }


def analyze(inputs, baseline, doc):
    doc.update(
        arms=ARMS,
        controls=[ARMS[i] for i in CONTROL],
        gates=GATES,
        fields=old.FIELDS,
        penalty=head.PENALTY,
        axes={
            "scores": "seed environment noise repeat arm field",
            "weights": "seed environment noise repeat firstEightArms (8 weights,offset)",
            "flags": "seed environment noise repeat gate",
            "counts": "seed environment noise gate",
            "wins": "seed environment noise repeat control",
            "controlWins": "seed environment noise control",
            "mean": "environment noise arm field",
            "delta": "signed minus hidden, environment noise loss. NPZ adds seed and repeat",
            "improved": "seed environment noise, vs signed alone",
        },
    )
    raw = {}
    for i, name in enumerate(check.MODELS):
        doc[name], values = evaluate(
            features(i), inputs, baseline[name + "_scores"], doc["cost"]
        )
        raw.update({name + "_" + k: v for k, v in values.items()})
    np.testing.assert_array_equal(
        raw["qwen_scores"][..., 6:8, :], raw["gemma_scores"][..., 6:8, :]
    )
    for k in GATES:
        doc[k] = all(doc[n][k] for n in check.MODELS)
    return doc, raw


def report():
    validate()
    parent = json.loads(old.DEST.read_text())
    doc = {
        k: parent[k] for k in ("cost", "archiveCost", "paths", "actual", "correlation")
    }
    doc.update(run=5661, registration=REG, source=LOCK)
    with np.load(mirror.RAW) as f, np.load(old.RAW) as g:
        np.testing.assert_array_equal(g["arms"], old.ARMS)
        data = {k: f[k] for k in ("actual", "laws", "pairs", "params")}
        return analyze(data, g, doc)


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
            "arms",
            "controls",
            "gates",
            "fields",
            "actual",
            "paths",
            "correlation",
        ),
    )
