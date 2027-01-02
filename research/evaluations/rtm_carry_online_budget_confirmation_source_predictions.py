"""R5618. Freeze forecasts using the R5614 single-read table on new evidence."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_evidence as evidence

from research.runtime import rtm_source_reliability as gate

REG = evidence.REG
TABLE = evidence.ROOT / "rtm-autoresearch-5614-confirmation-source-single.json"
LOCK = "6d89b9beca9369751d95e8f56ce968f94141c69b4316b7c692708004beab436b"
DEST = evidence.ROOT / "rtm-autoresearch-5618-confirmation-source-predictions.json"
RAW = DEST.with_suffix(".npz")
NAMES = ("hidden", "preMLP", "coefficients", "write", "raw", "outer", "counts", "off")
MODELS = ("qwen", "gemma")


def inputs():
    data = json.loads(evidence.DEST.read_text())
    if (
        data["registration"] != REG
        or data["raw"] != evidence.sha(evidence.RAW)
        or data["namespace"] != evidence.tool.NAMESPACE
        or data["run"] != 5617
    ):
        raise ValueError("Unrecognized evidence")
    rows = [
        evidence.features(i, v)
        for i, v in enumerate(evidence.records(evidence.RAW, evidence.tool.EPISODES))
    ]
    if rows != data["features"]:
        raise ValueError("Evidence and forecast input disagree")
    return np.asarray(rows, dtype=int)


def index(rows, keys):
    d, n, k, e, r, q, active, passive = rows.T
    if (
        not np.isin([d, e, r, q, active, passive], [0, 1]).all()
        or not np.isin(n, [4, 16]).all()
        or not ((0 <= k) & (k <= n)).all()
    ):
        raise ValueError("Outside trial domain")
    lookup = {tuple(key): i for i, key in enumerate(keys)}
    key = np.array([lookup[tuple(x)] for x in rows[:, :3]])
    context = 2 * e + r
    return (
        key,
        context,
        2 * context + (q ^ active),
        2 * context + q,
        2 * context + (q ^ passive),
    )


def exact(rows):
    d, n, k, e, r, q, active, _ = rows.T
    h = 9.0**k / (5.0**n + 9.0**k)
    rate = 0.5 + 0.4 * (0.25 * d + (1 - 0.5 * d) * h)
    return gate.combine(rate, e, r, q ^ active)[:, None]


def model(rows, keys, accuracy, prediction):
    key, context, corrected, original, passive = index(rows, keys)
    # Put the two advanced indices first. Each case retains all 15 replicates.
    probs = prediction.transpose(3, 5, 4, 0, 1, 2)
    a = accuracy.transpose(3, 4, 0, 1, 2)[key, context].reshape(
        len(rows), len(NAMES), 15
    )
    e, r, q, active = rows[:, 3:7].T
    pred = probs[key, corrected].reshape(len(rows), 4, len(NAMES), 15)
    actual = pred[:, 1]
    recomputed = gate.combine(
        a, e[:, None, None], r[:, None, None], (q ^ active)[:, None, None]
    )
    delta = float(np.max(np.abs(recomputed - actual)))
    if not delta < 1e-12:
        raise ValueError("Frozen forecasts and reliability scores disagree")
    np.testing.assert_array_equal(
        pred[:, 2], probs[key, corrected ^ 1, 1].reshape(actual.shape)
    )
    np.testing.assert_array_equal(pred[:, 3], actual)
    np.testing.assert_array_equal(a[:, -1], 0.7)
    raw = probs[key, original, 1].reshape(actual.shape)
    manual = probs[key, passive, 1].reshape(actual.shape)
    np.testing.assert_array_equal(manual, actual)
    out = {name: actual[:, j] for j, name in enumerate(NAMES)}
    out.update(
        first=pred[:, 0, 0],
        exact=exact(rows),
        uncorrected=raw[:, 0],
        raw_counts=raw[:, NAMES.index("counts")],
        passive=manual[:, 0],
        wrong=pred[:, 2, 0],
        restored=pred[:, 3, 0],
    )
    return out, delta


def forecasts(rows):
    if evidence.sha(TABLE) != LOCK:
        raise ValueError("Unknown R5614 table")
    info = json.loads(TABLE.read_text())
    path = TABLE.with_suffix(".npz")
    if info["raw"] != evidence.sha(path):
        raise ValueError("Unverified R5614 predictions")
    outputs = {}
    error = {}
    with np.load(path) as data:
        if tuple(data["names"]) != NAMES or int(data["run"]) != 5614:
            raise ValueError("Unknown forecast order")
        np.testing.assert_array_equal(data["bits"] @ [4, 2, 1], np.arange(8))
        np.testing.assert_array_equal(data["context"] @ [2, 1], np.arange(4))
        for name in MODELS:
            outputs[name], error[name] = model(
                rows, data["keys"], data[name + "_accuracy"], data[name + "_prediction"]
            )
    for arm in ("first", "counts", "off", "exact", "raw_counts"):
        np.testing.assert_allclose(
            outputs["qwen"][arm], outputs["gemma"][arm], atol=1e-12, rtol=0
        )
    return outputs, error


def freeze():
    rows = inputs()
    pred, delta = forecasts(rows)
    arrays = {n + "_" + arm: p for n, arms in pred.items() for arm, p in arms.items()}
    arrays.update(features=rows, registration=REG, run=5618)
    if not RAW.exists():
        with RAW.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
    with np.load(RAW) as data:
        if set(data.files) != set(arrays):
            raise ValueError("Wrong forecast keys")
        for key, value in arrays.items():
            np.testing.assert_array_equal(data[key], value)
    return evidence.save(
        DEST,
        evidence.line(
            {
                "run": 5618,
                "registration": REG,
                "evidence": evidence.sha(evidence.DEST),
                "table": LOCK,
                "raw": evidence.sha(RAW),
                "arms": list(pred["qwen"]),
                "models": MODELS,
                "recomputeMax": delta,
                "shape": "episode x (writer, rotation) flattened in row-major order, one column for exact",
                "target": "previous target parser decision equals current target parser decision",
                "episodes": len(rows),
                "interventionFlags": int(rows[:, 6].sum()),
            }
        ),
    )


if __name__ == "__main__":
    print(freeze())
