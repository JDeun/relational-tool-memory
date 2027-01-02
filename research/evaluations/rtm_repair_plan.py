"""R6084. Freeze no-intercept calibration and one inspection per pair."""

import json

import numpy as np
import rtm_repair_data as data
import rtm_trace_suspend_ordinary as ordinary
from rtm_prefix_locks import PINS

io = data.io
DEST = data.file(6084, "plan")
ARMS = (
    "joint",
    "episodeOnly",
    "relationOnly",
    "off",
    "lexical",
    "projection",
    "logistic",
    "outside",
)


def balance(y):
    gap = y[..., 0] - y[..., 1]
    return (gap[..., 0] - gap[..., 1]) / 2


def sigmoid(x):
    return 0.5 + 0.5 * np.tanh(0.5 * x)


def calibrate(raw, development):
    """One nonnegative slope per reader under ridge cross entropy."""
    if (
        raw.ndim != 2
        or raw.shape[1] != 96
        or development.shape != (16,)
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Calibration data")
    rms = np.sqrt(np.mean(raw[:, :32] ** 2, -1, keepdims=True))
    scale = np.where(rms < 1e-7, 1.0, rms)
    x = raw[:, 32:48] / scale
    # The derivative is monotone and bounded below by -1/b + .001 b at b>0.
    lo = np.zeros_like(scale)
    hi = np.full_like(scale, 64.0)
    for _ in range(64):
        mid = (lo + hi) / 2
        grad = ((sigmoid(x * mid) - development) * x).mean(
            -1, keepdims=True
        ) + 1e-3 * mid
        lo, hi = np.where(grad < 0, mid, lo), np.where(grad < 0, hi, mid)
    return lo / scale


def purchase(prob):
    if prob.shape[-2:] != (12, 4) or not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError("Invalid probabilities")
    idx = np.abs(prob - 0.5).argmin(-1)
    return np.arange(4) == idx[..., None]


def read(i, a):
    name = data.MODELS[i]
    origin = data.file(6080 + i, name)
    fit = data.file(6082 + i, "fit-" + name)
    info, m = (json.loads(path.read_text()) for path in (origin, fit))
    x = io.load(origin, PINS[6080 + i])
    v = io.load(fit, PINS[6082 + i])
    if not (
        info["registration"] == m["registration"] == data.REG
        and info["revision"] == m["revision"]
        and info["source"] == PINS[6079]
        and info["ordinary"] == [6, 0]
        and m["source"] == PINS[6080 + i]
        and m["arms"] == list(ARMS)
        and m["offGap"] <= 1e-3
        and m["ratio"] <= 0.20001
        and all(n > 0 and err < 1e-3 for n, err in m["live"])
        and 0 <= m["internal"] - m["external"] < 5
    ):
        raise ValueError("Calibration source mismatch")
    strings = np.concatenate([a["prompts"].ravel(), ordinary.prompts().ravel()])
    _, reverse = np.unique(strings, return_inverse=True)
    np.testing.assert_array_equal(reverse, x["reverse"])
    ids = reverse[:288].reshape(24, 6, 2)[:, 2:].reshape(96, 2)
    np.testing.assert_array_equal(v["states"][0], v["states"][2])
    np.testing.assert_array_equal(v["logits"][0], v["logits"][-1])
    np.testing.assert_array_equal(v["score"][:3], balance(v["logits"][:3]))
    np.testing.assert_array_equal(v["score"][3], balance(x["logits"][ids]))
    np.testing.assert_allclose(v["logits"][3], x["logits"][ids], atol=1e-3, rtol=0)
    np.testing.assert_array_equal(v["score"][4:6], v["signals"].T)
    np.testing.assert_allclose(v["score"][4], a["episode"].ravel(), atol=1e-6, rtol=0)
    metrics = ordinary.measure(*v["general_logits"])
    np.testing.assert_array_equal(
        v["general_logits"][0], x["logits"][reverse[288:].reshape(24, 2)]
    )
    for key, t in metrics.items():
        np.testing.assert_array_equal(v["general_" + key], t)
    ab = calibrate(v["score"], data.schedule()[8:12].ravel() < 2)
    p = sigmoid(v["score"][:, 48:] * ab).reshape(8, 12, 4)
    changes = (v["states"][0, 48:] != v["states"][1, 48:]).any(-1).any(-1)
    revised = sigmoid(balance(v["logits"][[0, 4, 5], 48:]) * ab[0]).reshape(3, 12, 4)
    np.testing.assert_array_equal(revised[0], p[0])
    return {
        "slope": ab[:, 0],
        "prob": p,
        "buy": purchase(p),
        "changed": changes,
        "revision": revised,
        "ordinary": np.stack(
            [metrics[k] for k in ("count", "flipCount", "lostCount", "gainedCount")]
        ),
    }


def report():
    a = io.load(data.DEST, PINS[6079])
    values = [read(i, a) for i in range(2)]
    return {
        "run": 6084,
        "registration": data.REG,
        "sources": [PINS[n] for n in range(6079, 6084)],
        "arms": ARMS,
        "layout": "Two models, eight methods, twelve pairs, four incidents. Probability refers to field zero. Ordinary: both correct, changed, lost, gained by baseline, off and forced.",
    }, {k: np.stack([r[k] for r in values]) for k in values[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
