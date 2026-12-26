"""R6677. Freeze both intent gates and seven readers without grading outcomes."""

import json

import numpy as np
import rtm_repair_crossbody_data as data

PINS = data.PINS
io = data.io
DEST = data.file(6677, "policy")
HEADS = ("off", "internal", "linear", "tanh", "tangent", "tangentFit", "empty")
GATES = ("history", "order", "on", "off")


def activation(a, task, logits, center):
    if (
        logits.shape != (2, 96, 2, 2)
        or task.shape != (1752,)
        or center.shape != (2,)
        or not all(np.isfinite(v).all() for v in (task, logits, center))
    ):
        raise ValueError("Invalid intent evidence")
    diff = np.subtract(logits[..., 0], logits[..., 1], dtype=np.float64)
    raw = (diff[..., 0] - diff[..., 1]) / 2
    order = raw[0] - center[a["locale"]]
    score = np.stack((raw[1], order))
    pos = a["row"]
    if (
        pos.shape != (1752,)
        or pos.dtype.kind not in "iu"
        or pos.min() != 0
        or pos.max() != 95
    ):
        raise ValueError("Wrong mapping")
    gate = (score[:, pos] > 0) & (task > 0)
    mask = np.vstack((gate, np.ones_like(gate[:1]), np.zeros_like(gate[:1])))
    return score, mask[:, :1728].reshape(4, 18, 2, 48), mask[:, 1728:]


def report():
    a = io.load(data.DEST, PINS[6672])
    center = io.load(data.prev.file(6658, "gate"), PINS[6658])["center"]
    rows = []
    for j, name in enumerate(data.NAMES):
        raw = data.file(6673 + j, name)
        path = data.file(6675 + j, "apply-" + name)
        capture = io.load(raw, PINS[6673 + j])
        run = io.load(path, PINS[6675 + j])
        meta = json.loads(path.read_text())
        if (
            meta["registration"] != data.REG
            or meta["heads"] != list(HEADS)
            or meta["revision"] != json.loads(raw.read_text())["revision"]
            or not {PINS[6672], PINS[6673 + j]} <= set(meta["sources"])
        ):
            raise ValueError("Reader drift")
        v = run["margin"]
        if v.shape != (2, 7, 18, 2, 48, 4, 2, 16) or not np.isfinite(v).all():
            raise ValueError("Invalid responses")
        y = capture["logits"][:3456].astype(float).reshape(18, 2, 48, 2, 2)
        b = y[..., 0] - y[..., 1]
        base = (b[..., 0] - b[..., 1]) / 2
        np.testing.assert_array_equal(
            v[:, 0], np.broadcast_to(base[..., None, None, None], v[:, 0].shape)
        )
        np.testing.assert_allclose(run["zero"], base, atol=1e-3, rtol=0)
        if (
            run["live"].shape != (8, 2)
            or not (run["live"][:, 0] == 24).all()
            or run["live"][:, 1].max() > 1e-3
        ):
            raise ValueError("Full-check failure")
        rows.append(activation(a, run["task"], capture["askLogits"], center[j]))
    scores, active, ordinary = [np.stack(v) for v in zip(*rows, strict=True)]
    return {
        "run": 6677,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6658, 6672, 6673, 6674, 6675, 6676)],
        "gates": GATES,
        "heads": HEADS,
        "layout": "Score by model, probe, distinct question. Mask by model, gate, style, role, ticket. Both learned decisions must pass the task filter. No role or topic key used to set a threshold.",
    }, {"score": scores, "active": active, "ordinary": ordinary}


if __name__ == "__main__":
    io.save(DEST, *report())
