"""R7234. Choose from three interventions without reading the current answer."""

import json

import numpy as np
import rtm_repair_valuegrid_policy as g
import rtm_repair_writevalue_fit as dev

src, io, PINS, REG = g.src, g.io, g.PINS, g.REG
HASH = "27f5e40fcb9c80f672a62775f03dfe9292e42115d8056b4c02e620c4e6398518"
TRAIN = "3fc48fbd8c9b644d0bbdf7fcb1960add2ea5d121"
POLICIES = ("query+confidence", "confidence", "query", "thresholds")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-writevalue-{label}.json"


DEST = file(7234, "policy")


def coefficients():
    if io.sha(dev.WEIGHTS) != HASH:
        raise ValueError("Development weights changed")
    record = json.loads(dev.WEIGHTS.read_text())
    beta = np.asarray(record.pop("beta"))
    if (
        record != dev.metadata()
        or beta.shape != (2, 3, 12, 2)
        or not np.isfinite(beta).all()
    ):
        raise ValueError("Invalid development panel or weights")
    return beta


def choose(d, a, C, beta):
    x = dev.design(d, a, C)
    if beta.shape != (3, 12, 2) or not np.isfinite(beta).all():
        raise ValueError("Invalid readout")
    y = np.einsum("...f,pfh->p...h", x, beta)
    cutoff = np.maximum(0, y.max(-1)) - dev.EPS
    return np.where(y[..., 1] >= cutoff, 2, y[..., 0] >= cutoff).astype(np.int8)


def decide(route, state, C, signals, beta):
    s, c = dev.paths(route, state, C)
    j = np.arange(128)
    modes = []
    clean = []
    for (d, a), b in zip(signals, beta, strict=True):
        modes.append(choose(d[s, j], a[s, j], c, b))
        clean.append(choose(d[0], a[0], np.ones(128), b))
    return {
        "mode": np.concatenate(
            [np.stack(modes, 1), np.stack([dev.use.modes(c)] * 2)[None]]
        ),
        "clean": np.stack(clean, 1),
        "confidence": C,
        "beta": beta,
    }


def report():
    data = io.load(src.DEST, PINS[7225])
    f = io.load(g.DEST, PINS[7231])
    estimate = io.load(dev.cal.DEST, PINS[7159])["estimate"][1]
    state = f["stopState"][..., 1, :]
    C = dev.use.decide(f["q"], estimate, f["matches"], f["calls"][..., 1, :], state)[
        "confidence"
    ]
    signals = [
        dev.signals(data, io.load(src.file(n, name), PINS[n])["hidden"])
        for n, name in enumerate(src.MODELS, 7226)
    ]
    return {
        "run": 7234,
        "registration": REG,
        "sources": [PINS[n] for n in (7159, 7225, 7226, 7227, 7231)],
        "weights": HASH,
        "training": TRAIN,
        "policies": POLICIES,
        "layout": "Modes 0 off, 1 relation, 2 fused. Path axes are calibration count, receipt, first input, first error, second error. Clean uses correct labels with confidence one. Every action uses both displays and excludes final logits.",
    }, decide(data["index"][:, :2], state, C, signals, coefficients())


if __name__ == "__main__":
    io.save(DEST, *report())
