"""R6316. Assign a fifth inspection without seeing uninspected outcomes."""

import numpy as np
import rtm_repair_offset_policy as old

io = old.io
PINS = old.PINS
REG = "bc589eb36c2496b35bf8b13e6902f8886246b3f4"
RULES = (
    "random",
    "uncertain",
    "unchanged",
    "conflict",
    "reply",
    "directRaw",
    "directBias",
    "directHalf",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-fifth-{label}.json"


DEST = file(6316, "policy")


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x).clip(-50, 50)))


def risk(p):
    """P(remaining setting changed | inspected setting unchanged or changed)."""
    p = np.asarray(p)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid confidence")
    a = 0.125 + 0.375 * p
    return np.stack([(0.5625 - a) / (1 - a), 0.0625 / a], axis=-1)


def priorities(p, direct, conflict):
    if (
        direct.shape != (3, *p.shape)
        or len(p.shape) != 3
        or conflict.shape != (p.shape[1],)
    ):
        raise ValueError("Unaligned priorities")
    values = risk(p)
    return np.stack(
        np.broadcast_arrays(
            0.0,
            -p[..., None],
            np.array([1.0, 0.0]),
            conflict[None, :, None, None],
            values,
            *risk(direct),
        )
    )


def report():
    a = io.load(old.data.DEST, PINS[6304])
    x = io.load(old.DEST, PINS[6309])
    b = io.load(old.scope.previous.train.DEST, PINS[6274])
    score = x["scores"].astype(float)
    scale = np.sqrt((score**2).mean(axis=(-3, -2, -1))).clip(1e-9)
    scale[:, :, [0, 2, 3, 8, 9]] = 1.0
    confidence = sigmoid(np.abs(score) / scale[..., None, None, None])
    trust = b["probability"][:, 0]
    weight = np.stack([trust, 1 - trust], axis=-1)
    external = []
    sizes = []
    for i, name in enumerate(old.NAMES):
        _, u = old.models(i, name)
        group = []
        norms = []
        for factor in (0.0, 1.0, 0.5):

            def difference(key, u=u, factor=factor):
                return u[key][:, :, 0] - factor * u[key][:, :, 1]

            norm = np.sqrt((difference("devFeatures") ** 2).mean(0)).clip(1e-9)
            logits = difference("features")[:, None, :] * u["link"] / norm
            # P(operation 0 is at higher risk) after mixing the two channels.
            value = np.einsum("nlc,shc->snlh", sigmoid(logits), weight)
            group.append(value)
            norms.append(norm)
        external.append(np.stack(group, axis=1))
        sizes.append(norms)
    return {
        "run": 6316,
        "registration": REG,
        "rules": RULES,
        "arms": old.ARMS,
        "sources": [PINS[k] for k in (6274, 6304, 6307, 6308, 6309)],
        "layout": "Confidence by model, seed, first method, report, linkage, history. Direct probability of operation zero by model, seed, subtraction (none, all, half), report, linkage, history. Scale for prior, off and arithmetic rules uses the unlabeled grid.",
    }, {
        "confidence": confidence,
        "direct": np.stack(external),
        "scale": scale,
        "norms": np.array(sizes),
        "choice": x["choice"],
        "conflict": a["cases"][:, 0] != a["cases"][:, 1],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
