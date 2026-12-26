"""R6477. Lock interpolation, direct calibration and pooled controls."""

import numpy as np
import rtm_repair_routing_policy as prior
import rtm_repair_temper_scale as scale

probe = scale.probe
io = scale.io
PINS = scale.PINS
DEST = scale.file(6477, "policy")
HEADS = (
    "conflict",
    "agreement",
    "always",
    "direct",
    "centered",
    "scaledCentered",
    "twoPure",
    "oldTwoPure",
)


def anchor(capture, coef):
    # R6463/64 store twelve rows per neutral question, family then order.
    d = {}
    for k in probe.FIELDS:
        if len(capture[k]) != 312:
            raise ValueError("Expected R6463/64 layout")
        a = capture[k][240:252]
        b = capture[k][252:264]
        d[k] = np.concatenate(
            [np.tile(a, (8, 1)), np.zeros_like(capture[k][:48]), np.tile(b, (8, 1))]
        )
    values = probe.predict(probe.design(d, False), coef).reshape(8, 6)
    np.testing.assert_allclose(values, values[:1].repeat(8, axis=0), atol=1e-12, rtol=0)
    return values[0]


def decide(u, xy, alpha, neutral):
    post = u["margin"][:, :, 0]
    blank = u["margin"][:, :, 1]
    interp = alpha * post + (1 - alpha) * blank
    agree = xy[:, 0] * xy[:, 1] < 0
    inner = np.stack(
        [np.where(agree, post, interp), np.where(agree, interp, post), interp], 1
    )
    raw = u["gate"].clip(-3, 3)
    centered = raw - neutral.clip(-3, 3)
    trace = np.stack([alpha * raw, centered, alpha * centered])
    external = prior.prior.combine(0.5 + 0.5 * trace.clip(-1, 1), xy)
    fixed = np.stack([u[k].mean(-1) for k in ("pure", "old_pure")], 1)
    pooled = prior.prior.read(fixed, xy)[1]
    all_scores = np.concatenate(
        [inner, np.broadcast_to(external, (len(inner), *external.shape)), pooled], 1
    )
    if not np.isfinite(all_scores).all():
        raise ArithmeticError("Nonfinite interpolation")
    return np.sign(all_scores).astype(np.int8)


def report():
    data = io.load(prior.data.DEST, PINS[6462])
    z = io.load(prior.sample.DEST, PINS[6466])
    v = io.load(prior.sample.source.previous.score.channel.DEST, PINS[6412])
    w = io.load(probe.DEST, PINS[6465])
    t = io.load(scale.DEST, PINS[6476])
    xy = v["part"][z["eval"].reshape(-1, 2)].sum(-1)
    choices = []
    centers = []
    for j, name in enumerate(prior.MODELS):
        packet = io.load(prior.data.file(6463 + j, name), PINS[6463 + j])
        u = io.load(prior.data.file(6467 + j, "apply-" + name), PINS[6467 + j])
        neutral = anchor(packet, w["coef_" + name])
        centers.append(neutral)
        choices.append(decide(u, xy, t["alpha"][j], neutral[data["family"]]))
    return {
        "run": 6477,
        "registration": scale.REG,
        "sources": [
            PINS[k] for k in (6412, 6462, 6463, 6464, 6465, 6466, 6467, 6468, 6476)
        ],
        "heads": HEADS,
        "layout": "Frozen signs by model, seed, variant, ticket, draw. Interpolation operates on margins. Neutral centering subtracts the two clipped probe estimates.",
    }, {"choice": np.stack(choices), "center": np.stack(centers)}


if __name__ == "__main__":
    io.save(DEST, *report())
