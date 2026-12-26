"""R6433. Lock both priority decisions and neutral-centered alternatives."""

import json

import numpy as np
import rtm_repair_priority_data as data
import rtm_repair_reweight_policy as prior

io = data.io
PINS = data.PINS
DEST = data.file(6433, "policy")
HEADS = prior.HEADS[:11]
METHODS = ("priority", "centered")
MODELS = prior.MODELS


def calibrated(active, anchor, u, v, family):
    post = u["margin"] - u["neutral"][:, family]
    raw = u["base"] - u["neutralBase"][family]
    text = active["text"] - anchor["text"]
    ext = active["external"] - anchor["external"]
    direction = v["part"].sum(-1)
    direction[abs(direction) < 1e-14] = 0
    outside = text[..., None] * direction
    pure = np.take(post, v["pure"], axis=-1).swapaxes(-1, -2)
    heads = np.concatenate(
        [
            post[:, None],
            np.broadcast_to(raw[None, None, :, None], (2, 1, *post.shape[1:])),
            np.stack([outside, outside]),
            ext,
            pure[..., None] * direction,
        ],
        1,
    )
    if not np.isfinite(heads).all():
        raise ArithmeticError("Nonfinite centered result")
    return np.sign(heads).astype(np.int8), text


def report():
    v = io.load(prior.channel.DEST, PINS[6412])
    a = io.load(data.prior.base.DEST, PINS[6394])
    family = io.load(data.DEST, PINS[6428])["family"]
    choices = []
    texts = []
    for j, name in enumerate(MODELS):
        t = io.load(
            prior.prior.separate.policy.prior.file(6369 + j, "apply-" + name),
            PINS[6369 + j],
        )
        train = io.load(data.prior.base.file(6398 + j, "apply-" + name), PINS[6398 + j])
        path = data.file(6431 + j, "apply-" + name)
        u = io.load(path, PINS[6431 + j])
        checks = json.loads(path.read_text())["details"]
        if (
            tuple(c["seed"] for c in checks) != prior.run.trained.SEEDS
            or np.min(u["repair"]) <= 0
        ):
            raise ValueError("Repair or seed")
        if any(
            c["ratio"] > 0.10001
            or c["gap"] > 0.001
            or c["live"][0] != 24
            or c["live"][1] > 0.001
            for c in checks
        ):
            raise ValueError("Replay failed")
        if (
            u["ordinary_flipCount"][:, 1].any()
            or u["ordinary_maxLogit"][:, 1].max() > 0.001
        ):
            raise ValueError("Interference")
        active = prior.decisions(a, u, train, t, v)
        anchor = prior.decisions(
            a,
            {
                "features": u["neutralFeatures"][family],
                "base": u["neutralBase"][family],
                "margin": u["neutral"][:, family],
            },
            train,
            t,
            v,
        )
        centered, x = calibrated(active, anchor, u, v, family)
        choices.append(np.stack([active["choice"][:, : len(HEADS)], centered], axis=1))
        texts.append(np.stack([active["text"], x]))
    return {
        "run": 6433,
        "registration": data.REG,
        "sources": [
            PINS[n] for n in (6369, 6370, 6394, 6398, 6399, 6412, 6428, 6431, 6432)
        ],
        "models": MODELS,
        "heads": HEADS,
        "methods": METHODS,
        "layout": "Precommitted signs by model, seed, method, reader, ticket, channel. Neutral score subtraction is before the sign. Controls use the same task-neutral comparison.",
    }, {"choice": np.stack(choices), "text": np.stack(texts)}


if __name__ == "__main__":
    io.save(DEST, *report())
