"""R6519. Lock the factorial write choices, direct controls and one-read baselines."""

import json

import numpy as np
import rtm_repair_equivariant_sample as sample
import rtm_repair_routing_policy as routed

io = sample.io
PINS = sample.PINS
data = sample.data
prior = routed.prior
MODELS = prior.MODELS
VERSIONS = ("joint", "base", "mask", "penalty")
INTERNAL = (0, 2, 3, 4)
LEARNED = tuple(label + "-" + head for label in VERSIONS for head in ("linear", "tanh"))
DIRECT = ("noFocus", *LEARNED, *prior.HEADS[6:26], *routed.GATES)
FIXED = tuple(label + "-" + head for label in VERSIONS for head in prior.HEADS[26:])
HEADS = ("joint", "off", "base", "mask", "penalty", *DIRECT, *FIXED)
EXT = slice(5, 5 + len(DIRECT))
MATCH = slice(EXT.stop, len(HEADS))
DEST = data.file(6519, "policy")


def heads(u, text, xy):
    if prior.DIRECT[8] != "centered-sum":
        raise ValueError("Feature mismatch")
    live = [u[label + "_margin"][:, :, 0] for label in VERSIONS]
    cases = live[0].shape
    cold = np.broadcast_to(u["base"][None, :, None], cases)
    core = np.stack([live[0], cold, *live[1:]], 1)
    trained = np.concatenate([u[label + "_external"] for label in VERSIONS], axis=1)
    fixed = np.concatenate(
        [
            x
            for label in VERSIONS
            for x in prior.read(u[label + "_pure"].swapaxes(1, 2), xy)
        ],
        axis=1,
    )
    probs = routed.probabilities(u["gate"], text[8])
    focus = prior.combine(probs, xy)
    plain = np.concatenate([*prior.read(text, xy), focus])
    neutral = np.broadcast_to(0.5 * (xy[:, 0] - xy[:, 1]), (1, *cases[1:]))

    def repeat(x):
        return np.broadcast_to(x, (cases[0], *x.shape))

    pieces = [core, repeat(neutral), trained, repeat(plain), fixed]
    if not all(np.isfinite(v).all() for v in pieces):
        raise ValueError("Nonfinite choice")
    choice = np.concatenate([np.sign(v).astype(np.int8) for v in pieces], 1)
    if choice.shape != (2, len(HEADS), 48, 4096):
        raise ValueError("Expected all four sign variants")
    np.testing.assert_array_equal(
        choice[:, HEADS.index("routeHalf")], repeat(np.sign(focus[2]))
    )
    return choice, probs


def report():
    a = io.load(data.DEST, PINS[6513])
    z = io.load(sample.DEST, PINS[6516])
    v = io.load(sample.source.previous.score.channel.DEST, PINS[6412])
    previous = io.load(prior.DEST, PINS[6451])
    xy = v["part"][z["eval"].reshape(-1, 2)].sum(-1)
    rows = []
    for j, name in enumerate(MODELS):
        path = data.file(6517 + j, "apply-" + name)
        meta = json.loads(path.read_text())
        if set(meta["details"]) != set(VERSIONS) or any(
            tuple(c["seed"] for c in meta["details"][key]) != sample.SEEDS
            for key in VERSIONS
        ):
            raise ValueError("Seed or arm mismatch")
        u = io.load(path, PINS[6517 + j])
        n = io.load(data.prior_data.file(6431 + j, "apply-" + name), PINS[6431 + j])
        text = prior.readers(u, n, a["family"], previous["coef"][j])
        choice, q = heads(u, text, xy)
        rows.append({"choice": choice, "prob": q, "text": text, "gate": u["gate"]})
    return {
        "run": 6519,
        "registration": data.REG,
        "sources": [PINS[k] for k in (6412, 6431, 6432, 6451, 6513, 6516, 6517, 6518)],
        "models": MODELS,
        "heads": HEADS,
        "routes": routed.GATES,
        "layout": "Signs by model, seed, reader, ticket and evaluation pair. Four internal variants and no write, direct then single fixed read comparators.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
