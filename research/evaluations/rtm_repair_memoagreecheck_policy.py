"""R8206. Freeze compatible retrieval and the previous soft response rule."""

import numpy as np
import rtm_repair_memoagreecheck_data as p
from rtm_repair_memoagreecheck_features import pick
from rtm_repair_memodispute_policy import NAMES, beliefs, direct, fingerprint

io, PINS = p.io, p.PINS
DEST = p.file(8206, "policy")
ARMS = (*p.ARMS, *NAMES)


def decode(v, x, prior):
    eq = np.testing.assert_array_equal
    for k in ("ids", "layer"):
        eq(x[k], prior[k])
    eq(x["fingerprints"], np.stack([fingerprint(prior, k) for k in p.ARMS[:3]]))
    eq(x["positions"], np.arange(x["tokens"].shape[1] - 5, x["tokens"].shape[1] - 1))
    eq(
        x["paths"],
        [
            "mean0",
            "nearest",
            "off",
            *[a + str(b) for a in p.ARMS[:6] for b in (0, 1)],
            "mean1",
        ],
    )
    if len(x["tokens"]) != 1024 or x["ids"][0] == x["ids"][1]:
        raise ValueError("Prompt mismatch")
    for k, s in {
        "timing": (16,),
        "logits": (1024, 2, 9, 2),
        "generalMax": (120,),
    }.items():
        if x[k].shape != s or not np.isfinite(x[k]).all():
            raise ValueError(k)
    args = x["emb"], v["bits"], v["train"]
    for k, y in beliefs(*args).items():
        np.testing.assert_allclose(x[k], y, rtol=0, atol=1e-11)
    logits = x["logits"].reshape(128, 8, 2, 9, 2).swapaxes(1, 2)
    eq(logits[:, 0, :, 7:], logits[:, 1, :, 7:])
    index, chosen = pick(*args, x["choice"])
    eq(index, x["index"])
    eq(chosen, x["chosen"])
    extra = direct(*args, x["choice"], x["coeff"])
    margin = np.concatenate(
        (np.diff(logits.astype(float), axis=-1)[..., 0], extra), axis=-1
    )
    return {
        "actions": margin > 0,
        "margins": margin,
        "choice": x["choice"],
        "states": x["states"],
        "restored": np.array_equal(logits[..., 0, :], logits[..., 5, :]),
        "general": not x["generalMax"].any(),
    }


def report():
    v = io.load(p.DEST, PINS[8203])
    pairs = [
        decode(
            v,
            io.load(p.file(n, name), PINS[n]),
            io.load(p.old.file(n - 21, name), PINS[n - 21]),
        )
        for n, name in enumerate(p.MODELS, 8204)
    ]
    return {
        "run": 8206,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8183, 8184, 8203, 8204, 8205)],
        "arms": ARMS,
        "layout": "Model, wording, possible reply, original state order, reader. Choice is in canonical order. No target or observed reply.",
    }, {k: np.stack([v[k] for v in pairs]) for k in pairs[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
