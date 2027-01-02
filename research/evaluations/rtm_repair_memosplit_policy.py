"""R8218. Bind unscreened inputs and both response branches before the first query."""

import numpy as np
import rtm_repair_memosplit_data as p
from rtm_repair_memodispute_policy import NAMES, beliefs, direct
from rtm_repair_memosplit_features import evidence

io, PINS = p.io, p.PINS
DEST = p.file(8218, "policy")
ARMS = (*p.ARMS, *NAMES)


def decode(v, x):
    eq = np.testing.assert_array_equal
    eq(x["positions"], np.arange(x["tokens"].shape[1] - 5, x["tokens"].shape[1] - 1))
    eq(
        x["paths"],
        [
            *(a + str(b) for b in (0, 1) for a in p.ARMS[:5] + ("noHistory",)),
            "restore0",
            "restore1",
            "noCheck0",
            "off0",
        ],
    )
    if (
        len(x["tokens"]) != 1024
        or len(x["trainTokens"]) != 1024
        or x["ids"][0] == x["ids"][1]
    ):
        raise ValueError("Bad prompt or label tokens")
    for k, shape in {
        "trace": (3, 128, 4),
        "initial": (3, 64),
        "logits": (1024, 2, 9, 2),
        "timing": (16,),
        "trainSeconds": (3,),
        "generalMax": (120,),
        "top": (120, 2),
        "kl": (120,),
        "x": (256, 8, 18),
    }.items():
        if x[k].shape != shape or not np.isfinite(x[k]).all():
            raise ValueError(k)
    for i, name in enumerate(p.ARMS[:3]):
        eq(x["initial"][i], x["initial"][0])
        eq(x[name + "_sharp"], x["trace"][i, -1, 2])
        eq(x[name + "_trust"], x["trace"][i, -1, 3])
    args = x["emb"], v["bits"], v["train"]
    features = evidence(*args, v["trainGroup"])
    for k, f in features.items():
        np.testing.assert_allclose(x[k], f, atol=1e-11, rtol=0)
    eq(x["x"][..., :5], 2 * v["bits"] - 1)
    public = np.column_stack(
        (x["peak"].reshape(256, 8), x["probe"], np.r_[x["reply"], np.zeros(128)])
    )
    eq(
        x["x"][..., 5:],
        np.broadcast_to(public[:, None], (256, 8, 13)).astype(np.float32),
    )
    a, b, c, d, q = v["bits"][:128].transpose(2, 0, 1)
    eq(x["keep"], (4 * q + 2 * (a ^ b) + (c ^ d)) != x["choice"][:128, None])
    frozen = beliefs(*args)
    eq(frozen["choice"], x["choice"][128:])
    eq(frozen["states"], x["states"])
    logits = x["logits"].reshape(128, 8, 2, 9, 2).swapaxes(1, 2)
    eq(logits[:, 0, :, 7:], logits[:, 1, :, 7:])
    other = direct(*args, frozen["choice"], frozen["coeff"])
    margins = np.concatenate(
        (np.diff(logits.astype(float), axis=-1)[..., 0], other), axis=-1
    )
    return {
        "actions": margins > 0,
        "margins": margins,
        "choice": frozen["choice"],
        "states": x["states"],
        "restored": np.array_equal(logits[..., 0, :], logits[..., 5, :]),
        "general": not x["generalMax"].any(),
        "top": x["top"],
        "kl": x["kl"],
    }


def report():
    v = io.load(p.DEST, PINS[8215])
    rows = [
        decode(v, io.load(p.file(n, name), PINS[n]))
        for n, name in enumerate(p.MODELS, 8216)
    ]
    return {
        "run": 8218,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8215, 8216, 8217)],
        "arms": ARMS,
        "layout": "Model, wording, possible diagnostic reply, original state, reader. No test rule or observed response.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
