"""R8170. Lock downstream model actions, ablations and explicit alternatives."""

import numpy as np
import rtm_repair_memofollow_data as p
from rtm_repair_memofollow_direct import NAMES, direct
from rtm_repair_memofollow_features import basis, coefficients

io, PINS = p.io, p.PINS
DEST = p.file(8170, "policy")
ARMS = (*p.ARMS, "common", *NAMES)


def validate(v, x):
    eq = np.testing.assert_array_equal
    eq(x["bits"], v["bits"])
    if x["emb"].ndim != 2 or x["emb"].shape[0] != 256:
        raise ValueError("Incomplete representations")
    for name, shape in {
        "trace": (3, 128, 2),
        "trainSeconds": (3,),
        "testSeconds": (8,),
        "generalMax": (120,),
        "initial": (3, 64),
        "logits": (128, 8, 8, 2),
        "ids": (2,),
        "x": (256, 8, 9),
    }.items():
        if x[name].shape != shape or not np.isfinite(x[name]).all():
            raise ValueError(name)
    if (
        x["ids"][0] == x["ids"][1]
        or min(x["trainSeconds"]) < 0
        or min(x["testSeconds"]) < 0
    ):
        raise ValueError("Invalid symbols or time")
    eq(x["initial"], np.repeat(x["initial"][:1], 3, axis=0))
    for k in ("trainTokens", "testTokens"):
        if len(x[k]) != 1024 or x[k].ndim != 2:
            raise ValueError("Incomplete cases")
    eq(
        x["positions"],
        np.arange(x["testTokens"].shape[1] - 5, x["testTokens"].shape[1] - 1),
    )
    c = coefficients(x["emb"], v["bits"], v["train"])
    np.testing.assert_allclose(x["coeff"], c, rtol=0, atol=1e-11)
    eq(x["x"][..., :5], v["bits"] * 2 - 1)
    eq(
        x["x"][..., 5:],
        np.broadcast_to(x["coeff"][:, None], (256, 8, 4)).astype(np.float32),
    )
    return c


def decide(v, x):
    coeff = validate(v, x)
    rule = basis(v["bits"])[128:]
    margins = direct(x["emb"], v["bits"], v["train"])
    shared = (coeff[128:, None] * rule).sum(-1)
    shared[abs(shared) <= 1e-12] = 0.0
    np.testing.assert_allclose(
        shared, margins[..., NAMES.index("centerRidge01")], rtol=0, atol=1e-11
    )
    logits = x["logits"]
    all_margin = np.concatenate(
        (logits[..., 1].astype(float) - logits[..., 0], shared[..., None], margins), -1
    )
    return {
        "actions": (all_margin > 0).astype(np.int64),
        "margins": all_margin,
        "restored": np.array_equal(logits[:, :, 0], logits[:, :, 7]),
        "general": np.count_nonzero(x["generalMax"]) == 0,
    }


def report():
    d = p.public(io.load(p.DEST, PINS[8167]))
    values = [
        decide(d, io.load(p.file(n, name), PINS[n]))
        for n, name in enumerate(p.MODELS, 8168)
    ]
    return {
        "run": 8170,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8167, 8168, 8169)],
        "arms": ARMS,
        "layout": "No condition IDs, evaluation targets or families supplied to the decoder. Direct common and centered ridge are two calculations of the same score. Ties choose zero.",
    }, {k: np.stack([v[k] for v in values]) for k in values[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
