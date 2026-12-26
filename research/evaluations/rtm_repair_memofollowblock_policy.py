"""R8185. Freeze all crossed model and direct decisions prior to grading."""

import numpy as np
import rtm_repair_memofollowblock_data as p
from rtm_repair_memofollow_direct import NAMES, direct
from rtm_repair_memofollow_features import basis
from rtm_repair_memofollow_features import coefficients as original
from rtm_repair_memofollowblock_features import coefficients

io, PINS = p.io, p.PINS
DEST = p.file(8185, "policy")
ARMS = (*p.ARMS, "transfer", *NAMES)


def decide(v, x, prior):
    eq = np.testing.assert_array_equal
    eq(x["initial"], prior["initial"])
    eq(x["trainTokens"], prior["trainTokens"])
    eq(x["bits"], v["bits"])
    eq(x["bits"], prior["bits"])
    eq(x["layer"], prior["layer"])
    eq(x["ids"], prior["ids"])
    eq(
        x["positions"],
        np.arange(x["testTokens"].shape[1] - 5, x["testTokens"].shape[1] - 1),
    )
    if len(x["testTokens"]) != 1024 or x["ids"][0] == x["ids"][1]:
        raise ValueError("Expected prompt grid")
    for k, s in {
        "trace": (3, 128, 2),
        "trainSeconds": (3,),
        "testSeconds": (11,),
        "generalMax": (120,),
        "logits": (128, 8, 11, 2),
        "x": (256, 8, 9),
    }.items():
        if x[k].shape != s or not np.isfinite(x[k]).all():
            raise ValueError(k)
    args = x["emb"], v["bits"], v["train"]
    coeff, nn = coefficients(*args, v["trainGroup"])
    eq(x["nearest"], nn)
    eq(x["coeff"], coeff)
    eq(x["x"][..., :5], 2 * v["bits"] - 1)
    eq(x["x"][..., 5:], np.broadcast_to(coeff[:, None], (256, 8, 4)).astype(np.float32))
    ridge = original(*args)
    np.testing.assert_allclose(x["ridge"], ridge, rtol=0, atol=1e-11)
    patterns = basis(v["bits"])[128:]
    shared = (coeff[128:, None] * patterns).sum(-1)
    margins = direct(*args)
    np.testing.assert_allclose(
        (ridge[128:, None] * patterns).sum(-1),
        margins[..., NAMES.index("centerRidge01")],
        rtol=0,
        atol=1e-11,
    )
    logits = x["logits"]
    all_margin = np.concatenate(
        [logits[..., 1].astype(float) - logits[..., 0], shared[..., None], margins],
        axis=-1,
    )
    return {
        "actions": (all_margin > 0).astype(np.int64),
        "margins": all_margin,
        "restored": np.array_equal(logits[:, :, 0], logits[:, :, 7]),
        "general": np.count_nonzero(x["generalMax"]) == 0,
    }


def report():
    v = p.public(io.load(p.DEST, PINS[8182]))
    pairs = [
        decide(
            v,
            io.load(p.file(n, name), PINS[n]),
            io.load(p.old.file(n - 15, name), PINS[n - 15]),
        )
        for n, name in enumerate(p.MODELS, 8183)
    ]
    return {
        "run": 8185,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8168, 8169, 8182, 8183, 8184)],
        "arms": ARMS,
        "layout": "All model and direct actions. Original ridge appears as centerRidge01. The nearest-profile decision is separately checked against explicit retrieval.",
    }, {k: np.stack([v[k] for v in pairs]) for k in pairs[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
