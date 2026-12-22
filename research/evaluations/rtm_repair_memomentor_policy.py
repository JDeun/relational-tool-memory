"""R8233. Bind unscreened inputs and both response branches before the first query."""

import numpy as np
import rtm_repair_memomentor_data as p
from rtm_repair_memodispute_policy import NAMES, beliefs, direct, fingerprint
from rtm_repair_memosplit_features import evidence
from rtm_repair_memotutor_features import inputs as labels

io, PINS = p.io, p.PINS
DEST = p.file(8233, "policy")
ARMS = (*p.ARMS, *NAMES)


def decode(v, x, previous, *, single=False):
    eq = np.testing.assert_array_equal
    eq(x["positions"], np.arange(x["tokens"].shape[1] - 5, x["tokens"].shape[1] - 1))
    paths = [
        a + str(b)
        for b in (0, 1)
        for a in p.ARMS[:5] + ("noHistory",)
        if not (single and a == "prior")
    ]
    paths += ["restore0", "restore1", "noCheck0"]
    if single:
        eq(x["tokens"], previous["tokens"])
        eq(x["x"], previous["x"])
        eq(x["logits"][:, :, 1], previous["logits"][:, :, 0])
        eq(x["logits"][:, :, 8], previous["logits"][:, :, 8])
        eq(x["scores"][:, :, 1], previous["scores"][:, :, 0])
    else:
        paths.append("off0")
    eq(x["paths"], paths)
    if (
        len(x["tokens"]) != 1024
        or len(x["trainTokens"]) != 1024
        or x["ids"][0] == x["ids"][1]
    ):
        raise ValueError("Bad prompt or label tokens")
    for k, shape in {
        "trace": (2, 128, 5),
        "initial": (2, 64),
        "scores": (1024, 2, 8, 8),
        "logits": (1024, 2, 9, 2),
        "timing": (len(paths),),
        "trainSeconds": (2,),
        "generalMax": (120,),
        "top": (120, 2),
        "kl": (120,),
        "x": (256, 8, 18),
    }.items():
        if x[k].shape != shape or not np.isfinite(x[k]).all():
            raise ValueError(k)
    for i, name in enumerate(("slot", "external")):
        eq(x["initial"][i], x["initial"][0])
        eq(x[name + "_sharp"], x["trace"][i, -1, 3])
        eq(x[name + "_trust"], x["trace"][i, -1, 4])
    eq(x["initial"][0], previous["initial"][0])
    eq(x["priorHash"], fingerprint(previous, "slot"))
    for k in ("layer", "ids", "trainTokens", "keep"):
        eq(x[k], previous[k])
    eq(x["x"][:128], previous["x"][:128])
    eq(x["trainLabel"], labels(v, x)["label"])
    scores = x["scores"].reshape(128, 8, 2, 8, 8).swapaxes(1, 2)
    eq(scores[:, 0, :, 7], scores[:, 1, :, 7])
    eq(scores[..., 0, :], scores[..., 5, :])
    eq(scores[..., 0, :], scores[..., 3, :])
    # On changing a reply, only the signed agreement term in the reader changes.
    match = x["probe"][128:, :, None] * np.array([-1.0, 1.0])
    for a, t in [
        (0, x["slot_trust"]),
        (1, previous["slot_trust"]),
        (2, x["external_trust"]),
    ]:
        change = 12 * float(t) * match.reshape(128, 1, 8)
        np.testing.assert_allclose(
            scores[:, 1, :, a] - scores[:, 0, :, a],
            np.broadcast_to(change, (128, 8, 8)),
            atol=3e-5,
            rtol=0,
        )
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
        "scores": scores,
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
    v = io.load(p.DEST, PINS[8230])
    rows = [
        decode(
            v,
            io.load(p.file(n, name), PINS[n]),
            io.load(p.previous.file(n - 15, name), PINS[n - 15]),
        )
        for n, name in enumerate(p.MODELS, 8231)
    ]
    return {
        "run": 8233,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8216, 8217, 8230, 8231, 8232)],
        "arms": ARMS,
        "layout": "Model, wording, possible diagnostic reply, original state, reader. Candidate scores for the first eight paths. No test rule or observed response.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
