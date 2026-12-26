"""R8194. Lock all alternatives before submitting the first request."""

import hashlib

import numpy as np
import rtm_repair_memodispute_data as p
from rtm_repair_memodispute_direct import NAMES, direct
from rtm_repair_memodispute_features import beliefs

io, PINS = p.io, p.PINS
DEST = p.file(8194, "policy")
ARMS = (*p.ARMS, *NAMES)


def fingerprint(source, key):
    h = hashlib.sha256()
    prefix = key + "_"
    for name, weights in sorted(source.items()):
        if name.startswith(prefix):
            h.update(
                repr((name[len(prefix) :], weights.shape, weights.dtype.str)).encode()
            )
            h.update(weights.tobytes())
    return np.frombuffer(h.hexdigest().encode("ascii"), np.uint8)


def decode(v, x, prior):
    eq = np.testing.assert_array_equal
    for k in ("ids", "layer"):
        eq(x[k], prior[k])
    eq(x["fingerprints"], np.stack([fingerprint(prior, k) for k in p.ARMS[:3]]))
    eq(x["positions"], np.arange(x["tokens"].shape[1] - 5, x["tokens"].shape[1] - 1))
    eq(
        x["paths"],
        ["prior", "nearest", "off", *[a + str(b) for a in p.ARMS[:6] for b in (0, 1)]],
    )
    if len(x["tokens"]) != 1024 or x["ids"][0] == x["ids"][1]:
        raise ValueError("Prompt mismatch")
    for k, s in {
        "timing": (15,),
        "logits": (1024, 2, 9, 2),
        "generalMax": (120,),
    }.items():
        if x[k].shape != s or not np.isfinite(x[k]).all():
            raise ValueError(k)
    args = x["emb"], v["bits"], v["train"]
    for k, y in beliefs(*args).items():
        np.testing.assert_allclose(x[k], y, rtol=0, atol=1e-11)
    logits = x["logits"].reshape(128, 8, 2, 9, 2).swapaxes(1, 2)
    eq(logits[:, 0, :, 6:], logits[:, 1, :, 6:])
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
    v = io.load(p.DEST, PINS[8191])
    pairs = [
        decode(
            v,
            io.load(p.file(n, name), PINS[n]),
            io.load(p.old.file(n - 9, name), PINS[n - 9]),
        )
        for n, name in enumerate(p.MODELS, 8192)
    ]
    return {
        "run": 8194,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8183, 8184, 8191, 8192, 8193)],
        "arms": ARMS,
        "layout": "Model, wording, possible reply, original state order, reader. Choice is in canonical order. No target or observed reply.",
    }, {k: np.stack([v[k] for v in pairs]) for k in pairs[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
