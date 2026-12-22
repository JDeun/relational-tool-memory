"""R8257. Check the unchanged query graph and bind response-contingent decisions."""

import numpy as np
import rtm_repair_memodiscount_data as p
from rtm_repair_memodiscount_audit import audit
from rtm_repair_memodiscount_stale import altered
from rtm_repair_memodispute_policy import NAMES, beliefs, direct, fingerprint
from rtm_repair_memofollow_features import basis
from rtm_repair_memosplit_features import evidence

io, PINS = p.io, p.PINS
DEST = p.file(8257, "policy")
ARMS = (*p.ARMS[:9], *NAMES)


def decode(v, x, prior):
    eq = np.testing.assert_array_equal
    audit(x, prior)
    for k in ("layer", "ids", "keep"):
        eq(x[k], prior[k])
    eq(
        x["fingerprints"],
        np.stack([fingerprint(prior, k) for k in ("slot", "external")]),
    )
    eq(x["positions"], np.arange(x["tokens"].shape[1] - 5, x["tokens"].shape[1] - 1))
    if len(x["tokens"]) != 1024 or x["ids"][0] == x["ids"][1]:
        raise ValueError("Invalid tokens")
    paths = [a + str(b) for b in (0, 1) for a in (*p.ARMS[:5], "noHistory", "strict")]
    paths += ["noCheck0", "off0"]
    paths += [a + str(b) for b in (0, 1) for a in ("stale", "staleZero", "staleStrict")]
    paths += ["staleSkip0", "restore0", "restore1"]
    eq(x["paths"], paths)
    if x["timing"].shape != (25,) or not (x["timing"] > 0).all():
        raise ValueError("Missing timings")
    args = x["emb"], v["bits"], v["train"]
    for k, a in evidence(*args, v["trainGroup"]).items():
        np.testing.assert_allclose(a, x[k], atol=1e-11, rtol=0)
    index, peak = altered(*args)
    eq(index, x["staleIndex"])
    np.testing.assert_allclose(peak, x["stalePeak"], atol=1e-11, rtol=0)
    eq(x["x"][:128], prior["x"][:128])
    eq(x["x"][..., :5], 2 * v["bits"] - 1)
    extra = np.column_stack(
        (x["peak"].reshape(256, 8), x["probe"], np.r_[x["reply"], np.zeros(128)])
    )
    eq(
        x["x"][..., 5:],
        np.broadcast_to(extra[:, None], (256, 8, 13)).astype(np.float32),
    )
    frozen = beliefs(*args)
    eq(frozen["choice"], x["choice"][128:])
    eq(frozen["states"], x["states"])
    logits = x["logits"].reshape(128, 8, 2, 14, 2).swapaxes(1, 2)
    scores = x["scores"].reshape(128, 8, 2, 14, 8).swapaxes(1, 2)
    control = direct(*args, frozen["choice"], frozen["coeff"])
    raw = logits[..., 1].astype(float) - logits[..., 0]
    margins = np.concatenate((raw[..., :9], control), axis=-1)
    signs = (basis(v["bits"])[128:, ..., None] * np.array([-1, 1])).reshape(128, 8, 8)
    top = np.take_along_axis(signs[:, None], scores.argmax(-1), axis=-1) > 0
    return {
        "margins": margins,
        "actions": margins > 0,
        "extra": raw[..., 9:] > 0,
        "topRule": top,
        "choice": frozen["choice"],
        "states": x["states"],
        "scores": scores,
        "restored": np.array_equal(logits[..., 0, :], logits[..., 5, :]),
        "general": not x["generalMax"].any(),
        "top": x["top"],
        "kl": x["kl"],
    }


def report():
    d = io.load(p.DEST, PINS[8254])
    rows = [
        decode(
            d,
            io.load(p.file(n, name), PINS[n]),
            io.load(p.previous.file(n - 15, name), PINS[n - 15]),
        )
        for n, name in enumerate(p.MODELS, 8255)
    ]
    return {
        "run": 8257,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8240, 8241, 8254, 8255, 8256)],
        "arms": ARMS,
        "extra": p.ARMS[9:],
        "layout": "Public predictions for each reply. topRule uses the best candidate per row, including both strict pathways. No tool replies.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
