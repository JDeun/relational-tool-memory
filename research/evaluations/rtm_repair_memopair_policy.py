"""R8275. Audit both immutable captures and lock decisions before opening the responses."""

import numpy as np
import rtm_repair_memopair_data as p
from rtm_repair_memodiscount_stale import altered
from rtm_repair_memodispute_policy import fingerprint
from rtm_repair_memopair_direct import NAMES, direct
from rtm_repair_memopair_replay import replay
from rtm_repair_memopair_support import simulate, table
from rtm_repair_memosplit_features import replay as old_replay

io, PINS = p.io, p.PINS
DEST = p.file(8275, "policy")
READERS = (*p.ARMS[:9], "sameRule", *NAMES, "wrong")


def priority(sim, mask):
    pair = np.sort(sim, axis=1)[:, -2:]
    return (mask.sum(-1) > 1) & (16 * (pair[:, 1] - pair[:, 0]) >= 1)


def decode(d, x, prior):
    from rtm_repair_memopair_audit import audit

    eq = np.testing.assert_array_equal

    def check(a, b):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)

    audit(x, prior)
    for key in ("ids", "keep", "layer"):
        eq(x[key], prior[key])
    eq(
        x["fingerprints"],
        np.stack([fingerprint(prior, k) for k in ("slot", "external")]),
    )
    eq(x["x"][:128], prior["x"][:128])
    eq(x["x"][..., :5], 2 * d["bits"] - 1)
    eq(x["positions"], np.arange(x["tokens"].shape[1] - 5, x["tokens"].shape[1] - 1))
    if len(x["tokens"]) != 1024 or x["ids"][0] == x["ids"][1]:
        raise ValueError("Token mismatch")
    paths = [s + str(b) for b in range(2) for s in (*p.ARMS[:7], "past")]
    paths += [
        "skip0",
        "off0",
        "restore0",
        "restore1",
        "clean0",
        "clean1",
        "cleanSkip0",
        "flipped0",
        "flipped1",
        "flippedSkip0",
    ]
    eq(x["paths"], paths)
    if x["timing"].shape != (len(paths),) or not (x["timing"] > 0).all():
        raise ValueError("Missing timing")
    args = x["emb"], d["bits"], d["train"]
    for k, v in old_replay(*args, d["trainGroup"]).items():
        check(x[k], v)
    idx, peak = altered(*args)
    eq(idx, x["staleIndex"])
    check(peak, x["stalePeak"])
    sim, observed = simulate(
        x["archive"], x["emb"][128:], d["archiveTruth"], d["damage"]
    )
    check(x["sim"], sim)
    eq(x["observed"], observed)
    evidence = replay(x["sim"], observed)
    for k, v in evidence.items():
        check(x["partial" + k], v)
    choice = evidence["choice"]
    past = evidence["pastChoice"]
    ctrl = direct(x["sim"], observed, choice, past, x["states"])
    raw = x["logits"].reshape(128, 8, 2, len(p.ARMS), 2).swapaxes(1, 2)
    a = raw[..., 1] > raw[..., 0]
    score = x["scores"].reshape(128, 8, 2, len(p.ARMS), 8).swapaxes(1, 2)
    rule = score[..., 0, :].argmax(-1)
    top = table()[rule, x["states"][:, None]] > 0
    current = np.concatenate(
        (a[..., :9], top[..., None], ctrl[..., 0, :], a[:, ::-1, :, :1]), -1
    )
    return {
        "actions": current,
        "past": np.concatenate((a[..., 9:10], ctrl[..., 1, :]), -1),
        "choice": choice,
        "pastChoice": past,
        "states": x["states"],
        "index": x["sim"].argmax(1),
        "tie": evidence["mask"].sum(-1),
        "audit": priority(x["sim"], evidence["mask"]),
        "restored": np.array_equal(raw[..., 0, :], raw[..., 10, :]),
        "general": not x["generalMax"].any(),
        "top": x["top"],
        "kl": x["kl"],
        "repChoice": x["choice"][128:],
    }


def report():
    d = io.load(p.DEST, PINS[8272])
    values = [
        decode(
            d,
            io.load(p.file(n, name), PINS[n]),
            io.load(p.last.previous.file(n - 33, name), PINS[n - 33]),
        )
        for n, name in enumerate(p.MODELS, 8273)
    ]
    return {
        "run": 8275,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8240, 8241, 8272, 8273, 8274)],
        "readers": READERS,
        "layout": "Current and historical answers indexed separately. Each receives only its own bit. Both branches frozen.",
    }, {k: np.stack([v[k] for v in values]) for k in values[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
