"""R8248. How much conflicting evidence should override the unverified query?"""

import numpy as np
import rtm_repair_memoplaceone_data as p
from rtm_repair_memoauditroute_policy import READERS, before
from rtm_repair_memodispute_features import beliefs
from rtm_repair_memoselectreport_weights import weights

io, PINS = p.io, p.PINS
REG = "6302bedfc1dc86aa7c32931041828c9bb9f1df20"
POLICIES = ("gap", "quarter", "source", "trust", "skip", "sign")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoselectreport-{label}.json"


DEST = file(8248, "policy")


def gap_at_probe(scores, states, choice):
    mask = states == choice[..., None]
    if mask.shape != (2, 128, 8) or not (mask.sum(-1) == 1).all():
        raise ValueError("Expected one diagnostic per request")
    # No reply branch: arm 7 is evaluated with its report term clamped to zero.
    np.testing.assert_array_equal(scores[:, :, 0, :, 7], scores[:, :, 1, :, 7])
    raw = scores[:, :, 0, :, 7][mask].reshape(2, 128, 8).astype(float)
    bit = [choice >= 4, (choice & 2) > 0, (choice & 1) > 0]
    axes = np.stack([*bit, bit[1] == bit[2]], -1)
    positive = (axes[..., None] == np.array([False, True])).reshape(2, 128, 8)
    best1 = np.where(positive, raw, -np.inf).max(-1)
    best0 = np.where(~positive, raw, -np.inf).max(-1)
    return np.abs(best1 - best0)


def branches(d, x, a):
    prior = before(d, dict(emb=x["emb"], **beliefs(x["emb"], d["bits"], d["train"])))
    blank = np.concatenate((a[:, 0, :, 7:9], prior), axis=2)
    reported = np.concatenate((a[..., :1], a[..., 8:]), axis=-1)
    return np.concatenate([blank[:, None], reported], axis=1)


def report():
    d = io.load(p.DEST, PINS[8239])
    h = io.load(p.file(8242, "policy"), PINS[8242])
    gap = gap_at_probe(h["scores"], h["states"], h["choice"])
    table = np.stack(
        [
            branches(
                d, io.load(p.file(j + 8240, name), PINS[j + 8240]), h["actions"][j]
            )
            for j, name in enumerate(p.MODELS)
        ]
    )
    return {
        "run": 8248,
        "registration": REG,
        "sources": [PINS[n] for n in (8239, 8240, 8241, 8242)],
        "policies": POLICIES,
        "readers": READERS,
        "layout": "One request confidence gap from the diagnostic alone. Precommit branches without the observed target report.",
    }, {"gap": gap, "weights": weights(gap), "table": table}


if __name__ == "__main__":
    io.save(DEST, *report())
