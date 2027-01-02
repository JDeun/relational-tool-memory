"""R8260. Recompute all direct methods with exactly the same changed record and probe."""

import numpy as np
import rtm_repair_memodiscount_data as p
from rtm_repair_memodispute_direct import NAMES, direct
from rtm_repair_memodispute_features import beliefs
from rtm_repair_memofollow_direct import _canonical
from rtm_repair_memofollow_features import basis

io, PINS = p.io, p.PINS
REG = "2a5cf414f36cbf93c052c3ab02bce6ad1cc024c4"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memostaleone-{label}.json"


DEST = file(8260, "policy")


def controls(emb, bits, train, choice, index):
    # No response or altered label can change which diagnostic was scheduled.
    prior = beliefs(emb, bits, train)["weights"][:, 0]
    out = np.empty((128, 2, 8, 24), float)
    features = basis(bits)[:128]
    for record in np.unique(index):
        rows = index == record
        altered = train.copy()
        altered[record] = 1 - altered[record]
        y, _ = _canonical(bits, altered)
        props = np.einsum("ij,ijk->ik", 2.0 * altered - 1, features) / 8
        yes = y[:, choice].T > 0
        mass = np.stack((prior, prior * (~yes), prior * yes), 1)
        mass /= mass.sum(2, keepdims=True)
        out[rows] = direct(emb, bits, altered, choice, mass @ props)[rows]
    return out


def report():
    d = io.load(p.DEST, PINS[8254])
    h = io.load(p.file(8257, "policy"), PINS[8257])
    x = [io.load(p.file(n, name), PINS[n]) for n, name in enumerate(p.MODELS, 8255)]
    m = np.stack(
        [
            controls(
                row["emb"], d["bits"], d["train"], h["choice"][j], row["staleIndex"]
            )
            for j, row in enumerate(x)
        ]
    )
    a = h["extra"]
    decisions = np.concatenate(
        (
            a[..., 0:1],
            a[..., 2:3],
            a[:, :, ::-1, :, 0:1],
            a[..., 1:2],
            h["topRule"][..., 9:10],
            h["actions"][..., :1],
            m > 0,
        ),
        -1,
    )
    return {
        "run": 8260,
        "registration": REG,
        "sources": [PINS[n] for n in (8254, 8255, 8256, 8257)],
        "arms": (
            "stale",
            "staleSkip",
            "wrong",
            "staleZero",
            "staleRead",
            "clean",
            *NAMES,
        ),
        "layout": "Index identifies one flipped historical profile for each request. The diagnostic remains at its scheduled state.",
    }, {
        "actions": decisions,
        "margins": m,
        "index": np.stack([row["staleIndex"] for row in x]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
