"""Descriptive checks on error locations and rule ambiguity after scoring."""

import numpy as np
import rtm_repair_memotimeact_policy as a
import rtm_repair_memotimecross_policy as h
from rtm_repair_memopair_support import table


def geometry():
    rules = table()
    mask = np.arange(256)[:, None] >> np.arange(8) & 1
    flipped = rules[:, None] ^ mask
    diff = (flipped[:, :, None] != rules).sum(-1)
    tied = diff == diff.min(axis=2, keepdims=True)
    unique = tied.sum(-1) == 1
    intact = diff.argmin(-1) == np.arange(8)[:, None]
    rows = []
    for k in range(9):
        use = mask.sum(1) == k
        rows.append(
            [
                (val[:, use]).sum()
                for val in (unique & intact, ~unique, unique & ~intact)
            ]
        )
    return np.array(rows)


def describe():
    print(
        "all clean rules x masks, unique original / tie / unique other",
        geometry().tolist(),
    )
    g = h.io.load(h.DEST, h.PINS[8317])
    z = h.io.load(h.p.file(8318, "score"), h.PINS[8318])
    truth = h.io.load(h.p.p.file(8276, "score"), h.PINS[8276])
    act = h.io.load(a.DEST, h.PINS[8320])
    ix = z["ix"]
    current = np.arange(2)[None, :, None] == 0
    permit = np.arange(2)[None, None, :] == 1
    for j, name in enumerate(h.p.MODELS):
        print(name)
        x = h.inputs(j)[0]
        flags = g["allow"][j, ix]
        for method in range(3):
            roles = g["roles"][j, ix, method]
            ref = (roles[..., 0] > 0) != current
            intent = (roles[..., 1] > 0) != (permit == current)
            print(
                h.GATES[method],
                "referent only, intent only, both",
                (ref & ~intent).sum(),
                (~ref & intent).sum(),
                (ref & intent).sum(),
            )
        print("out of scope", (~g["scope"][j]).sum())
        err = flags[..., 0] != permit
        for key in ("language", "noun", "verb"):
            print(
                key, np.bincount(z[key], weights=err.sum((1, 2))).astype(int).tolist()
            )
        passed = flags[:, :, 1, 0] & ~flags[:, :, 0, 0]
        answers = act["actions"][j, ix[:, :, 1], truth["reply"][j, :, None]]
        target = truth["target"][np.arange(128), act["position"][j]]
        good = (answers == target[:, None, None]) & passed[:, :, None]
        for k in [1, 2, 15]:
            print(
                "vs",
                a.ARMS[k],
                "wins losses",
                (good[..., 0] & ~good[..., k]).sum(),
                (~good[..., 0] & good[..., k]).sum(),
            )
        for ambiguous in (False, True):
            use = (g["tie"][j, ix[:, :, 1]] == ambiguous) & passed
            print(
                "ambiguous",
                ambiguous,
                "n",
                use.sum(),
                "success",
                good[use].sum(0).tolist(),
            )
        for k in [0, 3, 5]:
            off = ix[:, :, 0]
            index = k + truth["reply"][j, :, None]
            print(
                "revoked",
                k,
                "changes meanKL",
                (x["after"][off, index] != x["first"][off]).sum(),
                x["kl"][off, index].mean(),
            )


if __name__ == "__main__":
    describe()
