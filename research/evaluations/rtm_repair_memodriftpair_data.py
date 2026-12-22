"""R8104. Cross both services' independent changes without identifying the match."""

from functools import cache
from itertools import product

import numpy as np
import rtm_repair_memotopic_data as first

io, PINS, MODELS = first.io, first.PINS, first.MODELS
REG = "0e849ff4cca89d31d1a8c0b7567eeee6b1db4194"
SEED = 810401
ARMS = (
    "slot",
    "swapSlot",
    "off",
    "external",
    "swapExternal",
    "noJoint",
    "noIndividuals",
    "swapNoIndividuals",
    "restore",
)
VISIBLE = ("keys", "site", "transport", "preferred", "cards", "query")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodriftpair-{label}.json"


DEST = file(8104, "data")


def public(d):
    if (
        d["keys"].shape != (768, 8)
        or not (d["site"][:256] == "north").all()
        or not (d["site"][256:] == "south").all()
    ):
        raise ValueError("Unexpected service split")
    return {k: d[k].copy() for k in VISIBLE}


def panel(site, pairs, seed):
    from rtm_repair_memotopic_cases import LANES, TRANSPORTS, _grid, accepts

    if len(pairs) != 32:
        raise ValueError("Expected 32 service pairs")
    probe, grid = cache(accepts), cache(_grid)
    rng = np.random.default_rng(seed)
    design = np.array(list(product((0, 1), repeat=4)))
    factors = np.vstack([rng.permutation(design) for _ in range(2)])
    rows = []
    truth = np.empty((32, 4, 2), int)
    permitted = np.empty((32, 4, 2, 2, 8), bool)
    for g, (p, t, first_card, past) in enumerate(factors):
        pref = LANES[p]
        args = (TRANSPORTS[t], site, pref)
        target_old = probe(*args, 2 + int(past), pref, 7)
        old = rng.integers(2, size=2)
        for state in range(4):
            flip = [state // 2, state % 2]
            receipts = []
            for c in range(2):
                a = int(old[c])
                receipts.append(
                    (
                        probe(*args, 2 + a, pref, 7),
                        probe(*args, 2 + (a ^ flip[c]), pref, 7),
                    )
                )
            for order, query in product((0, 1), repeat=2):
                card = int(first_card) ^ query
                mode = 2 + (int(target_old) ^ flip[card])
                current, six, allowed, optimal = grid(*args, mode)
                if not current or not six or optimal[0] != p:
                    raise ValueError("Unexpected lane")
                truth[g, state, query] = optimal[1]
                permitted[g, state, query] = allowed
                rows.append(
                    {
                        "site": site,
                        "transport": args[0],
                        "preferred": pref,
                        "keys": (
                            target_old,
                            current,
                            six,
                            int(p),
                            *receipts[order],
                            *receipts[1 - order],
                        ),
                        "cards": tuple(
                            pairs[g][int(first_card) ^ order ^ k][0] for k in (0, 1)
                        ),
                        "query": pairs[g][query][1],
                        "match": card ^ order,
                    }
                )
    return dict(
        **{k: np.asarray([r[k] for r in rows]) for k in VISIBLE},
        match=np.array([r["match"] for r in rows]),
        target=truth,
        allowed=permitted,
    )


def build(north, pairs, seed=SEED):
    part = panel("south", pairs, seed)
    for k in VISIBLE:
        part[k] = np.concatenate([north[k][:256], part[k]])
    return dict(
        **part,
        train=north["target"][:256].copy(),
    )


def report():
    from rtm_repair_memodrift_en import PAIRS as en
    from rtm_repair_memodrift_ko import PAIRS as ko

    d = build(io.load(first.DEST, PINS[8086]), en + ko)
    public(d)
    return {
        "run": 8104,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8086]],
        "arms": ARMS,
        "layout": "Same northern calibration. Southern rows are provider, change bits for both cards in first appearance order, display order, query. All four change states. No ownership labels or target outcomes in the reader view.",
    }, d


if __name__ == "__main__":
    io.save(DEST, *report())
