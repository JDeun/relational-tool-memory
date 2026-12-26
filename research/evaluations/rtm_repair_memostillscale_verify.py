"""R8370. Refit training folds and independently enumerate calibrated rule choices."""

from math import log

import numpy as np
import rtm_repair_memostillscale_policy as p
from rtm_repair_memostillprobe_check import calibrated
from rtm_repair_memostillscale_check import check

io, PINS = p.io, p.PINS
DEST = p.file(8370, "verify")
eq = np.testing.assert_array_equal


def replay(gate, j, scale):
    """Resolve ties by the first increasing rule ID and recover its recorded write."""
    codes = np.array([15, 240, 51, 204, 85, 170, 102, 153], np.uint8)
    table = np.unpackbits(codes[:, None], axis=1, bitorder="little")
    rules = np.empty((256, 2, 2, 9), dtype=np.int64)
    acts = np.empty((256, 2, 2, 8, 9), dtype=bool)
    for i in range(256):
        scores = gate["scores"][j, i]
        for reply in (0, 1):
            pool = np.flatnonzero(table[:, gate["choice"][i]] == reply)
            available = gate["slot"][j, i, reply].tolist()
            free = pool[scores[0, pool].argmax()]
            for flipped in (0, 1):
                supported = gate["support"][i, pool] != flipped
                eq(supported.sum(), 2)
                restricted = pool[supported]
                keep = restricted[scores[0, restricted].argmax()]
                gap = free if scores[0, free] - scores[0, keep] > 0.20 else keep
                bonus = np.where(supported, log(9.0), 0.0)
                ids = []
                for reader, factor in enumerate(scale):
                    value = factor * scores[reader, pool] + bonus
                    ids.append(pool[value.argmax()])
                fixed = pool[(8 * scores[0, pool] + bonus).argmax()]
                chosen = [ids[0], fixed, keep, free, gap, *ids, fixed]
                rules[i, flipped, reply] = chosen
                for arm, rule in enumerate(chosen):
                    if arm < 5:
                        slot = available.index(rule)
                        result = gate["writes"][j, i, reply, slot]
                    else:
                        result = table[rule, gate["states"][i]]
                    acts[i, flipped, reply, :, arm] = result
    return rules, acts


def verify(gate, a, z, score, j, train, clauses, labels, groups):
    calibration = check(
        train, clauses, labels, groups, {k: a[k][j] for k in ("oof", "loss", "scale")}
    )
    rules, actions = replay(gate, j, calibration["scale"])
    eq(a["rule"][j], rules)
    eq(a["actions"][j], actions)
    keep = gate["states"] != gate["choice"][:, None]
    eq(keep.sum(axis=1), 7)
    eq(keep, z["keep"])
    eq(z["target"][~keep], z["reply"])
    success = np.empty((256, 2, 9), dtype=bool)
    for i, bit in enumerate(z["reply"]):
        expected = z["target"][i, keep[i], None]
        for flipped in (0, 1):
            actual = actions[i, flipped, bit, keep[i]]
            success[i, flipped] = (actual == expected).all(axis=0)
    eq(success, score["success"][j])
    stats = calibrated(success, z["group"], {k: v[j] for k, v in score.items()})
    return {"scale": calibration["scale"], "success": success, **stats}


def report():
    clauses = io.load(p.h.p.DEST, PINS[8350])["conditions"][:128]
    groups = io.load(p.d.DEST, PINS[8362])["trainGroup"]
    gate = io.load(p.h.DEST, PINS[8353])
    z = io.load(p.h.p.file(8354, "score"), PINS[8354])
    a = io.load(p.DEST, PINS[8368])
    score = io.load(p.file(8369, "score"), PINS[8369])
    outputs = []
    for j in range(2):
        x, prior = p.h.raw(j)
        outputs.append(
            verify(
                gate,
                a,
                z,
                score,
                j,
                x["trainPrefix"],
                clauses,
                prior["trainLabel"],
                groups,
            )
        )
    return {
        "run": 8370,
        "registration": p.REG,
        "sources": [
            PINS[n]
            for n in (8240, 8241, 8350, 8351, 8352, 8353, 8354, 8362, 8368, 8369)
        ],
        "layout": "Independent paired training folds, two first-answer branches under both histories, recorded writes and direct rules with paired resampling.",
    }, p.stack(outputs)


if __name__ == "__main__":
    io.save(DEST, *report())
