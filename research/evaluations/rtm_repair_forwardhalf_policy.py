"""R7375. Allocate exactly eight checks using observable prior contradictions."""

import numpy as np
import rtm_repair_forward_policy as base

io, PINS, src = base.io, base.PINS, base.src
REG = "feafac626f8ca6aeb47cee7be9c3e94c3e17f571"
SOURCES = (7369, 7372)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-forwardhalf-{label}.json"


DEST = file(7375, "policy")


def conflict(anchors, history, receipt):
    """Is there a single rule fitting both signed old examples and both anchors?"""
    from rtm_repair_ruleprobe_programs import pack, predict

    out = np.empty((16, 4), bool)
    for s in range(16):
        valid = np.logical_and.reduce([predict(x) == pack(y) for x, y in anchors[s]])
        if valid.sum() != 2:
            raise ValueError("Expected an ambiguous anchor pair")
        rows = history[4 * s : 4 * s + 4]
        past = np.array([predict(x)[valid] == pack(y) for x, y in rows])
        if not np.array_equal(past[:2], ~past[2:]) or (past.sum(1) != 1).any():
            raise ValueError("Alternatives cannot identify a unique rule")
        for i, h in enumerate(src.STATES[:4]):
            active = receipt[4 * s : 4 * s + 4] * np.tile(h, 2) > 0
            if active.sum() != 2:
                raise ValueError("Missing signed records")
            out[s, i] = not past[active].all(0).any()
    return out


def allocation():
    # probability of checking the focus item, given its stratum and 15 peer splits
    k = np.arange(16)
    yes = np.minimum(1, 8 / (k + 1))
    no = np.maximum(0, (8 - k) / (16 - k))
    priority = np.stack((no, yes))
    return np.stack((priority, np.full_like(priority, 0.5), 1 - priority), -1)


def plans(d, f):
    split = conflict(d["anchor"], d["historyExample"], d["receipt"])
    raw = f["raw"]
    if raw.shape != (2, 4, 2, 128, 252):
        raise ValueError("Missing paired states")
    first = np.sign(d["score"][0]).astype(np.int8)
    direct = np.broadcast_to(first, (2, 4, 128))
    np.testing.assert_array_equal(raw[:, :, 0, :, :4], raw[:, :, 1, :, :4])
    before = np.stack((raw[:, :, 0, :, 3], direct, direct), -1)
    return {
        "split": split,
        "include": allocation(),
        "before": before,
        "after": raw[..., [5, 249, 251]],
        "off": raw[:, :, 0, :, 0],
        "passed": f["passed"],
    }


def inputs():
    return io.load(src.DEST, PINS[7369]), io.load(base.DEST, PINS[7372])


def report():
    return {
        "run": 7375,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Conflict inferred without query or inspection. Conditional inclusion by agreement or split, 0 to 15 other splits, split-first/uniform/agreement-first. Before and after inspection votes by model, history, optional observation, ticket, internal/weighted direct/probe-first direct.",
    }, plans(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
