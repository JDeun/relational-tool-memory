"""R5884. Verify that moving the write actually allows prefix information to reach the answer."""

import json

import numpy as np
import rtm_prefix_blend as blend
import rtm_prefix_bounds as bounds
import rtm_prefix_locks as locks
import rtm_prefix_plan as primary

REG = "88d3c4ec3048e51bcb95764e37de89181aba0631"
SOURCE = "ccab8e2dd80b71e9ca34e2c87291e17c40a27c755006e554da2ebf70d6616916"
READ = locks.PINS.get(5883)
io = primary.io
PATH = primary.data.file(5883, "attention-gemma")
DEST = primary.data.file(5884, "reach-plan")


def compare(old, v):
    for key in (
        "lengths",
        "tokens",
        "counts",
        "recordIds",
        "recordLengths",
        "recordTokens",
        "links",
        "value",
    ):
        np.testing.assert_array_equal(old[key], v[key], err_msg=key)
    np.testing.assert_array_equal(old["logits"][1], v["logits"][1])
    if not np.array_equal(
        old["logits"], np.broadcast_to(old["logits"][1], old["logits"].shape)
    ):
        raise ValueError("Expected a silent late injection")
    if v["logits"].shape != (3, 224, 2) or not np.isfinite(v["logits"]).all():
        raise ValueError("Nonfinite or missing readouts")
    delta = v["logits"][[0, 2]] - v["logits"][1]
    peak = np.abs(delta).max(axis=-1)
    return {"shift": delta, "peak": peak, "above": (peak > 0.0001).sum(1)}


def report():
    table, old = primary.load(1)
    v = io.load(PATH, READ)
    m = json.loads(PATH.read_text())
    base = json.loads(primary.data.file(5872, "attention-gemma").read_text())
    for k in (
        "name",
        "revision",
        "source",
        "labels",
        "ordinary",
        "depth",
        "audited",
        "restored",
        "scale",
        "keyBytes",
    ):
        if m[k] != base[k]:
            raise ValueError("Changed condition: " + k)
    if (
        m["registration"] != REG
        or m["run"] != 5883
        or m["blockIndex"] != 14
        or m["topology"]["shared"] != [False] * 15 + [True] * 20
        or m["topology"]["sourceFileSha"] != SOURCE
        or m["topology"]["lastWriter"] != 14
    ):
        raise ValueError("Unexpected topology or layer")
    path = compare(old, v)
    result = primary.estimate(table, v)
    p = result["prob"][:3, 0]
    mask = result["mask"][:, :3, 0]
    caps = bounds.bounds(np.broadcast_to(p, mask.shape), mask)
    return {
        "run": 5884,
        "registration": REG,
        "source": READ,
        "baseline": primary.ATTENTION[1],
        "model": "gemma",
        "arms": primary.ARMS,
        "rules": primary.RULES,
        "reaches": bool(path["above"][0]),
        "axes": "score and mask as R5873 without the model axis. peak and above by active and swapped condition versus off. upper by inspection rule and direct or swapped control.",
    }, {
        **result,
        **path,
        "margin": blend.read_margin(v),
        "upper": caps["upper"],
        "lower": caps["lower"],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
