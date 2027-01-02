"""R7416. Rebuild votes, execution order and noisy expectations independently."""

import numpy as np
import rtm_repair_apibind_score as s
from rtm_repair_keybudget_check import rebuild
from rtm_repair_keybudget_verify import reference
from rtm_repair_keycopy_check import physical
from rtm_repair_keycopy_verify import audit_votes
from rtm_repair_reproduce import compare

io, p, PINS, src = s.io, s.p, s.PINS, s.src
DEST = src.file(7416, "verify")


def audit_panel(d, idx):
    route = d["route"]
    np.testing.assert_array_equal(route[:, :4], list(np.ndindex(40, 2, 2, 2)))
    t = route[64:, 4]
    np.testing.assert_array_equal(t[::2], t[1::2])
    np.testing.assert_array_equal(np.sort(t[::2]), np.arange(128))
    np.testing.assert_array_equal(idx[t, 1], d["language"][64:])
    for row, (item, lang, reverse, display, _) in enumerate(route[64:], 64):
        a, b, x, y = d["calls"][item - 8]
        if reverse:
            a, b = b, a
        if display:
            x, y = y, x
        text = d["suffix"][row]
        if (
            tuple(d["objects"][row]) != (a, b)
            or f"\nA. {x}\nB. {y}\n" not in text
            or ("답" in text) != bool(lang)
        ):
            raise ValueError("Mismatched question")


def report():
    d, raw, ref = p.inputs()
    policy = io.load(p.DEST, PINS[7414])
    idx = io.load(src.prior.DEST, PINS[7369])["index"]
    audit_panel(d, idx)
    np.testing.assert_array_equal(ref["selected"], policy["selected"])
    for j, r in enumerate(raw):
        np.testing.assert_array_equal(physical(r), policy["checks"][j])
        audit_votes(d["route"], r, 1, policy["prior"][j])
        np.testing.assert_array_equal(
            rebuild(r["logits"], 1, policy["prior"][j]), policy["votes"][j]
        )
        for t in r["tokens"][64:].reshape(128, 2).T:
            np.testing.assert_array_equal(2 * t, policy["tokens"][j])
    risk = io.load(p.base.guard.file(7385, "score"), PINS[7385])["risk"][:, 1]
    y = reference(policy["votes"], (policy["checks"] <= 1e-5).all(1), risk)
    y["domains"] = np.stack(
        [a.sum(1) / 512 for a in np.split(y["points"], 2, axis=1)], axis=1
    )
    nr = policy["prior"][:, 32:, :, 0]
    label = (1 - 2 * d["route"][64::2, 2, None]) * np.array([1, -1])
    y["neutral"] = (0.5 + 0.5 * nr * label).mean((1, 2))
    compare(io.load(s.DEST, PINS[7415]), y)
    return {
        "run": 7416,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7369, 7385, 7402, 7411, 7412, 7413, 7414, 7415)],
        "layout": "Physical edit checks, signs rebuilt in canonical order, SVD, orientation of each API pair, split-enumerated tests and verified environment replay.",
    }, {k: y[k] for k in ("neutral", "domains", "adjusted", "valid", "internal")}


if __name__ == "__main__":
    io.save(DEST, *report())
