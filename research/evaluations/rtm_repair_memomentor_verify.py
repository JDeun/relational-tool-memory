"""R8235. Recover action and candidate decisions with separate implementations."""

import numpy as np
import rtm_repair_memomentor_data as p
import rtm_repair_memomentor_en as en
import rtm_repair_memomentor_ko as ko
from rtm_repair_memodispute_verify import panel, select
from rtm_repair_memomentor_check import check
from rtm_repair_memomentor_routing import replay
from rtm_repair_memosplit_verify import audit

io, PINS = p.io, p.PINS
DEST = p.file(8235, "verify")


def report():
    d = io.load(p.DEST, PINS[8230])
    h = io.load(p.file(8233, "policy"), PINS[8233])
    z = io.load(p.file(8234, "score"), PINS[8234])
    eq = np.testing.assert_array_equal
    for j, name in enumerate(p.MODELS):
        x = io.load(p.file(8231 + j, name), PINS[8231 + j])
        audit(d, x, h, j)
        eq(
            h["scores"][j],
            x["scores"].reshape(128, 8, 2, 8, 8, 8).transpose(0, 2, 1, 3, 4, 5),
        )
        eq(x["scores"][:, :, 0], x["scores"][:, :, 5])
    group, kind, t = panel(d, en, ko)
    keep, reply, actions = select(h, t)
    for k, v in {
        "group": group,
        "kind": kind,
        "target": t,
        "keep": keep,
        "reply": reply,
    }.items():
        eq(v, z[k])
    r = check(actions, t, keep, group, h["restored"], h["general"], z)
    route = replay(
        h["scores"][..., :3, :], reply, t.astype(int), keep, actions, group, h["states"]
    )
    eq(route["label"], np.broadcast_to(kind ^ 1, (2, 128)))
    eq(route["joint"][..., [0, 2]].sum(-1), r["counts"][:, :3])
    np.testing.assert_allclose(
        route["delta"][:, 1], r["delta"][:, 3], atol=1e-12, rtol=0
    )
    for k, a in route.items():
        np.testing.assert_allclose(a, z["route_" + k], rtol=0, atol=1e-12)
        r["route_" + k] = a
    r["qualified"] = r["internal"] & route["betterSelection"] & route["betterAction"]
    r["generalChanges"] = np.count_nonzero(np.diff(h["top"], axis=-1), axis=(1, 2))
    r["generalKL"] = np.array([sum(row) / len(row) for row in h["kl"]])
    r["preserved"] = (r["generalChanges"] <= 1) & (r["generalKL"] <= 0.01)
    for k in ("generalChanges", "generalKL", "preserved", "qualified"):
        np.testing.assert_allclose(z[k], r[k], rtol=0, atol=1e-12)
    return {
        "run": 8235,
        "registration": p.REG,
        "sources": [PINS[n] for n in range(8230, 8235)],
        "layout": "Check the selected candidate independently of the final action for all unqueried states, including ties, and reconstruct the paired gates.",
    }, r


if __name__ == "__main__":
    io.save(DEST, *report())
