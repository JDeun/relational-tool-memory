"""R8244. Check the effect of the last-token edit while holding the query fixed."""

import numpy as np
import rtm_repair_memomentor_en as en
import rtm_repair_memomentor_ko as ko
import rtm_repair_memoplaceone_data as p
from rtm_repair_memodispute_verify import panel, select
from rtm_repair_memomentor_check import check
from rtm_repair_memomentor_routing import replay
from rtm_repair_memoruleview_replay import replay as decode
from rtm_repair_memosplit_verify import audit

io, PINS = p.io, p.PINS
DEST = p.file(8244, "verify")


def extra(actions, rule, target, keep, group):
    def full(a):
        return np.all((a == target[None, :, :, None]) | ~keep[:, :, :, None], axis=2)

    wins = full(rule)
    advantage = full(actions)[..., 0].astype(int) - wins[..., 0].astype(int)
    sums = np.stack([advantage[:, group == i].sum(1) for i in range(16)])
    draw = np.random.default_rng(823904).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    weights = np.zeros((4096, 16))
    np.add.at(weights, (np.arange(4096)[:, None], draw.reshape(4096, -1)), 1)
    ci = np.percentile(weights @ sums / 128, [2.5, 97.5], axis=0).T
    total = advantage.sum(1)
    return {
        "directLead": total / 128,
        "directCI": ci,
        "beyondRead": (total >= 2) & (ci[:, 0] > 0),
        "directCounts": wins.sum(1),
    }


def report():
    d = io.load(p.DEST, PINS[8239])
    h = io.load(p.file(8242, "policy"), PINS[8242])
    z = io.load(p.file(8243, "score"), PINS[8243])
    eq = np.testing.assert_array_equal
    for j, name in enumerate(p.MODELS):
        x = io.load(p.file(8240 + j, name), PINS[8240 + j])
        audit(d, x, h, j)
        eq(
            h["scores"][j],
            x["scores"].reshape(128, 8, 2, 8, 8).transpose(0, 2, 1, 3, 4),
        )
        eq(x["scores"][:, :, 0], x["scores"][:, :, 5])
    group, kind, t = panel(d, en, ko)
    keep, reply, actions = select(h, t)
    r = check(actions, t, keep, group, h["restored"], h["general"], z, seed=823904)
    route = replay(
        h["scores"][..., :3, :],
        reply,
        t.astype(int),
        keep,
        actions,
        group,
        h["states"],
        seed=823904,
    )
    eq(route["label"], np.broadcast_to(kind ^ 1, (2, 128)))
    eq(route["joint"][..., [0, 2]].sum(-1), r["counts"][:, :3])
    r.update({"route_" + k: v for k, v in route.items()})
    m = decode(h["scores"], h["states"])
    np.testing.assert_allclose(m, h["direct"], atol=1e-12, rtol=0)
    eq(m > 0, h["direct"] > 0)
    rule = np.stack([[m[j, i, y] > 0 for i, y in enumerate(reply[j])] for j in (0, 1)])
    r.update(extra(actions, rule, t, keep, group))
    r["placementImproved"] = (r["counts"][:, 0] - r["counts"][:, 1] >= 8) & (
        r["interval"][:, 3, 0] > 0
    )
    r["evidence"] = (
        (r["counts"][:, :1] - r["counts"][:, [6, 7, 33]] >= 8).all(1)
        & (r["interval"][:, :3, 0] > 0).all(1)
        & h["restored"]
        & h["general"]
    )
    r["qualified"] = r["internal"] & r["beyondRead"]
    r["generalChanges"] = np.count_nonzero(np.diff(h["top"], axis=-1), axis=(1, 2))
    r["generalKL"] = np.array([sum(row) / len(row) for row in h["kl"]])
    r["preserved"] = (r["generalChanges"] <= 1) & (r["generalKL"] <= 0.01)
    for k in r:
        np.testing.assert_allclose(z[k], r[k], rtol=0, atol=1e-12)
    return {
        "run": 8244,
        "registration": p.REG,
        "sources": [PINS[n] for n in range(8239, 8244)],
        "layout": "Rebuild on the original bilingual expressions, including independent direct selection and post-selection performance.",
    }, r


if __name__ == "__main__":
    io.save(DEST, *report())
