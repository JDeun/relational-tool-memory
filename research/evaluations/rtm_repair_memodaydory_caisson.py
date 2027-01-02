"""CAISSON. Separate evidence about the latent input from evidence about the table."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch

import rtm_repair_memodaydory_coaster as co
import rtm_repair_memodaydory_mooring as m
import rtm_repair_memodaydory_slipway as s
import rtm_repair_memodaydory_windrose as w
import torch
from rtm_repair_memodaydory_deckread import cache, cw, law, sp


def counterexample():
    # Latents 00,10 map to actions 00,11 under all four tables.
    a = [F(3, 5)] * 3 + [F(0)]
    mean = sum(a) / 4

    def loss(t):
        return 2 * (1 - t) ** 2

    before = sum(map(loss, a)) / 4
    after = loss(mean)
    var = sum(2 * (t - mean) ** 2 for t in a) / 4
    co.require(before - after == var, "Bias-variance identity")
    return {
        "beforeBrier": str(before),
        "afterBrier": str(after),
        "reduction": str(var),
        "beforeAccuracy": str(F(sum(t > F(1, 2) for t in a), 4)),
        "afterAccuracy": str(int(mean > F(1, 2))),
    }


def margin(q, r, index):
    x = w.push(q, index)
    y = w.push(r, index)
    tv2 = (q - r).abs().sum(1)
    utility = (0.5 * (1 + x - x.flip(-1)) + x) / 2
    vals = utility.topk(2, dim=1).values
    safe = vals[:, 0] - vals[:, 1] > tv2 + 3 * m.TOL
    a = m._terminal(x, "balanced")[0]
    b = m._terminal(y, "balanced")[0]
    co.require(not (safe & (a != b)).any(), "Invalid stability certificate")
    return {
        "tested": len(q),
        "certified": int(safe.sum()),
        "changed": int((a != b).sum()),
        "violation": int((safe & (a != b)).sum()),
    }


def brier(q, r, truth):
    y = torch.nn.functional.one_hot(truth, 4).double()

    def mse(a, b):
        return float((a - b).square().sum(1).mean())

    before, after, var = mse(q, y), mse(r, y), mse(q, r)
    co.require(abs(before - after - var) < 1e-12, "Brier decomposition")
    return {"before": before, "after": after, "variance": var}


def collapse(d):
    return w.Design(
        d.mass[::4],
        d.code[::4],
        d.index[::4],
        cache.Cache(*(a[::4] for a in d.prefix)),
        d.mean[::4],
        d.clean[::4],
    )


def distributions(net, e, c):
    old = w.design(net, e)
    d = collapse(s.mask(old))
    p = d.mass
    q = {}
    for k in w.HEADS:
        pred = w.predict(net, d, c[k], k)
        q[k] = w.repeat(torch.lerp(p, pred, c[k + "Alpha"]))
        if k == "internal":
            q["uncalibrated"] = w.repeat(pred)
    for k in ("removed", "reversed"):
        q[k] = w.repeat(
            torch.lerp(p, w.predict(net, d, c["internal"], k), c["internalAlpha"])
        )
    q.update(
        transport=old.mass,
        bins=w.repeat(e.bins),
        channel=w.repeat(e.channel),
        product=w.repeat(law.law.independent(e.p)),
    )
    q["full"] = torch.lerp(
        old.mass, w.predict(net, old, c["full"], "internal"), c["fullAlpha"]
    )
    q["average"] = w.repeat(q["full"].view(-1, 4, 4).mean(1))
    weights = c["internal"]
    z = sp.slot(w.raw(p, d.code), weights)
    h = net.layer(torch.cat((e.cue, z[:, None]), 1), 0)[:, -1]
    direct = cache.finish(net, cache.prepare(net, e.cue), z)

    def apply(a):
        return w.repeat(
            torch.lerp(p, w.latent(p, z, a - z, weights), c["internalAlpha"])
        )

    q["exact"] = apply(direct)
    ref = apply(h)
    error = max(
        co.difference(h, direct),
        co.difference(ref, q["internal"]),
        co.difference(ref, q["exact"]),
    )
    q["internal"] = ref
    dist = {k: w.push(v, old.index).view(-1, 4, 4) for k, v in q.items()}
    bank = [
        e.tables,
        w.repeat(z).view(-1, 4, 8),
        w.repeat(h).view(-1, 4, 8),
        ref.view(-1, 4, 4),
    ]
    return q, dist, bank, error


def assess(seed, net, c, src, tables, v, history):
    saved = {}

    def capture(net, e, c):
        q, dist, bank, err = distributions(net, e, c)
        index = w.code(e.tables.flatten(0, 1))
        saved.update(q=q, dist=dist, index=index)
        return q, dist, bank, err

    # Reuse the frozen scorer without modifying the registered COASTER source.
    with patch.object(co, "distributions", capture):
        row = co.assess(seed, net, c, src, tables, v, history)
    restore = row["restore"]
    co.require(
        restore["slots"] == restore["states"] == restore["beliefs"] == 0,
        "Contaminated latent",
    )
    q = saved["q"]
    table = cw.infer(src.measured)
    reply = cw.setting(table[:, :, 3])[v.tools]
    truth = cw.target(v.forced, src.truth[v.tools]) > 0
    dist = saved["dist"]["internal"]
    before = co.pick(dist, reply)
    changes = {}
    for mode in range(2):
        other = co.pick(dist, reply ^ (2 - mode))
        changes[str(mode)] = int(((before - other).abs().amax(1) > 1e-12).sum())
    row["changedDistribution"] = changes
    row["brier"] = brier(q["full"], q["average"], w.repeat(cw.setting(v.forced)))
    row["margin"] = margin(q["full"], q["average"], saved["index"])

    def bits(k):
        out = co.pick(saved["dist"][k], reply)
        return co.bits(m._terminal(out, "balanced")[0]) == truth

    row["pooling"] = co.transition(bits("average"), bits("full"), v.tools)
    return row


@torch.no_grad()
def report(file):
    trained = json.loads(Path(file).read_text())
    results = {}
    for seed in s.SEEDS:
        c = w.fit.load(trained[str(seed)])
        net = w.fit.network(seed)
        src = w.fit.source(seed, 1)
        tables = w.hypotheses(w.first_three(src.original))
        panels = law.scene(seed, 1, ordinary=True)
        hist = law.evidence(seed, 1)
        results[seed] = {
            k: assess(seed, net, c, src, tables, panels[k], hist[k][:, :4])
            for k in law.PANELS
        }
    rows = [p for r in results.values() for p in r.values()]
    return {
        "example": counterexample(),
        "bySeed": results,
        "total": co.summary(rows),
        "margin": co.add([a["margin"] for a in rows]),
        "changedDistribution": co.add([r["changedDistribution"] for r in rows]),
        "brier": {
            k: sum(a["brier"][k] for a in rows) / len(rows)
            for k in ("before", "after", "variance")
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
