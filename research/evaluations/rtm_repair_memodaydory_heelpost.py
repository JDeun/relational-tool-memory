"""HEELPOST. Independent dual-request costs for marginal certification."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import rtm_repair_memodaydory_deadwood as d
import rtm_repair_memodaydory_stanchion as st
import torch
from rtm_repair_memodaydory_deadwood import (
    b,
    cache,
    cw,
    dr,
    ff,
    fit,
    law,
    require,
    sp,
    ts,
)

SEED = 1544101
MODES = ("late", "early", "direct", "signed", "removed")


def schedule():
    for r in range(3):
        for i in range(5):
            yield r, "dual", MODES[(i + 2 * r) % 5]


def answer(net, c, paths, data, scope, mode, audit=None):
    tools = data["tools"]
    t = dr.observe(data["events"], dr.orientation(data["refs"]))[tools]
    p, cue = d.features(data["x"], tools, data["history"], c, paths)
    s = d.j.direct(p, t)
    count = rows = 0
    mask = torch.ones_like(s, dtype=torch.bool)
    if mode == "direct":
        result = s
    else:
        low, high = st.interval(p, t)
        if mode == "signed":
            z = d.evaluate(net, c, data["x"], p, cue, t, "signed")
        else:
            w = c["compact"]
            a = c["compactAlpha"][ts.group(s, t)]
            both = ~fit.unary(t)
            if mode == "removed":
                z = torch.where(both, ts.mix(s, w[48], a), s)
            else:
                mask = ((low <= 0) & (high > 0)) if mode == "early" else mask
                i, k = (both & (a != 0) & mask).nonzero(as_tuple=True)
                count = len(i)
                z = s.clone()
                if count:
                    r, idx = torch.unique_consecutive(i, return_inverse=True)
                    rows = len(r)
                    q = ff.stream(net, cue[r])
                    slots = sp.slot(cw.memory(p[i], t[i, k, None])[:, 0], w)
                    h = cache.finish(net, cache.Cache(*(x[idx] for x in q)), slots)
                    z[i, k] = ts.mix(s[i, k], sp.value(slots, h - slots, w), a[i, k])
        result = st.limit(z, low, high)
    if audit is not None:
        audit.append((result, mask, count, rows))
    return (result > 0)[None]


def check(model, file):
    raw = json.loads(Path(file).read_bytes())
    require(
        (raw["system"], raw["threads"], raw["warm"], raw["batches"])
        == ("Darwin", 1, 2, 24),
        "Runtime",
    )
    net, c, paths = d.settings(model)
    data = d.generate()
    inputs = b.digest(b.pack(data))
    draws = {m: [] for m in MODES}
    panels = {}
    valid = law.scene(SEED, 1, ordinary=True)
    history = law.evidence(SEED, 1)
    e = fit.source(SEED, 1)
    require(torch.equal(cw.infer(e.measured), e.truth), "Observation")
    for i, k in enumerate(law.PANELS):
        v = valid[k]
        cue, mass = fit.held(v.x, v.tools, history[k], c)
        table = e.truth[v.tools]
        truth = cw.target(v.forced, table) > 0
        ref, _ = st.endpoint(net, c, v, cue, mass, table)
        panels[k] = {}
        for mode in MODES:
            trace = []
            out = answer(net, c, paths, data[i], "dual", mode, trace)
            draws[mode].append(out)
            z, mask, n, r = trace[0]
            expected = ref["compact" if mode in ("early", "late") else mode]
            require(torch.equal(out[0], expected > 0), "Changed decision")
            err = b.compare(z[mask], expected[mask]) if mask.any() else 0.0
            hit = out[0] == truth
            panels[k][mode] = {
                "endRows": n,
                "prefixes": r,
                "hits": int(hit.sum()),
                "paired": int(hit.all(1).sum()),
                "maxError": err,
            }
    hashes = {m: b.decisions_hash(torch.stack(a[:2] + a * 6)) for m, a in draws.items()}
    timing = []
    for (i, s, m), x in zip(schedule(), raw["runs"], strict=True):
        require((i, s, m) == (x["round"], x["scope"], x["mode"]), "Order")
        require(
            (x["model"], x["input"], x["decisions"])
            == (b.sha(model), inputs, hashes[m]),
            "Hashes",
        )
        metrics = b.metrics(x["totalNs"], x["batchesNs"], x["rssBytes"])
        require(all(x[k] == v for k, v in metrics.items()), "Times")
        n = 6 * sum(q[m]["hits"] for q in panels.values())
        timing.append(
            {
                "round": i,
                "scope": s,
                "mode": m,
                "returnedCorrect": n,
                "nsPerCorrect": x["totalNs"] / n,
            }
        )
    return {
        "sealed": b.sha(file),
        "verified": len(timing),
        "panels": panels,
        "timing": timing,
    }


def train():
    return {str(SEED): fit.trial(SEED)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with (
        torch.no_grad(),
        patch.object(d, "SEED", SEED),
        patch.object(d, "schedule", schedule),
        patch.object(d, "answer", answer),
        patch.object(d, "__file__", __file__),
    ):
        result = {"train": train, "measure": d.measure, "job": d.job, "check": check}[
            sys.argv[1]
        ](*sys.argv[2:])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
