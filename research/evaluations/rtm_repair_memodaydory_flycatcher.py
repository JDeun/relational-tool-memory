"""FLYCATCHER. Check finite probability roundoff before evaluating training loss."""

import json

import torch
from rtm_repair_memodaydory_weaverbird import (
    CASES,
    COMPARE,
    Ensemble,
    evaluate_models,
    f,
    h,
    m,
    revision,
    s,
    trust,
    w,
)
from torch.nn import functional as F

SEEDS = range(31501001, 31501009)


def training_probability(p):
    tol = 1e-12
    assert torch.isfinite(p).all() and p.min() >= -tol and p.max() <= 1 + tol
    return p.clamp(tol, 1 - tol)


def train(seed, model, config):
    torch.manual_seed(seed)
    net = Ensemble(model)
    d, _, _, _, t = h.draw(seed + 100, 12288, config.world, config.a, config.b)
    x, y = h.anchors(seed + 200, 4096, config.world, config.a)
    x = x.reshape(-1, 8)
    y = (y.flatten() + 1) / 2
    opt = torch.optim.Adam(net.parameters(), lr=0.015)
    for i in range(96):
        idx = slice(i * 128, (i + 1) * 128)
        part = m.Input(*(v[idx] for v in d))
        sl = slice(i * len(x) // 96, (i + 1) * len(x) // 96)
        opt.zero_grad(set_to_none=True)
        g = net.general(x[sl])
        a = net(part, model.law)
        loss = F.binary_cross_entropy(
            training_probability(a), t.y[idx].expand_as(a)
        ) + F.binary_cross_entropy(training_probability(g), y[sl, None].expand_as(g))
        loss.backward()
        opt.step()
    assert torch.equal(net.axes()[0, 0], model.vec[0])
    return net.eval()


def run(seed, kind, success):
    config = w.design(seed, kind)
    x, y = h.anchors(seed + 100, 8, config.world, config.a)
    anchor = (x * y[..., None]).mean((0, 1))
    bank = w.calibration(seed + 1000, config)
    earlier = f.slice_batch(bank, slice(0, 7168))
    base = f.base_fit(earlier, anchor)
    probe = f.force(seed + 2000, config, 1024, 1, success)
    candidate, diff = trust(base, earlier, probe)
    nets = {
        "contrast": candidate,
        "natural": f.base_fit(bank, anchor),
        "ignore": base,
        "always": f.update(base, probe, 1, "always")[0],
        "fixed": f.update(base, probe, 1)[0],
    }
    net = train(seed + 3000, candidate, config)
    support = w.target(seed + 4000, config, kind)[0]
    d, t, normal, _ = w.target(seed + 5000, config, kind)
    preds = {}
    err = 0.0
    for k, mod in nets.items():
        new = f.adapt(support, mod)
        preds[k], _, raw, e = w.report(new, d, normal[0])
        err = max(err, h.verify(preds[k], raw), e)
    fresh = f.adapt(support, candidate)
    trained = evaluate_models(net, fresh, d, t, normal)
    check, clean, bad, changes = revision(base, earlier, probe, support, d)
    assert check == diff
    err = max(err, h.verify(clean, preds["contrast"]))
    grades = s.grade(
        {k: v.view(-1, 2) for k, v in preds.items()},
        {"contrast": bad.view(-1, 2)},
        t.y.view(-1, 2),
        err,
        "contrast",
    )
    return {
        **grades,
        "models": trained,
        "diff": diff,
        "changes": changes,
        "active": int(diff >= 0.125),
    }


def wiring(seed):
    return {
        "seed": seed,
        "rows": {
            k: run(seed + 10000 * i, *spec) for i, (k, spec) in enumerate(CASES.items())
        },
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {}
    for k in CASES:
        rows = [z["rows"][k] for z in wires]
        test[k] = {
            **s.summary(rows, "contrast"),
            "models": {
                name: {
                    task: s.summary([v["models"][name][task] for v in rows], name)
                    for task in ("tool", "general")
                }
                for name in COMPARE
            },
            "changes": sum(r["changes"] for r in rows),
            "active": sum(r["active"] for r in rows),
        }
    gain = all(s.robust(test[k], "fixed") for k in ("half", "quarter"))
    keep = all(
        test[k]["arms"]["natural"]["single"]["delta"] >= -0.005 * test[k]["n"]
        for k in ("usual", "rare")
    )
    training = {}
    for name in COMPARE:
        results = [z["models"][name] for z in test.values()]
        plain = all(
            r["general"]["arms"]["start"]["single"]["delta"]
            >= -0.005 * r["general"]["n"]
            for r in results
        )
        wins = {
            k: all(s.robust(r["tool"], k) for r in results)
            for k in results[0]["tool"]["arms"]
            if k != name
        }
        training[name] = {
            "general": plain,
            "beats": wins,
            "candidate": plain and all(wins.values()),
        }
    return {
        "wires": wires,
        "test": test,
        "restored": True,
        "training": training,
        "gain": gain,
        "keep": keep,
        "passed": keep and gain and not test["ignored"]["active"],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
