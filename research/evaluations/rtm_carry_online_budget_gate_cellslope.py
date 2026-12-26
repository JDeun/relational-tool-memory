"""R5195. Decompose live memory gains about the training mean into slope and curvature."""

import argparse
import json
from pathlib import Path

import rtm_carry_online_budget_gate_cellaverage as avg
import torch

REG = "db10c66679ba51b926c96fa66a9ffb7ebcce5d31"
LOCK = "eeeba25f3e6e8f59ad8f6f76d2e9d57e197de326244c10a292a4b4a668b28d17"
model, fit = avg.model, avg.fit
NAMES = ("liveMiddle", "liveLate")


def best(d, v):
    assert torch.isfinite(d).all() and torch.isfinite(v).all() and v.min() >= -1e-14
    denom = torch.where(v > 0, 2 * v, 1.0)
    t = torch.where(v > 0, (d / denom).clamp(0, 1), (d > v).to(d.dtype))
    return t, t * (d - t * v)


def interpolate(plans, weights):
    base = plans["average"]
    return base + sum(
        t * (plans[k] - base) for k, t in zip(NAMES, weights, strict=True)
    )


def analyze(batch, main):
    def values(z):
        return torch.stack([4 * fit.witness.evaluate([p], z) for p in parts])

    parts, plans, rt, ref = batch
    base = values(plans["average"])
    end = values(plans["live"])
    err = max(
        float((val - base.new_tensor([r[k] for r in ref])).abs().max())
        for k, val in (("average", base), ("live", end))
    )
    d = []
    v = []
    for k in NAMES:
        full = values(plans[k])
        half = values((plans["average"] + plans[k]) / 2)
        err = max(err, float((full - base.new_tensor([r[k] for r in ref])).abs().max()))
        bend = 4 * (half - (full + base) / 2)
        d.append(full - base + bend)
        v.append(bend)
    d, v = torch.stack(d, -1), torch.stack(v, -1)
    assert v.min() >= -1e-14

    def predict(t):
        return base + ((d - v * t) * t).sum(-1)

    D, V = [a[:, main].mean((0, 1)) for a in (d, v)]
    single, gs = best(D.sum(), V.sum())
    split, gp = best(D, V)
    assert gp.sum() + 1e-14 >= gs
    for t in (split, single.expand(2), base.new_full((2,), 0.1)):
        err = max(err, float((values(interpolate(plans, t)) - predict(t)).abs().max()))
    err = max(
        err,
        float((rt - predict(0.1)).abs().max()),
        float((end - predict(1.0)).abs().max()),
    )
    assert err < 1e-12
    start = float(base[:, main].mean())
    ten = float(rt[:, main].mean())
    return {
        "error": err,
        "base": start,
        "ten": ten,
        "tenScores": rt.tolist(),
        "d": d.tolist(),
        "v": v.tolist(),
        "slope": D.tolist(),
        "curvature": V.tolist(),
        "common": float(single),
        "bestCommon": start + float(gs),
        "separate": split.tolist(),
        "bestSeparate": start + float(gp.sum()),
    }


@torch.no_grad()
def report(folder):
    p = avg.basis.t.path("5194-gate-cellaverage.json")
    source = avg.basis.t.path("5191-gate-cellfit.json")
    assert avg.basis.t.sha(p) == LOCK and avg.basis.t.sha(source) == avg.prev.LOCK
    ref = json.loads(p.read_text())
    doc = json.loads(source.read_text())
    old = model.ray.source("5186-gate-maskfit")
    meta, panels, expanded = avg.cross.load(folder)
    assert ref["keys"] == doc["keys"] == old["keys"] and ref["registration"] == avg.REG
    main = torch.tensor([k.endswith("/all") for k in meta["keys"]])
    results = {}
    for a, arm in enumerate(avg.cross.ARMS):
        results[arm] = {}
        for mode in ("internal", "direct"):
            entries = old["results"][arm]["records"]["after"][mode]
            older = ref["results"][arm][mode]
            reads = model.study.masked(panels, a, mode, 6)
            items = []
            for h, r in enumerate(entries):
                key = r["certificate"]
                x = fit.witness.point(old["certificates"][key]["point"], 24, 9)
                z = model.mix(x, doc["training"][key]["fractions"])
                cuts = x.new_tensor(r["cuts"])
                counts = avg.histogram([reads[i] for i in r["fit"]], cuts)
                assert counts.tolist() == older["counts"][h] and r["test"] == list(
                    range(h * 4, h * 4 + 4)
                )
                plans = avg.tables(z, counts)
                ten = interpolate(plans, [0.1, 0.1])
                parts = [
                    avg.cross.support.cells(expanded[i], reads[i], cuts)
                    for i in r["test"]
                ]
                rt = torch.stack(
                    [
                        fit.runtime(
                            expanded[i], a, mode, cuts, ten, True, model.prior.factory
                        )
                        for i in r["test"]
                    ]
                )
                samples = [older["scores"][i] for i in r["test"]]
                items.append(analyze((parts, plans, rt, samples), main))
            results[arm][mode] = items
    odds = doc["results"][avg.cross.ARMS[0]]["averages"]["odds"]
    return {
        "run": 5195,
        "registration": REG,
        "source": LOCK,
        "keys": ref["keys"],
        "odds": odds,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(report(parser.parse_args().folder), sort_keys=True, allow_nan=False)
    )
