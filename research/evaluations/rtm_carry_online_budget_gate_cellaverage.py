"""R5194. Compare live memory with its training-only mean action distribution."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_cellfit as model
import rtm_carry_online_budget_gate_cellswap as prev
import torch

REG = "aada1fa43f3dc79fb7d97266cf3c45fa166a587e"
cross = model.cross
basis = prev.basis
fit = model.fit
NAMES = ("live", "average", "liveMiddle", "liveLate")


def histogram(reads, cuts):
    counts = torch.zeros(108, dtype=torch.long)
    for state, signal in reads:
        code = prev.gate.index(signal, cuts[state // 4])
        assert code.shape == (len(state), 5)
        counts += torch.bincount((9 * state[:, None] + code).flatten(), minlength=108)
    return counts.reshape(12, 9)


def tables(x, counts):
    row = counts.sum(-1, keepdim=True)
    hist = counts.to(x.dtype) / row.clamp_min(1)
    hist[row.flatten() == 0, 4] = 1.0
    assert (hist.sum(1) - 1).abs().max() < 1e-14
    avg = (x * hist.repeat(2, 1)[..., None]).sum(1, keepdim=True).expand_as(x)
    phase = (torch.arange(24) % 12 // 4)[:, None, None]
    return {
        "live": x,
        "average": avg,
        "liveMiddle": torch.where(phase == 1, x, avg),
        "liveLate": torch.where(phase == 2, x, avg),
    }


def evaluate(held, panel, a, mode, cuts, plans, expected):
    raw = {}
    err = 0.0
    for name, z in plans.items():
        val = 4 * fit.witness.evaluate([held], z)
        actual = fit.runtime(panel, a, mode, cuts, z, True, model.prior.factory)
        err = max(err, float((val - actual).abs().max()))
        if name == "average":
            zero = fit.runtime(panel, a, "off", cuts, z, True, model.prior.factory)
            assert torch.equal(zero, actual)
        raw[name] = val
    err = max(err, float((raw["live"] - val.new_tensor(expected)).abs().max()))
    gap = raw["live"] + raw["average"] - raw["liveMiddle"] - raw["liveLate"]
    err = max(err, float(gap.abs().max()))
    assert err < 1e-12
    return {k: v.tolist() for k, v in raw.items()}, err


@torch.no_grad()
def report(folder):
    path = basis.t.path("5191-gate-cellfit.json")
    assert basis.t.sha(path) == prev.LOCK
    source = json.loads(path.read_text())
    old = model.ray.source("5186-gate-maskfit")
    meta, panels, expanded = cross.load(folder)
    assert (
        source["keys"]
        == old["keys"]
        == [f"R{v}/{k}" for v in meta["series"] for k in meta["keys"]]
    )
    main = np.array([k.endswith("/all") for k in source["keys"]])
    results = {}
    for a, arm in enumerate(cross.ARMS):
        results[arm] = {}
        for mode in ("internal", "direct"):
            entries = old["results"][arm]["records"]["after"][mode]
            records = source["results"][arm]["records"][mode]
            reads = model.study.masked(panels, a, mode, 6)
            counts = []
            raw = []
            errors = []
            for h, r in enumerate(entries):
                assert r["test"] == list(range(4 * h, 4 * h + 4))
                assert r["fit"] == [j for j in range(12) if j // 4 != h]
                key = r["certificate"]
                assert records[h]["certificate"] == key
                x = fit.witness.point(old["certificates"][key]["point"], 24, 9)
                z = model.mix(x, source["training"][key]["fractions"])
                cuts = x.new_tensor(r["cuts"])
                count = histogram([reads[i] for i in r["fit"]], cuts)
                counts.append(count.tolist())
                plans = tables(z, count)
                for i in r["test"]:
                    held = cross.support.cells(expanded[i], reads[i], cuts)
                    out, error = evaluate(
                        held,
                        expanded[i],
                        a,
                        mode,
                        cuts,
                        plans,
                        records[h]["scores"][i % 4],
                    )
                    raw.append(out)
                    errors.append(error)
            scores = {
                k: np.array([q[k] for q in raw]).reshape(3, 4, 24).mean(1).ravel()
                for k in NAMES
            }
            assert (
                np.max(abs(scores["live"] - source["results"][arm]["means"][mode]))
                < 1e-12
            )
            means = {k: v[main].reshape(3, 4).mean(1) for k, v in scores.items()}
            results[arm][mode] = {
                "counts": counts,
                "scores": raw,
                "error": max(errors),
                "means": {k: v.tolist() for k, v in means.items()},
                "wins": int(
                    np.sum(scores["live"][main] > scores["average"][main] + 1e-14)
                ),
                "losses": {
                    k: int((v[~main] < -1e-14).sum()) for k, v in scores.items()
                },
                "worst": {k: float(max(0, -v[~main].min())) for k, v in scores.items()},
            }
    return {
        "run": 5194,
        "registration": REG,
        "source": prev.LOCK,
        "keys": source["keys"],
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
