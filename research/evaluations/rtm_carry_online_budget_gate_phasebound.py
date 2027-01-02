"""R5190. Give each protected subset its own oracle fallback per decision phase."""

import argparse
import json
from pathlib import Path

import rtm_carry_online_budget_gate_fallback as fallback
import rtm_carry_online_budget_gate_raybound as ray
import torch

REG = "6bcf32531e50f92febf6e3c1a7e82701e4017432"
study = fallback.study
cross = study.cross
fit = study.fit


def maximize(start, linear, bend):
    assert torch.isfinite(torch.stack([start, linear, bend])).all()
    assert bend.min() >= -1e-14
    vertex = torch.where(
        bend > 0, linear / (2 * torch.where(bend > 0, bend, 1.0)), 0.0
    ).clamp(0, 1)
    t = torch.stack([torch.zeros_like(start), torch.ones_like(start), vertex])
    value = start + t * (linear - t * bend)
    best, idx = value.max(0)
    choice = t.gather(0, idx[None])[0]
    return choice, best.sum(-1)


def row_check(parts, x, t):
    result = x.new_zeros(24)
    for state, q, group, b, c in parts:
        r, k = group.T
        phase = state[r] % 12 // 4
        w = t[k, phase, None, None]
        prob = (1 - w) * (q[r] @ x[state[r]])
        prob[..., 4] += w.squeeze(-1)
        loss = study.basis.archive.fit.losses(prob, b, c)
        result.index_add_(0, k, -loss / 4)
    return result


def evaluate(parts, x, targets, ref):
    b, c = cross.support.aggregate(parts)

    def stages(t):
        z = fallback.mix(x, t).reshape(216, 5)
        gains = ((b - (c @ z[..., None]).squeeze(-1)) * z).sum(-1)
        return gains.reshape(24, 2, 3, 4, 9).sum((1, 3, 4))

    start, half, end = map(stages, (0.0, 0.5, 1.0))
    bend = 4 * (half - (start + end) / 2)
    linear = end - start + bend
    t, best = maximize(start, linear, bend)
    err = float((row_check(parts, x, t) - best).abs().max())
    for ratio, expected in ref:
        gain = (start + ratio * (linear - ratio * bend)).sum(-1)
        err = max(err, float((gain - x.new_tensor(expected)).abs().max()))
    assert err < 1e-12
    margin = best - targets
    return {
        "start": start.tolist(),
        "linear": linear.tolist(),
        "bend": bend.tolist(),
        "max": best.tolist(),
        "margin": margin.tolist(),
        "fractions": t.tolist(),
        "error": err,
        "blocked": torch.where(margin < -ray.LIMIT)[0].tolist(),
    }


def report(folder):
    old, new = map(ray.source, ray.LOCKS)
    meta, panels, expanded = cross.load(folder)
    keys = [f"R{v}/{k}" for v in meta["series"] for k in meta["keys"]]
    assert keys == new["keys"] == old["keys"]
    targets = [fit.witness.targets(panels[j : j + 4], meta["keys"]) for j in (0, 4, 8)]
    results = {}
    for a, arm in enumerate(cross.ARMS):
        reads = study.masked(panels, a, "internal", 6)
        results[arm] = []
        prev = old["results"][arm]
        entry = new["results"][arm]
        for h, r in enumerate(prev["records"]["after"]["internal"]):
            mix = entry["records"]["internal"][h]
            assert mix["certificate"] == r["certificate"]
            cert = old["certificates"][r["certificate"]]
            x = fit.witness.point(cert["point"], 24, 9)
            cuts = x.new_tensor(r["cuts"])
            parts = [
                cross.support.cells(expanded[i], reads[i], cuts) for i in r["test"]
            ]
            j = slice(h * 24, h * 24 + 24)
            ref = [
                (0.0, prev["after"]["means"]["internal"][j]),
                (0.5, entry["half"]["means"]["internal"][j]),
                (1.0, prev["after"]["means"]["odds"][j]),
                (mix["fraction"], entry["constrained"]["means"]["internal"][j]),
            ]
            results[arm].append(evaluate(parts, x, targets[h], ref))
    return {
        "run": 5190,
        "registration": REG,
        "sources": ray.LOCKS,
        "keys": keys,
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
