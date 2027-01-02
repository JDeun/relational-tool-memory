"""GADOLINIUM. Test frozen writes on longer histories under both drift directions."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_tantalum as ta
import torch

DT = ta.DT
OLD = 5
M = 7
N = 16384
BATCH = 512


def posterior(x):
    ut, vtk, vtd, uth, uvd, h, t = x.unbind(-1)
    norm = 1 + 0.75 * ut * vtk / t.square()
    return torch.stack(
        (
            (ut + 0.75 * vtk) / norm,
            (vtd + 0.75 * uth) / norm,
            (uvd + 0.75 * h) / norm,
            t,
        ),
        1,
    )


def signs(z):
    return torch.where(z >= 0, 1, -1)


@torch.no_grad()
def forecast(frames, models, obs, old, m):
    # Hide targets and realized regime identifiers from every prediction route.
    xs = {
        key: ta.br.features(obs, old, m, key)
        for key in ("matched", "trust", "shift", "ignore", "reverse")
    }
    z = xs["matched"]

    def apply(key, data, mode="literal"):
        return torch.cat(
            [
                ta.predict(frames, key, chunk, models[key], mode)
                for chunk in data.split(BATCH)
            ]
        )

    scores = {key: apply(key, z) for key in models}
    for key in ("site0", "site2", "site4"):
        scores[key + "_exact"] = apply(key, z, "direct")
    for key in ("trust", "shift", "ignore", "reverse"):
        scores[key] = apply("site4", xs[key])
    scores["off"] = apply("site4", torch.zeros_like(z))
    scores["analytic"] = posterior(z)
    scores["analytic_shift"] = posterior(xs["shift"])
    scores["analytic_ignore"] = posterior(xs["ignore"])
    scores["analytic_trust"] = posterior(xs["trust"])
    return scores


def measures(scores, y, reference):
    out = signs(scores)
    good = out == y
    joint = good.all(1)
    ref_joint = reference.all(1)
    fixes = (good & ~reference).sum(1)
    losses = (~good & reference).sum(1)
    per_case = fixes - losses
    return {
        "rows": len(y),
        "hit": int(good.sum()),
        "qhit": good.sum(0).tolist(),
        "joint": int(joint.sum()),
        "invalid": int((out[:, 0] * out[:, 1] != out[:, 2]).sum()),
        "squared": float((scores - y).square().mean()),
        "fixed": int(fixes.sum()),
        "lost": int(losses.sum()),
        "fixed_joint": int((joint & ~ref_joint).sum()),
        "lost_joint": int((~joint & ref_joint).sum()),
        "loo_min_delta": int(per_case.sum() - per_case.max()),
        "wins": int((per_case > 0).sum()),
        "losses": int((per_case < 0).sum()),
    }


def audit(row):
    seed = row["seed"]
    models = {k: torch.tensor(v["weights"], dtype=DT) for k, v in row["models"].items()}
    obs, y, world = ta.br.generate(seed + 100, N, OLD, M)
    frames = ta.encode(seed)
    scores = forecast(frames, models, obs, OLD, M)
    errors = {}
    for key in ("site0", "site2", "site4"):
        x, z = scores[key], scores[key + "_exact"]
        errors[key] = {
            "max": float((x - z).abs().max()),
            "bits": int((signs(x) != signs(z)).sum()),
        }
    ref = signs(scores["site4"]) == y
    masks = {"all": torch.ones(len(y), dtype=torch.bool)}
    for a in (-1, 1):
        for b in (-1, 1):
            masks[f"{a},{b}"] = (world[:, 0] == a) & (world[:, 1] == b)
    assert sum(int(v.sum()) for v in masks.values()) == 2 * N
    results = {
        label: {k: measures(z[mask], y[mask], ref[mask]) for k, z in scores.items()}
        for label, mask in masks.items()
    }
    return {
        "seed": seed,
        "test": seed + 100,
        "n": N,
        "errors": errors,
        "scores": results,
    }


if __name__ == "__main__":
    ta.tb.t.setup()
    trained = json.loads(Path(sys.argv[1]).read_text())
    assert [row["seed"] for row in trained] == list(ta.SEEDS)
    print(json.dumps([audit(row) for row in trained], sort_keys=True, allow_nan=False))
