"""R1124–25. Paired effects of correction direction, size and nonlinear score residual."""

import argparse
from pathlib import Path

import numpy as np
import rtm_timing_swap as study
import torch

guard = study.guard
score, b = guard.score, study.b
LOCK = "6079ca0c8a3f53d1e07d5c857a0d7a8e8b0ab28b4285d80760d80f8426ef266d"


def contributions(base, a, both_b, joint):
    first = ((base - a) + (both_b - joint)) / 2
    second = ((base - both_b) + (a - joint)) / 2
    np.testing.assert_allclose(first + second, base - joint, atol=1e-12, rtol=0)
    return first, second


def summary(delta, t, phase):
    assert delta.shape == (3, 128, 64)
    indices = (
        np.arange(4)[None, :, None],
        np.random.default_rng(90801).integers(4, size=(50000, 4, 4)),
    )
    rows = {}
    for k, d in zip(score.direct.phases.IDS, delta, strict=True):
        blocks = d.reshape(4, 4, -1).mean(-1)
        bounds = np.quantile(blocks[indices].mean((1, 2)), [0.025, 0.975])
        rows[k] = {
            "gain": float(d.mean()),
            "bounds": bounds.tolist(),
            "blocks": blocks.tolist(),
        }
    masks = score.direct.phases.phase_masks(phase)
    return {
        "panels": rows,
        "mean": float(delta.mean()),
        "phases": score.direct.phases.gain_groups(
            np.zeros_like(delta), delta, t, masks
        ),
    }


def report(folder):
    doc = b.fresh.read(study.PATH)
    assert study.digest(doc) == LOCK and doc == study.prepare()
    limited = b.fresh.read(guard.PATH)
    assert study.digest(limited) == study.LIMIT and limited == guard.prepare()
    docs, shared, carried, individual, _, items = score.inputs(folder)
    _, y, t, phase, _ = items
    rows = {}
    for m in study.models:
        arms = score.controls_for(shared, carried, individual, docs, 1113, m)
        for extra in (limited, doc):
            score.include(arms, score.select(extra["predictions"], m))
        k = study.key(m)
        primary = k + "_direction"

        def loss(name, arms=arms):
            return (arms[name] - y) ** 2

        actual = loss(primary)
        direct = loss(study.PAIR + "_direction")
        off = loss("shape_prior_timing")
        mimic = loss(k + "_surrogate")
        residual = loss(k + "_residual")
        direction, size = contributions(
            direct, loss(k + "_sign"), loss(k + "_size"), actual
        )
        explained, remaining = contributions(off, mimic, residual, actual)
        changes = {
            "direction": direction,
            "size": size,
            "vsDirect": direct - actual,
            "imitation": explained,
            "remaining": remaining,
            "vsMimic": mimic - actual,
            "residualOnly": off - residual,
            "mimicOnly": off - mimic,
            "vsSaturation": loss(k + "_full") - actual,
        }
        effects = {n: summary(v, t, phase) for n, v in changes.items()}
        result = score.compare(arms, primary, *items)
        passed = all(
            row["gain"] >= 0.0005 and row["bounds"][0] > 0
            for row in effects["vsMimic"]["panels"].values()
        )
        rows[m] = {
            "effects": effects,
            "largerDirection": effects["direction"]["mean"] > effects["size"]["mean"],
            "originalWithExpandedControls": result,
            "beatsMimic": passed,
            "pass": passed and result["pass"] and docs[1112]["proofs"][m]["valid"],
        }
    return {
        "runs": [1124, 1125],
        "heldTargets": int(y.size),
        "newTargets": 0,
        "forecasts": LOCK,
        "models": rows,
        "directionLargerCount": sum(r["largerDirection"] for r in rows.values()),
        "pass": all(r["pass"] for r in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    b.decoder.print_report(report(parser.parse_args().folder))
