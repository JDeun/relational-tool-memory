"""R837. Defer second receipt checks by two requests at a fixed verification budget."""

import argparse
from pathlib import Path

import numpy as np
import rtm_pair_update as update
import torch

second, study, b, ROOT = update.second, update.study, update.b, update.ROOT


def collect(v, weights):
    arc = update.read(v)
    s = arc["sealed"]
    with second.audit.rep.activate(v):
        x = study.probe.pilot.build(weights, s["data"]["groups"])[0, :, :, :8]
        y = study.run.outcomes(arc)[:, :8]
    sealed = np.array([r[1] for r in s["rows"]]).reshape(2, 32, 4, 16)[0]
    np.testing.assert_allclose(x[:, :, 0], sealed, atol=1e-10, rtol=0)
    x[:, :, 0] = sealed
    flags = np.array(s["flags"], bool)
    p = np.stack([second.conditional(x[:, :, i], flags)[0] for i in range(8)], 2)
    np.testing.assert_allclose(p, s["predictions"]["checked"], atol=1e-10, rtol=0)
    return {
        "seal": arc["seal"],
        "x": x.tolist(),
        "flags": flags.tolist(),
        "first": s["actions"]["qwen-2b"]["value"],
        "p": s["predictions"],
        "y": y.tolist(),
        "novel": s["data"]["novel"],
    }


def evaluate(v, data):
    x = np.asarray(data["x"])
    flags = np.asarray(data["flags"], bool)
    scores = {k: second.conditional(x[:, :, i], flags)[1]["uncertainty"] for k, i in (("fixed", 0), ("late", 2))}
    first = np.asarray(data["first"])
    y = np.asarray(data["y"])[:, None, :, None]
    loss = ((np.asarray(data["p"]["checked"]) - y) ** 2).transpose(0, 1, 3, 2)
    full = (np.asarray(data["p"]["both"]) - y[..., 0]) ** 2
    result = {k: np.full_like(full, np.nan) for k in ("immediate", "fixed", "late")}
    for block, schedule in enumerate(second.half.schedules()[v]):
        for cfg in schedule:
            idx = second.SLOT + 8 * block, cfg
            rows = second.expected(first[idx], {k: a[idx] for k, a in scores.items()}, loss[idx], full[idx])
            result["immediate"][idx] = rows["fixed"]
            prefix = (first[idx][..., None] * loss[idx]).sum(1)[:, :2]
            for k, a in rows.items():
                result[k][idx] = np.concatenate([prefix, a[:, 2:]], -1)
    np.testing.assert_array_equal(result["fixed"][:, :, :2], result["late"][:, :, :2])
    np.testing.assert_array_equal(result["immediate"][:, :, 2:], result["fixed"][:, :, 2:])
    assert all(np.isfinite(m).all() for m in result.values())
    return result, np.asarray(data["novel"], bool)


def score(data):
    results = [evaluate(v, data[str(v)]) for v in update.TEST]
    stats = {}
    for k in results[0][0]:
        a = np.stack([r[k] for r, n in results])
        block = np.stack([r[k] - r["late"] for r, n in results]).reshape(4, 4, 8, -1).mean((2, 3))
        stats[k] = {
            "brier": float(a.mean()),
            "prefix": float(a[:, :, :, :2].mean()),
            "remaining": float(a[:, :, :, 2:].mean()),
            "novel": float(np.mean([r[k][n].mean() for r, n in results])),
            "lateGain": float(block.mean()),
            "bounds": second.audit.bootstrap(block),
            "byFamily": block.mean(1).tolist(),
        }
    ref = second.summary([second.evaluate(v) for v in update.TEST])
    assert abs(ref["scores"]["uncertainty"]["brier"] - stats["immediate"]["brier"]) < 1e-12
    now = stats["immediate"]
    ok = (
        min(now["lateGain"], stats["fixed"]["lateGain"]) >= 0.0005
        and now["bounds"][0] > 0
        and now["novel"] >= stats["late"]["novel"]
    )
    return {"run": 837, "newTargets": 0, "stats": stats, "advance": ok}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    data = {str(v): collect(v, weights) for v in update.TEST}
    report = score(data)
    b.fresh.write(args.output, data)
    b.decoder.print_report(report | {"sha256": b.decoder.sha256_file(args.output)})
