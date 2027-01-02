"""R993. Verify internal orientation, paired restoration and same-weight ablations."""

import argparse
from pathlib import Path

import numpy as np
import rtm_cause_mixture_internal as engine
import rtm_orientation_score as direct
import torch

update = direct.canonical.update
b, root = engine.b, engine.full.ROOT


def oriented(x, scores, sign, mode="both"):
    pred = update.forecast(x, scores, sign, mode)
    return pred.numpy().reshape(3, 128, 64)


def compare(model, folder, controls, x, u, y):
    report_id = b.fresh.read(root / f"rtm-autoresearch-903-{model}.json.gz")["report"]
    base = controls.copy()
    references = {}
    for run in [912, 983]:
        path = root / f"rtm-autoresearch-{run}-{model}.json.gz"
        proof = b.fresh.read(path)
        scores, ok, _ = engine.validate(proof, model, report_id, run=run)
        assert ok
        key = f"internal{run}"
        references[key] = b.decoder.sha256_file(path)
        base[key] = engine.direct.forecast(x.numpy().reshape(3, 128, 64, 3, 2), scores)
    path = folder / f"r993-{model}.json.gz"
    raw = b.fresh.read(path)
    s, valid, preserved = engine.validate(raw, model, report_id, run=993)
    assert raw["orientation"] == u.tolist()
    scores = torch.from_numpy(s).reshape(-1, 3)
    p = oriented(x, scores, u)
    error = float(abs(p + oriented(x.flip(-1), scores, -u) - 1).max())
    np.testing.assert_allclose(
        oriented(x, torch.zeros_like(scores), u), base["removed"], atol=1e-12, rtol=0
    )
    assert 0 <= p.min() <= p.max() <= 1
    ablations = {
        side: (
            ((oriented(x, scores, u, side) - y) ** 2 - (p - y) ** 2).mean((1, 2))
        ).tolist()
        for side in ("cause", "outcome")
    }
    base["canonicalInternal"] = p
    result = direct.aligned.evaluate(base, ("canonicalInternal",))["canonicalInternal"]
    return result | {
        "pass": result["pass"] and valid and error <= 1e-10,
        "valid": valid,
        "ordinary": preserved,
        "sha256": b.decoder.sha256_file(path),
        "references": references,
        "gainOverSingleBranch": ablations,
        "exchangeError": error,
        **{k: raw[k] for k in ("checks", "trainSeconds", "readSeconds", "peakBytes")},
    }


def report(folder):
    data, controls, _ = direct.verify()
    assert engine.train.validate_inputs(data) == (983, direct.aligned.INPUT)
    a, c = update.fit.inputs(data["sets"][4:], "cpu")
    prev, now, u = update.orient(a, c)
    reverse, flipped, v = update.orient(a.flip(-1), c.flip(-1))
    assert torch.equal(u, -v)
    for x, y in ((prev, reverse), (now, flipped)):
        assert torch.equal(x[u != 0], y[u != 0])
    _, mass, _, y, _, _ = engine.direct.load()
    x = torch.from_numpy(mass).reshape(-1, 3, 2)
    rows = {
        model: compare(model, folder, controls, x, u, y)
        for model in engine.full.score.MODELS
    }
    return {
        "run": 993,
        "inputs": direct.aligned.INPUT,
        "controls": direct.DIGEST,
        "heldTargets": y.size,
        "newTargets": 0,
        "models": rows,
        "pass": all(r["pass"] for r in rows.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    b.decoder.print_report(report(parser.parse_args().folder))
