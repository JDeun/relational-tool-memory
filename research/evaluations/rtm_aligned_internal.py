"""R983. Compare same-request updates with R912 and all R982 controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_aligned_score as aligned
import rtm_cause_mixture_internal as engine
import torch

b, direct, root = aligned.b, aligned.direct, aligned.controls.root


def compare(folder, model, joint, controls):
    expected = b.fresh.read(root / f"rtm-autoresearch-903-{model}.json.gz")["report"]
    old = root / f"rtm-autoresearch-912-{model}.json.gz"
    reference = json.loads((root / f"rtm-autoresearch-912-{model}.json").read_bytes())
    assert b.decoder.sha256_file(old) == reference["sha256"]
    earlier, ok, _ = engine.validate(b.fresh.read(old), model, expected)
    assert ok and reference["valid"]
    path = folder / f"r983-{model}.json.gz"
    proof = b.fresh.read(path)
    scores, valid, preserved = engine.validate(proof, model, expected, run=983)
    np.testing.assert_allclose(
        direct.forecast(joint, np.zeros_like(scores)),
        controls["removed"],
        atol=1e-12,
        rtol=0,
    )
    pair = controls | {
        "adjacentInternal": direct.forecast(joint, earlier),
        "alignedInternal": direct.forecast(joint, scores),
    }
    result = aligned.evaluate(pair, ("alignedInternal",))["alignedInternal"]
    for k, row in result["panels"].items():
        np.testing.assert_allclose(
            row["brier"] + row["margins"]["adjacentInternal"],
            reference["panels"][str(k)]["brier"],
            atol=1e-12,
            rtol=0,
        )
    return result | {
        "pass": result["pass"] and valid,
        "valid": valid,
        "ordinary": preserved,
        "sha256": b.decoder.sha256_file(path),
        "reference": reference["sha256"],
        **{k: proof[k] for k in ("checks", "trainSeconds", "readSeconds", "peakBytes")},
    }


def report(folder):
    data, controls = aligned.verify()
    assert engine.train.validate_inputs(data) == (983, aligned.INPUT)
    joint = np.asarray([r["x"] for r in data["sets"][4:]]).reshape(3, 128, 64, 3, 2)
    models = {
        model: compare(folder, model, joint, controls)
        for model in engine.full.score.MODELS
    }
    return {
        "run": 983,
        "inputs": aligned.INPUT,
        "controls": aligned.PRED,
        "newTargets": 0,
        "heldTargets": controls["removed"].size,
        "models": models,
        "pass": all(row["pass"] for row in models.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    b.decoder.print_report(report(parser.parse_args().folder))
