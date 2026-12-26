"""R932. Bind R922 final matrices to new unlabeled inputs and audit paired reads."""

import argparse
from pathlib import Path

import numpy as np
import rtm_recheck_internal as internal
import rtm_recheck_transfer_inputs as inputs
import torch

b, trial = inputs.b, inputs.trial
MODELS = internal.MODELS


def prepare(folder, doc, held):
    data, x, prices, margins = internal.inputs()
    fixed = {}
    for model in MODELS:
        path = folder / f"r922-{model}.json.gz"
        proof = b.fresh.read(path)
        _, audit = internal.validate(proof, model, x, prices, margins)
        assert audit["valid"]
        fixed[model] = data["bridges"][model] | {
            "report": proof["report"],
            "matrix": proof["matrix"],
            "source": b.decoder.sha256_file(path),
        }
    return {"run": 932, "observations": trial.digest(doc), "held": held, "fixed": fixed}


def verify(proof, model, key, margins):
    assert proof["run"] == 932 and proof["inputs"] == key and proof["model"] == model
    values = np.asarray(proof["outputs"])
    assert values.shape == (3456, 3) and np.isfinite(values).all()
    assert values[:, :2].min() >= 0 and values[:, :2].max() <= 1
    zero, learned, residual = values.T
    np.testing.assert_allclose(learned - zero, residual, atol=1e-7, rtol=0)
    trace = proof["trace"]
    choices = internal.chronological(margins, trace)
    np.testing.assert_array_equal(choices, proof["pairs"])
    max_diff = float(max(abs(residual[idx] - v) for idx, v in trace))
    assert max_diff <= 1e-6
    full = np.full((128, 36), np.nan)
    full[:, inputs.learn.ACTIVE] = np.asarray(margins) + residual.reshape(128, 27)
    np.testing.assert_array_equal(choices, inputs.p.rank(full))
    return choices.tolist(), {
        "maxDelta": max_diff,
        "reads": len(trace),
        **{k: proof[k] for k in ("seconds", "prefixSeconds", "peakBytes")},
    }


def bundle(folder):
    doc, held = inputs.read()
    data = prepare(folder, doc, held)
    target = folder / "r932.json.gz"
    assert not target.exists()
    b.fresh.write(target, data)
    print(trial.digest(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    bundle(parser.parse_args().folder)
