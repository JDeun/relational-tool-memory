"""R5319–5320. Transfer the frozen within-attention intervention to Gemma."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_routed_transfer as prior
import torch

from research.runtime.rtm_attention_strength import confidence, modulate

pred = prior.pred
INPUT = pred.ROOT / "rtm-autoresearch-5319-strength-input.npz"
RESULT = pred.ROOT / "rtm-autoresearch-5320-strength-gemma.npz"
LOCK = "cd2c086019673112625436fa352372b0df73e4408ee17a2d04487c246827b6ab"
OLD = "4b5b3e7c5c2c6dbc6af356b1f1555ada8f52a78d61729fc95cf6fe77a20ea7fb"


def transform(x, w):
    rows = torch.from_numpy(x)
    s = confidence(rows)
    changed = rows.clone()
    changed[:, 1] *= s[:, None]
    error = 0.0
    for matrix in torch.from_numpy(w):
        original = pred.model.write(rows, matrix)
        expected = modulate(original, s)
        actual = pred.model.write(changed, matrix)
        torch.testing.assert_close(actual[:, :, 0], original[:, :, 0], atol=0, rtol=0)
        error = max(error, float((expected - actual).abs().max()))
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
    return changed.numpy(), s.numpy(), error


def build():
    assert pred.sha(prior.INPUT) == LOCK
    with np.load(prior.INPUT) as ar:
        x, w, weights = ar["x"], ar["w"], ar["weights"]
    assert x.shape == (29283, 2, 8)
    np.testing.assert_array_equal(weights, pred.locks()[1])
    changed, s, err = transform(x, w)
    probe = np.linspace(0, len(x) - 1, 48, dtype=int)
    combined = np.concatenate((changed, x[probe]))
    assert len(np.unique(combined, axis=0)) == len(combined)
    return {"x": combined, "w": w, "weights": weights}, s, probe, err


def compare(y, old, s, probe):
    assert not y[:, 1].any()
    errors = [
        float(abs(y[:, :, len(s) :] - old[:, :, probe]).max()),
        float(abs(y[:, 2, : len(s)] - old[:, 2] * s[None, :, None]).max()),
    ]
    assert np.isfinite(errors).all() and max(errors) < 1e-8, errors
    return errors


def verify(path=RESULT):
    assert path.name == RESULT.name and pred.sha(prior.RESULT) == OLD
    data, s, probe, err = build()
    with np.load(INPUT) as ar:
        assert set(ar.files) == set(data)
        for key, value in data.items():
            np.testing.assert_array_equal(ar[key], value)
    export = prior.prior.export
    port = export.port
    with (
        patch.dict(port.port.FILES, {export.MODEL: "5320-strength-gemma"}),
        patch.object(port, "INPUT", pred.sha(INPUT)),
    ):
        scores, meta = port.read(export.MODEL, data, path.parent)
    with np.load(path) as ar, np.load(prior.RESULT) as original:
        errors = compare(ar["scores"], original["scores"], s, probe)
    return scores[:, :, : len(s)], dict(
        meta, projection=err, probeError=errors[0], linearError=errors[1]
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", action="store_true")
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.export:
        assert not INPUT.exists()
        data, _, _, error = build()
        pred.model.save(INPUT, data)
        print("rows", len(data["x"]), "projection error", error)
    else:
        print(verify(args.verify)[1])
