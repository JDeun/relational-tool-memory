"""R1870. Let a frozen reader choose between retaining and masking the last check."""

import sys

import numpy as np
import rtm_carry_probe_return_bound as limits
import rtm_carry_rollout_transfer_score as transfer
import torch

study = limits.previous
PATH = study.trial.PATH.with_name("rtm-autoresearch-1870-projection.npz")
READERS = (*transfer.models, "linear", "bilinear")


def options(p, q, reader, later):
    lo, hi = np.minimum(p, q), np.maximum(p, q)

    def clip(h):
        return np.where(later, np.clip(h, lo, hi), p)

    h = reader["cause"]
    result = {k: clip(reader[k]) for k in transfer.modes}
    result["raw"] = np.where(later, h, p)
    result["reverse"] = clip(2 * p - h)
    result["nearest"] = np.where(later & (abs(h - q) < abs(h - p)), q, p)
    return result


def build(baselines, lag, readouts):
    p, q = baselines[[0, -1]]
    later = lag > 0
    predictions = dict(zip(study.trial.NAMES, baselines, strict=True))
    for name in READERS:
        signals = {k: readouts[name + "_" + k] for k in transfer.modes}
        rules = options(p, q, signals, later)
        for k, v in rules.items():
            np.testing.assert_array_equal(v[~later], p[~later])
            if k != "raw":
                assert ((v >= np.minimum(p, q)) & (v <= np.maximum(p, q))).all()
            predictions[name + "_" + k] = v
    assert len(predictions) == 36
    return predictions


def prepare(lock):
    _, internal, methods, off, _, hit = transfer.read(lock)
    baselines, _, lag = study.load(limits.LOCK)
    np.testing.assert_allclose(off, baselines[0], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(lag == 0, hit)
    predictions = build(baselines, lag, internal | methods)
    return {
        "names": np.array(list(predictions)),
        "p": np.stack(list(predictions.values())),
        "source": np.array(lock),
        "baseline": np.array(limits.LOCK),
        "lag": lag,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare(sys.argv[1])
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(study.prev.b.decoder.sha256_file(PATH))
