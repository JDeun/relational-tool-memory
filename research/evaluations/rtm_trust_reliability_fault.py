"""R1660. Blind a reader to a transient fault, then test two explicit repair paths."""

import numpy as np
import rtm_trust_reliability as trial
import torch

LOCK = "f5391a376677448c711c96b223ef913cf0fad47c699ae5a985cd58d61bd162d1"
seal, mix = trial.seal, trial.mix
PATH = seal.root / "rtm-autoresearch-1660-fault.npz"
CONDITIONS = ("clean", "constant", "fault", "fault_constant", "reset", "replay")
START, STOP = 16, 40


def repair(z, q, bad, idx, values):
    assert np.all((idx >= 0) & (idx < STOP))
    edited = bad.copy()
    edited[:, idx] = values
    return trial.audit(z, q, edited)[:2]


def simulate(z, q, signal):
    raw = signal.reshape(q.shape)
    corrupted = raw.copy()
    corrupted[:, START:STOP] *= -1
    clean, w, _ = trial.audit(z, q, raw)
    bad, v, _ = trial.audit(z, q, corrupted)
    np.testing.assert_array_equal(v[:, : START + 1], w[:, : START + 1])
    np.testing.assert_array_equal(clean["audit"][:, :START], bad["audit"][:, :START])
    np.testing.assert_array_equal(
        clean["constant"][:, :START], bad["constant"][:, :START]
    )
    np.testing.assert_array_equal(
        clean["constant"][:, STOP:], bad["constant"][:, STOP:]
    )
    # Start the suffix in the initial state, with no previous signal to validate.
    suffix = corrupted[:, STOP - 1 :].copy()
    suffix[:, 0] = 0
    reset, r, _ = trial.audit(z[:, STOP - 1 :], q[:, STOP - 1 :], suffix)
    idx = np.arange(START, STOP)
    corrected, c = repair(z, q, corrupted, idx, raw[:, idx])
    np.testing.assert_array_equal(corrected["audit"], clean["audit"])
    np.testing.assert_array_equal(c, w)

    def stitch(a, b):
        return np.concatenate([a[:, :STOP], b], axis=1)

    p = np.stack(
        [
            clean["audit"],
            clean["constant"],
            bad["audit"],
            bad["constant"],
            stitch(bad["audit"], reset["audit"][:, 1:]),
            stitch(bad["audit"], corrected["audit"][:, STOP:]),
        ]
    )
    weights = np.stack([w, v, stitch(v, r[:, 1:]), stitch(v, c[:, STOP:])])
    np.testing.assert_allclose(
        weights[2, :, STOP],
        np.broadcast_to(trial.START, (len(q), 3)),
        atol=1e-15,
        rtol=0,
    )
    return p, weights


def prepare():
    assert seal.sha(trial.PATH) == LOCK
    items, _, key = seal.load()
    signals = mix.signals(np.array([e["x"] for e in items]), items)
    z, q, error = trial.extract(items)
    preds = []
    gates = []
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == key and list(signals) == f["readers"].tolist()
        np.testing.assert_array_equal(q, f["q"])
        assert error == float(f["splitError"])
        original = f["forecasts"]
        weights = f["weights"]
        for j, sig in enumerate(signals.values()):
            p, w = simulate(z, q, sig["residual"])
            np.testing.assert_array_equal(p[:2], original[j, :2])
            np.testing.assert_array_equal(w[0], weights[j])
            preds.append(p)
            gates.append(w)
    return {
        "forecasts": np.stack(preds),
        "weights": np.stack(gates),
        "readers": np.array(list(signals)),
        "conditions": np.array(CONDITIONS),
        "weightNames": np.array(["clean", "fault", "reset", "replay"]),
        "source": np.array(key),
        "parent": np.array(LOCK),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        assert set(doc) == set(f.files)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(seal.sha(PATH))
