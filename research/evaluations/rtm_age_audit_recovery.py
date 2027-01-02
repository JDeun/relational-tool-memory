"""R1535. Read the same four hypotheses with a per-history decaying peak."""

import numpy as np
import rtm_age_audit_joint_score as prior
import torch

j = prior.joint
seal = j.seal
PATH = seal.root / "rtm-autoresearch-1535-recovery.json.gz"
MODES = ("peak", "current", "frozen")


def gates(f):
    assert f.ndim == 2 and f.min() >= 0 and f.max() <= 1 + 1e-10
    peak = torch.zeros_like(f)
    last = torch.zeros_like(f[:, 0])
    for t in range(f.shape[1]):
        last = torch.maximum(last * 0.9, f[:, t])
        peak[:, t] = last
    current = f / (f + 0.01)
    relative = f / torch.where(peak > 0, peak, torch.ones_like(peak))
    return {
        "peak": current * relative,
        "current": current,
        "frozen": current * relative,
    }


def factors(q):
    return gates(q[:, 2:].sum((1, 2)).reshape(-1, 64))


def rebound(q, original):
    # Counterfactual replacement in one row of every history, then restore.
    x = q.reshape(-1, 64, 4, 2).clone()
    old = x[:, 31].clone()
    x[:, 31] = old[:, [3, 2, 1, 0]]
    changed = factors(x.flatten(0, 1))
    x[:, 31] = old
    restored = factors(x.flatten(0, 1))
    for m in MODES:
        assert torch.equal(changed[m][:, :31], original[m][:, :31])
        assert torch.equal(restored[m], original[m])
    return restored


def run():
    assert seal.sha(j.PATH) == prior.LOCK
    ref = j.b.fresh.read(j.PATH)
    rows, y = j.training()
    assert seal.digest(y.tolist()) == ref["targetDigest"]
    items, _, key = seal.load()
    assert key == ref["source"]
    _, pair, base, _ = seal.inputs()
    test = pair[1].tolist()
    q, h = j.masses(rows), j.masses(test)
    train, held = factors(q), factors(h)
    replay = rebound(h, held)
    weights, predictions, checks = {}, {}, {}
    for name, s, values, _ in j.signals(rows, test):
        fixed = ref["weights"][name + "_joint"]
        raw = values["residual"]
        old = seal.forecasts.expand(items, j.apply(h, raw, "joint", fixed))
        np.testing.assert_array_equal(old, ref["predictions"][name + "_joint"])
        for mode in MODES:
            token = name + "_" + mode
            params = (
                fixed if mode == "frozen" else j.fit(q, s, y, "joint", gate=train[mode])
            )
            weights[token] = params
            p = j.apply(h, raw, "joint", params, gate=held[mode])
            predictions[token] = seal.forecasts.expand(items, p).tolist()
            errors = {"first": float(abs(p[:, 0] - base[1, :, 0]).max())}
            for k in ("removed", "retracted", "currentOnly", "restored"):
                signal = values.get(k, raw if k == "restored" else np.zeros_like(raw))
                again = j.apply(h, signal, "joint", params, gate=replay[mode])
                errors[k] = float(
                    abs(again - (p if k == "restored" else base[1])).max()
                )
            checks[token] = errors
            assert max(errors.values()) <= 1e-6
    return {
        "run": 1535,
        "source": key,
        "parent": prior.LOCK,
        "weights": weights,
        "predictions": predictions,
        "checks": checks,
        "gates": {k: v.tolist() for k, v in held.items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = run()
    j.b.fresh.write(PATH, doc)
    print(seal.sha(PATH))
