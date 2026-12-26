"""R1734. Optimal one-stop policy with all target labels but no future errors."""

import json

import numpy as np
import rtm_trust_cause_early_score as study
import torch

early, seal = study.early, study.seal
REF = "0e6b064468f8ad4d7a3a88c3d1f522187b0601c76218a40fbeb9238ffb0fe196"


def solve(gain, mass):
    n, paths, steps = gain.shape
    assert paths == 2**steps and mass.shape == (paths,) and (mass > 0).all()
    decisions = []
    future = None
    for t in reversed(range(steps)):
        blocks = 2 ** (t + 1)
        v = gain[:, :, t].reshape(n, blocks, -1)
        assert abs(v - v[:, :, :1]).max() < 1e-11
        now = v[:, :, 0]
        if future is None:
            wait = np.full_like(now, -np.inf, dtype=float)
        else:
            p = mass.reshape(blocks, 2, -1).sum(-1)
            wait = (future.reshape(n, blocks, 2) * p).sum(-1) / p.sum(-1)
        future = np.maximum(now, wait)
        decisions.append(now >= wait)
    best = future @ mass.reshape(2, -1).sum(-1)
    chosen = np.full((n, paths), -1, int)
    for t, stop in enumerate(decisions[::-1]):
        use = np.repeat(stop, paths // stop.shape[1], 1)
        chosen[(chosen < 0) & use] = t
    assert (chosen >= 0).all()
    realized = np.take_along_axis(gain, chosen[:, :, None], axis=2)[:, :, 0] @ mass
    np.testing.assert_allclose(realized, best, rtol=0, atol=1e-11)
    assert (best <= gain.max(2) @ mass + 1e-11).all()
    return best, chosen


def report():
    ref = seal.root / "rtm-autoresearch-1731-early.json"
    assert seal.sha(ref) == REF
    base = json.loads(ref.read_bytes())
    key, y, _, valid, _ = study.held()
    assert base["seal"] == key
    controls = study.load(base["source"])
    _, _, gain = study.paths(early.read(), y)
    best, chosen = solve(gain, early.MASS)
    values = {
        k: np.take_along_axis(gain, c[:, :, None], 2)[:, :, 0] @ early.MASS
        for k, c in controls.items()
    }
    values.update({f"at{t + 1}": gain[:, :, t] @ early.MASS for t in range(8)})
    values["uniform"] = gain.mean(-1) @ early.MASS
    for v in values.values():
        assert (v <= best + 1e-11).all()
    out = {}
    for name, start in (("usual", 0), ("shifted", 128)):
        idx = np.flatnonzero(valid[start : start + 128]) + start
        ref = base["panels"][name]["brier"]
        floor = ref["delayed"] - float(best[idx].mean() / 64)
        gaps = {k: float((best - v)[idx].mean() / 64) for k, v in values.items()}
        for k, v in gaps.items():
            assert abs(ref[k] - floor - v) < 1e-12
        out[name] = {
            "bestControl": min(gaps, key=gaps.get),
            "maxOverBest": min(gaps.values()),
            "upperGain": gaps,
            "lowerBrier": floor,
            "costOfUnknownFuture": floor - ref["oracle"],
            "timing": [
                float(((chosen[idx] == t) @ early.MASS).mean()) for t in range(8)
            ],
        }
    return {
        "run": 1734,
        "source": REF,
        "panels": out,
        "ruledOut": any(v["maxOverBest"] < 0.0005 for v in out.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
