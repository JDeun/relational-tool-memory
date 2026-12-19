"""R1765. Freeze joint state reads and restrict shifts of inspection-fault mass."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_cause_sensitivity_limit as limit
import torch

fit, reader = limit.fit, limit.reader
MODES = ("free", "floor", "cap", "pin")
PATH = reader.root / "rtm-autoresearch-1765-fault.npz"
TIMES = reader.root / "rtm-autoresearch-1765-times.json"


def project(base, new, mode):
    assert mode in MODES
    if mode == "free":
        return new.copy()
    original = base[..., 2, :].sum(-1)
    shifted = new[..., 2, :].sum(-1)
    fixed = original
    if mode == "floor":
        fixed = np.maximum(original, shifted)
    if mode == "cap":
        fixed = np.minimum(original, shifted)
    # The learned exponential tilt has the same support as the reference.
    other = new[..., [0, 1, 3], :].sum((-1, -2))
    assert (fixed[shifted == 0] < 1e-12).all() and (fixed[other == 0] > 1 - 1e-12).all()
    remain = (1 - fixed).clip(0, 1)
    result = (
        new
        * np.divide(remain, other, out=np.zeros_like(fixed), where=other > 0)[
            ..., None, None
        ]
    )
    result[..., 2, :] = (
        new[..., 2, :]
        * np.divide(fixed, shifted, out=np.zeros_like(fixed), where=shifted > 0)[
            ..., None
        ]
    )
    np.testing.assert_allclose(result.sum((-1, -2)), 1, rtol=0, atol=1e-10)
    return result


@torch.no_grad()
def prepare(path):
    assert reader.sha(fit.PATH) == limit.LOCK
    with np.load(fit.PATH, allow_pickle=False) as f:
        weights = dict(zip(fit.net.KINDS, torch.from_numpy(f["matrix"]), strict=True))
        assert tuple(f["names"]) == fit.ARMS
        prior = f["prob"]
    _, held, _, rows = fit.inputs()
    base = held[4][:2]
    flat = rows.reshape(-1, 16)
    times = {}
    start = perf_counter()
    # Initialization computes the mixed derivative control at zero.
    with torch.enable_grad():
        model = fit.net.Reader(path)
    times["model"] = perf_counter() - start
    before = model.base.net.ordinary()
    joint = []
    for k in fit.ARMS:
        start = perf_counter()
        w = weights.get(k, weights["internal"])
        z = (
            torch.cat([fit.forecast(model, b, w, k) for b in flat.split(128)])
            .numpy()
            .reshape(base.shape)
        )
        times[k] = perf_counter() - start
        if k in ("no_episode", "no_relation"):
            np.testing.assert_allclose(z, base, rtol=0, atol=1e-10)
        assert z.min() >= 0
        np.testing.assert_allclose(
            z * base.sum(-1, keepdims=True),
            base * z.sum(-1, keepdims=True),
            rtol=0,
            atol=1e-12,
        )
        joint.append(z)
        print(k, times[k], flush=True)
    joint = np.stack(joint)
    error = float(abs(joint[..., 1].sum(-1) - prior).max())
    assert error < 1e-10
    assert before.shape == (6, 248320) and torch.equal(
        before, model.base.net.ordinary()
    )
    for mode in MODES:
        for z in joint:
            project(base, z, mode)
    return {
        "source": np.array(limit.LOCK),
        "names": np.array(fit.ARMS),
        "modes": np.array(MODES),
        "joint": joint,
        "ordinary": np.array([6, 248320, 0]),
        "error": np.array(error),
    }, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    fit.io.save(doc, times, PATH, TIMES, 1765)
