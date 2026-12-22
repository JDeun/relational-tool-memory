"""Keep the nearest recorded profile unless the new response contradicts it."""

import numpy as np
from rtm_repair_memofollow_direct import _canonical, _unit
from rtm_repair_memofollow_features import basis


def pick(emb, bits, train, choice):
    y, _ = _canonical(bits, train)
    if (
        choice.shape != (128,)
        or choice.dtype.kind not in "iu"
        or (choice >= 8).any()
        or (choice < 0).any()
    ):
        raise ValueError("Invalid diagnostic state")
    raw = _unit(emb.astype(float))
    v = raw - raw[:128].mean(0)
    v[np.linalg.norm(v, axis=1) <= 1e-12] = 0
    unit = _unit(v)
    sim = unit[128:] @ unit[:128].T
    profile = (basis(bits)[:128] * (2 * train.astype(float) - 1)[..., None]).mean(1)
    ok = y[:, choice].T[:, None, :] == np.array([-1, 1])[None, :, None]
    if not ok.any(-1).all():
        raise ValueError("No compatible record")
    score = np.where(ok, sim[:, None, :], -np.inf)
    index = (score >= score.max(2, keepdims=True) - 1e-12).argmax(2)
    return index, profile[index]
