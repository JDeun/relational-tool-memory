"""R1770. Choose between training objectives only when the observed states agree."""

import numpy as np
import rtm_trust_cause_phase_balance_score as prev
import torch

reader, fit = prev.reader, prev.fit
PATH = reader.root / "rtm-autoresearch-1770-agreement.npz"
LOCK = "88159e06453c92b34f0c1d6c3eb835ea67e48275f592d4f3d2175e976e40bcf1"
MODES = ("agree", "reverse", "original", "revised", "average")


def mode(z):
    state = z.sum(-1)
    unique = (state == state.max(-1, keepdims=True)).sum(-1) == 1
    choice = state.argmax(-1)
    return np.where(unique & np.isin(choice, [1, 2]), choice, 0).astype(np.int8)


def rules(a, b):
    match = np.where(a == b, a, 0)
    return np.stack((match, np.where(match > 0, 3 - match, 0), a, b))


def sources():
    assert (
        reader.sha(fit.PATH) == prev.limit.LOCK
        and reader.sha(prev.balanced.PATH) == LOCK
    )
    with (
        np.load(fit.PATH, allow_pickle=False) as f,
        np.load(prev.balanced.PATH, allow_pickle=False) as g,
    ):
        for k in ("names", "heldMask", "training", "held", "policy"):
            np.testing.assert_array_equal(f[k], g[k])
        assert tuple(f["names"]) == fit.ARMS
        p, q = f["prob"], g["prob"]
    _, data = reader.inputs()
    off = data[3][:2]
    assert reader.sha(fit.data.source.PATH) == fit.data.limit.SOURCE
    with np.load(fit.data.source.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == ("latest", "all")
        decisions = rules(mode(data[4][:2]), mode(f["joint"][1, :2]))
    return off, p, q, decisions


def apply(off, p, q, decisions):
    values = np.where(
        decisions[:, None] == 1, p, np.where(decisions[:, None] == 2, q, off)
    )
    return np.concatenate([values, ((p + q) / 2)[None]])


def prepare():
    off, p, q, decisions = sources()
    values = apply(off, p, q, decisions)
    assert values.shape == (5, 8, 2, 256, 64)
    rev = apply(off[::-1], p[:, ::-1], q[:, ::-1], decisions[:, ::-1])
    np.testing.assert_array_equal(rev, values[:, :, ::-1])
    for k in ("no_episode", "no_relation"):
        v = values[:, fit.ARMS.index(k)]
        np.testing.assert_allclose(v, np.broadcast_to(off, v.shape), rtol=0, atol=1e-10)
    return {
        "original": np.array(prev.limit.LOCK),
        "balanced": np.array(LOCK),
        "mode": np.array(MODES),
        "names": np.array(fit.ARMS),
        "decisions": decisions,
        "prob": values,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    fit.data.train.pairs.base.save(prepare(), PATH)
