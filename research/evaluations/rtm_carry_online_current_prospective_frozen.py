"""R2175–2176. Match timing exactly when withholding confirmations."""

import sys

import numpy as np
import rtm_carry_online_current_prospective_read as read
import torch

data = read.data
model = read.model
PATH = data.PATH.with_name("rtm-autoresearch-2176-frozen.npz")
POLICIES = (*read.NAMES, "fourth", "none")
PAIRS = ("relationOff", "internal", "previous")
NAMES = (*POLICIES, *(k + "_wrongOnly" for k in PAIRS))


def decisions(x, scores, flips):
    w, old = read.weights()
    assert (
        scores.shape == (6, 256, 9, 8)
        and np.isfinite(scores).all()
        and not scores[4].any()
    )
    flat = torch.from_numpy(x.reshape(-1, 2, 8))
    z = model.write(flat, torch.from_numpy(w["direct"]))
    prod = z[..., 0] * z[..., 1]
    d = prod[:, ::2] - prod[:, 1::2]
    np.testing.assert_allclose(
        scores[1].ravel(), (d[:, 3] - d.mean(-1)).numpy(), atol=1e-10, rtol=0
    )
    for i, k in ((2, "mlp"), (3, "constant")):
        ref = read.fit.scores(None, flat, k, torch.from_numpy(w[k]))
        np.testing.assert_allclose(scores[i].ravel(), ref.numpy(), atol=1e-12, rtol=0)
    value = np.broadcast_to(x[..., 0, 5], scores.shape).copy()
    value[-1] = x[..., 1, 7]
    cuts = np.array([float(w["cut"])] * 5 + [float(old["cut"])])
    logits = np.log((value + 1e-5) / (cuts[:, None, None, None] + 1e-5)) + 2 * np.tanh(
        scores
    )
    choices = read.anchor.select.select(logits, np.zeros(6))
    hits = x[..., 0, 5] >= cuts[4]
    np.testing.assert_array_equal(
        choices[4], np.where(hits.any(-1), hits.argmax(-1), -1)
    )
    read.anchor.select.validate_policy(choices, logits, flips, POLICIES)
    return choices


def paired(base, verified, steps, flips, choices):
    n = len(steps)
    assert choices.shape == (8, n, 9) and choices.min() >= -1 and choices.max() <= 7
    idx = choices.clip(min=0)
    start = np.where(choices >= 0, steps[np.arange(n)[:, None], idx], 64)
    due = np.arange(64) >= start[..., None] + 2
    wrong = (choices >= 0) & (((flips >> idx) & 1) != 0)
    selected = verified[np.arange(n)[:, None], np.arange(9), idx]
    pred = np.where(due, selected, base)
    extra = []
    for k in PAIRS:
        i = POLICIES.index(k)
        extra.append(np.where(wrong[i, ..., None], pred[i], base))
    return start, wrong, np.concatenate((pred, extra))


def prepare(lock):
    assert model.sha(read.PATH) == lock
    with np.load(read.PATH) as f:
        assert model.sha(data.PATH) == str(f["source"])
        assert tuple(f["names"]) == read.NAMES and tuple(f["weights"]) == read.LOCKS
        assert f["checks"].shape == (2, 6) and abs(f["checks"]).max() < 1e-8
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        scores = f["scores"]
    with np.load(data.PATH) as f:
        assert str(f["source"]) == model.sha(data.panel.PATH)
        data.verify(f)
        steps, flips = f["steps"], f["flips"]
        choices = decisions(f["x"], scores, flips)
        start, wrong, p = paired(f["base"], f["verified"], steps, flips, choices)
        np.testing.assert_array_equal(p[POLICIES.index("none")], f["base"])
    assert p.shape == (11, 256, 9, 64)
    for a in p:
        assert data.inputs.twin.prior.prefix.audit(a, steps, flips)[1] < 1e-10
    return {
        "source": np.array(lock),
        "names": np.array(NAMES),
        "choices": choices,
        "wrong": wrong,
        "start": start,
        "flips": flips,
        "forecast": p,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1]))
