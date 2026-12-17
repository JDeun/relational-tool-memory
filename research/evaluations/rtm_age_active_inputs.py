"""R1054. Separate the elapsed-time prior from evidence for a live excursion."""

import numpy as np
import rtm_age_direct as old
import torch

b, root, digest = old.b, old.root, old.digest
data = old.data
PATH = root / "rtm-autoresearch-1054-inputs.json.gz"


def clock(h):
    start, end = h
    survive = np.r_[1.0, np.cumprod(1 - end)]
    arrival = start * np.r_[1.0, np.cumprod(1 - start[:-1])]
    active = np.r_[0.0, np.convolve(arrival, survive)[: len(start) - 1]]
    assert (active >= 0).all() and (active <= 1).all()
    # Independent recurrence with one mass for each duration.
    ages = np.zeros_like(start)
    before = 1.0
    for t, v in enumerate(active):
        assert abs(ages.sum() - v) < 1e-12
        ages[1:] = ages[:-1] * (1 - end[:-1])
        ages[0] = before * start[t]
        before *= 1 - start[t]
    return active


def encode(x, timing):
    z = np.array(x)[..., 8:].reshape(-1, 64, 4, 2) * 2
    prior = z.copy()
    q = z[:, :, 1:3].sum((2, 3))
    b = z[:, :, [0, 3]].sum((2, 3))
    support = (q > 0) & (b > 0)
    for group, total, target in (([1, 2], q, timing), ([0, 3], b, 1 - timing)):
        scale = np.divide(target, total, out=np.ones_like(total), where=support)
        prior[:, :, group, :] *= scale[:, :, None, None]
    np.testing.assert_allclose(prior.sum((2, 3)), 1, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        prior[:, :, 1:3].sum((2, 3))[support],
        np.broadcast_to(timing, q.shape)[support],
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_array_equal(prior[:, 0], z[:, 0])
    return np.stack((prior, z), axis=2).reshape(-1, 64, 16) / 2


def prepare():
    base = b.fresh.read(data.PATH)
    assert digest(base) == old.SOURCE
    visible, phase, key = data.source.prior.teacher.pairing()
    h, training = data.source.learn()
    assert key == training == base["training"]
    rows = np.asarray(base["train"]["x"]).reshape(2, 8, 8, 64, 16)
    train = np.empty_like(rows)
    for i in range(8):
        rates = data.schedule(phase, i % 4)
        assert digest(rates.tolist()) == base["folds"][i]["schedule"]
        train[:, i] = encode(rows[:, i], clock(rates[3])).reshape(2, 8, 64, 16)
    paired = train.reshape(2, 2, 4, 8, 64, 16)
    np.testing.assert_allclose(
        paired[:, 0][~visible], paired[:, 1][~visible], rtol=0, atol=1e-12
    )
    active = np.isin(phase, [1, 2]).astype(int)
    np.testing.assert_array_equal(active[:, 0], active[:, 1])
    held = encode(base["held"]["x"], clock(h[3]))
    assert held.shape == (192, 64, 16)
    np.testing.assert_array_equal(held[..., 8:], np.asarray(base["held"]["x"])[..., 8:])
    return {
        "run": 1054,
        "source": old.SOURCE,
        "bridges": base["bridges"],
        "order": base["order"],
        "train": {
            "x": train.reshape(128, 64, 16).tolist(),
            "y": active.reshape(128, 64).tolist(),
        },
        "held": {"x": held.tolist()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc), np.sum(doc["train"]["y"]))
