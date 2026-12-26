"""R9015. Learn which combination of early observations predicts the value of probing."""

import numpy as np
import rtm_repair_memodaypriority_data as prev
import rtm_repair_memodayprobevalue_data as data
from rtm_repair_memodaypriority_fit import features

MASKS = ((np.arange(1, 16)[:, None] >> np.arange(4)) & 1).astype(bool)


def terms(h, a, y):
    if y.shape != (*a.shape[:-1], 2):
        raise ValueError("Exactly two observations required for scheduling")
    four = np.concatenate([np.take_along_axis(h, a[..., :2], axis=-1), y], axis=-1)
    return np.where(MASKS, four[..., None, :], 1).prod(-1)


def posterior(h, a, y, w, off=False):
    vote = ((a[..., None] == np.arange(8)) * y[..., None]).sum(-2)
    x = features(h, vote)
    x[..., 1] *= (vote == 0) & (not off)
    return 1 / (1 + np.exp(-(x @ w)))


def split(design, gain):
    x = design.reshape(-1, 15)
    y = gain.ravel()[:, None]
    counts = np.stack([(x == s).sum(0) for s in (-1, 1)], axis=-1)
    if (counts == 0).any():
        raise ValueError("Missing training branch")
    value = np.stack([((x == s) * y).sum(0) for s in (-1, 1)], axis=-1) / counts
    pred = np.where(x > 0, value[:, 1], value[:, 0])
    loss = ((pred - y) ** 2).mean(0)
    idx = np.flatnonzero(loss <= loss.min() + 1e-12)[0]
    return {"mask": np.array(idx + 1), "gain": value, "loss": loss, "count": counts}


def report():
    obs = prev.read(8998)
    w = prev.read(8999)["params"]
    hist = obs["train_history"][0, :, :, 0, :]
    h = np.where(hist[..., 1] == hist[..., 2], 1, -1).reshape(-1, 8, 8)
    a = obs["train_actions"]
    rows = obs["train_observed"][0]
    y = np.where(rows[..., 1] == rows[..., 2], 1, -1)
    source = obs["train_source"].reshape(h.shape)

    def hits(z):
        return ((posterior(h, a, z, w) > 0.5 + 1e-12) == source).sum(-1)

    gain = hits(y) - hits(y * [1, 1, 0])
    model = split(terms(h, a, y[..., :2]), gain)
    return {
        "run": 9015,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8998, 8999)],
        "layout": "Fifteen splits learned on training data only. Bits 0 and 1 are historical signs at first and second addresses, bits 2 and 3 are their new replies. Columns correspond to negative and positive products.",
    }, model | {"trainGain": gain, "params": w}


if __name__ == "__main__":
    data.io.save(data.file(9015, "fit"), *report())
