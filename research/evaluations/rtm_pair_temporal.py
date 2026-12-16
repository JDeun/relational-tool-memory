"""R856. Does the path to today's evidence help identify an unchecked experience?"""

import numpy as np
import rtm_pair_unchecked as trust
import rtm_pair_write_data as source
import torch

b, ROOT = source.b, source.ROOT


def features(current):
    first = np.broadcast_to(current[:, :, :1], current.shape)
    previous = np.concatenate((first[:, :, :1], current[:, :, :-1]), axis=2)
    windows = np.stack([current, previous, first], -2)
    return {
        "current": current,
        "ordered": np.concatenate([current, previous, first], -1),
        "unordered": np.concatenate([current, windows.mean(-2), np.ptp(windows, axis=-2)], -1),
        "copies": np.tile(current, 3),
    }


def inputs():
    data = b.fresh.read(ROOT / "rtm-autoresearch-840-inputs.json.gz")["sets"]
    assert data == source.prepare()
    x = np.array([row["x"] for row in data])
    r, off, on, bit = trust.decode(x)
    y = np.array([row["y"] for row in data[4:]])
    novel = np.array([row["novel"] for row in data[4:]], bool)
    g = np.arange(32)
    truth = []
    for i in range(len(data)):
        h = (g + i) % 4
        a = (g // 4 + i) % 2
        flags = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])[h]
        np.testing.assert_array_equal(bit[i], np.repeat(flags[g, a, None], 8, axis=1))
        truth.append(flags[g, 1 - a])
    current = np.stack([r, off, on, bit], -1)
    return current, np.array(truth)[..., None], y, novel


def evaluate(current, truth, y, novel):
    r, off, on, _ = np.moveaxis(current, -1, 0)
    post = {"base": r[4:]}
    label = (truth[:4] - r[:4])[..., None]
    for k, x in features(current).items():
        delta = trust.fit.utility.internal.ridge(x[:4], label, x[4:])[..., 0]
        post[k] = np.clip(r[4:] + delta, 0, 1)
    loss = {k: (off[4:] + (on[4:] - off[4:]) * v - y) ** 2 for k, v in post.items()}
    trust_loss = {k: float(((v - truth[4:])[:, :, 1:] ** 2).mean()) for k, v in post.items()}
    brier = {k: float(v[:, :, 1:].mean()) for k, v in loss.items()}
    gain = {k: v - brier["ordered"] for k, v in brier.items() if k != "ordered"}
    blocks = (loss["current"] - loss["ordered"])[:, :, 1:].reshape(4, 4, -1).mean(-1)
    bounds = trust.audit.second.audit.bootstrap(blocks)
    unseen = float((loss["base"] - loss["ordered"])[novel][:, 1:].mean())
    ok = min(gain.values()) >= 0.0005 and bounds[0] > 0 and unseen >= 0 and trust_loss["ordered"] <= trust_loss["base"]
    return {
        "targetBrier": brier,
        "originBrier": trust_loss,
        "gain": gain,
        "bounds": bounds,
        "novelVsBase": unseen,
        "pass": ok,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report({"run": 856, "newTargets": 0, "heldTargets": 896, **evaluate(*inputs())})
