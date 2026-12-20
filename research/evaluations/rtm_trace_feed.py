"""R6040. Construct causal memory views and separate held inputs from outcome records."""

import json

import numpy as np
import rtm_trace_data as data
from rtm_prefix_locks import PINS

io = data.io
DEST = data.data.file(6040, "trace-feed")
PROMPTS = np.array(
    [
        "Will two failed transfers need the same converter?\nA. different\nB. same\nAnswer:",
        "Will two failed transfers need the same converter?\nA. same\nB. different\nAnswer:",
    ]
)
EP = 36
WIDTH = 72
SEED = 604001
WORLDS = data.WORLDS
MODELS = ("qwen", "gemma")


def targets(counts):
    a, b = np.moveaxis(counts.astype(float), -1, 0)
    n = a + b
    return 2 * a * b / np.maximum(n * (n - 1), 1), n >= 2


def encode(keys, counts):
    n = len(keys)
    if (
        keys.shape != (n, 24, 3)
        or not np.isin(keys, [0, 1]).all()
        or counts.shape != (n, 24, 2)
        or counts.min() < 0
        or counts.sum(-1).max() > 8
    ):
        raise ValueError("Invalid observed sequence")
    y, valid = targets(counts)
    z = (0.35 - y) * 3 * valid
    span = counts.sum(-1) / 8
    out = np.zeros((n, 24, WIDTH), np.float32)
    for t in range(1, 24):
        same = keys[:, t : t + 1] == keys[:, :t]
        take = min(6, t)
        last = slice(t - take, t)
        # Six separate records, including whether each flag agrees.
        episode = np.concatenate(
            [
                (2 * same[:, last] - 1),
                span[:, last, None],
                z[:, last, None],
                valid[:, last, None],
            ],
            -1,
        )
        out[:, t, : 6 * take] = episode[:, ::-1].reshape(n, -1)
        # For every candidate flag and bit, accumulate the first two
        # moments and effective mass of prior disagreement observations.
        selected = np.stack([same, ~same], axis=-1)
        weight = np.stack([np.ones(t), 2.0 ** (-np.arange(t - 1, -1, -1) / 6)], -1)
        w = (
            selected[..., None]
            * valid[:, :t, None, None, None]
            * weight[None, :, None, None, :]
        )
        mass = w.sum(1)
        first = (w * z[:, :t, None, None, None]).sum(1) / (1 + mass)
        second = (w * z[:, :t, None, None, None] ** 2).sum(1) / (1 + mass)
        out[:, t, EP:] = np.stack([first, second, np.log1p(mass) / 3], -1).reshape(
            n, -1
        )
    return out


def order():
    return np.random.default_rng(SEED).permutation(len(WORLDS) * 128 * 24)


def held(v):
    r = data.sample(v, 603903, 128, True)
    k = np.broadcast_to(r["keys"], (4, 128, 24, 3)).reshape(-1, 24, 3)
    return r, k, r["counts"].reshape(-1, 24, 2)


def report():
    v = io.load(data.DEST, PINS[6039])
    revisions = [
        json.loads(data.data.file(5979 + i, "binding-" + name).read_text())["revision"]
        for i, name in enumerate(MODELS)
    ]
    result = {"prompts": PROMPTS}
    for s in ("train", "dev"):
        counts = v[s + "_counts"][0]
        x = encode(v[s + "_keys"], counts)
        y, ok = targets(counts)
        result[s + "X"] = x[ok]
        result[s + "Y"] = y[ok].astype(np.float32)
    _, keys, counts = held(v)
    x = encode(keys, counts)
    result["query"] = x.reshape(-1, WIDTH)[order()]
    # Overwrite the latest completed record only. Replay without the edit
    # uses an independently rebuilt bank, not a cached output.
    old = counts[:128].copy()
    old[:, 11] = np.where((targets(old)[0][:, 11] > 0.3)[:, None], [8, 0], [4, 4])
    before = encode(keys[:128], counts[:128])[:, 12]
    corrected = encode(keys[:128], old)[:, 12]
    restored = encode(keys[:128], counts[:128].copy())[:, 12]
    result["revision"] = np.stack((before, corrected, restored))
    np.testing.assert_array_equal(before, restored)
    if not np.all(np.any(before != corrected, axis=-1)):
        raise ValueError("Correction did not edit a record")
    return {
        "run": 6040,
        "registration": data.REG,
        "source": PINS[6039],
        "models": MODELS,
        "revisions": revisions,
        "episodeWidth": EP,
        "layout": "Past-only views. Train/dev target is an empirical probability. Query order shuffled. Revision: actual, altered last record, rebuilt original.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
