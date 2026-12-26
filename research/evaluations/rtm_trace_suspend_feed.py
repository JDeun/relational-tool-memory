"""R6059. Prefix-only evidence for the learned transition and the original reader."""

import json

import numpy as np
import rtm_trace_retire_feed as old

data = old.data
PINS = old.PINS
io = old.io
REG = "afd3f8cf50f92c42b4428ba10fcd69dfa2e49378"
DEST = data.data.file(6059, "suspend-feed")
N = 256
WORLDS = old.WORLDS
MODELS = old.MODELS
WIDTH = 72 + 3 + 23 * 6


def held(v):
    r = data.sample(v, 605901, N, True)
    # Both outages begin immediately after the eighth completed group.
    low = r["state"][3, :, 8:12]
    draw = np.random.default_rng([605901, 8]).integers(1, 3, low.shape)
    low[:] = np.where(np.isin(low, [1, 2]), draw, low)
    r["error"][3, :, 8:12] = 0.5
    state = r["state"][0].copy()
    state[:, :16] = r["state"][3, :, :16]
    error = r["error"][0].copy()
    error[:, 8:16] = 0.5
    for k, t in (("state", state), ("error", error)):
        r[k] = np.concatenate((r[k], t[None]))
    n = len(WORLDS)
    fields = data.history(
        v, r["state"].reshape(-1, 24, 8), np.tile(r["family"], (n, 1))
    )
    r.update({k: t.reshape(n, N, 24, 2) for k, t in fields.items()})
    np.testing.assert_array_equal(r["counts"][3, :, :16], r["counts"][4, :, :16])
    return r, np.tile(r["keys"], (n, 1, 1)), r["counts"].reshape(-1, 24, 2)


def pack(keys, counts):
    prefix = old.prior.encode(keys, counts)
    x = np.zeros((len(keys), 24, WIDTH), np.float32)
    # Marks valid (not padding) even when no directional failures were seen.
    record = np.concatenate([keys, counts, np.ones_like(keys[:, :, :1])], axis=-1)
    x[:, :, :72] = prefix
    x[:, :, 72:75] = keys
    for t in range(1, 24):
        x[:, t, 75 : 75 + t * 6] = record[:, :t].reshape(len(x), -1)
    return x


def order():
    return np.random.default_rng(605902).permutation(len(WORLDS) * N * 24)


def report():
    v = io.load(data.DEST, PINS[6039])
    prior = io.load(old.DEST, PINS[6046])
    result = {"prompts": prior["prompts"]}
    for part, seed in (("train", 604601), ("dev", 604602)):
        c = old.training_counts(v, part, seed)
        y, valid = old.prior.targets(c)
        x = pack(v[part + "_keys"], c)[valid]
        np.testing.assert_array_equal(x[:, :72], prior[part + "X"])
        np.testing.assert_array_equal(y[valid].astype(np.float32), prior[part + "Y"])
        result[part + "X"] = x
        result[part + "Y"] = prior[part + "Y"]
    _, keys, c = held(v)
    x = pack(keys, c)
    a = x.reshape(len(WORLDS), N, 24, WIDTH)
    np.testing.assert_array_equal(a[3, :, :17], a[4, :, :17])
    result["query"] = x.reshape(-1, WIDTH)[order()]
    # Alter the last completed log and rebuild the whole filter from the record.
    rows = c[:128].copy()
    rows[:, 11] = np.where(
        (old.prior.targets(rows)[0][:, 11] > 0.3)[:, None], [8, 0], [4, 4]
    )
    result["revision"] = np.stack(
        [
            x[:128, 12],
            pack(keys[:128], rows)[:, 12],
            pack(keys[:128], c[:128].copy())[:, 12],
        ]
    )
    np.testing.assert_array_equal(result["revision"][0], result["revision"][2])
    for i, name in enumerate(MODELS):
        raw = io.load(data.data.file(6047 + i, "retire-" + name), PINS[6047 + i])
        result.update(
            {
                name + "_" + k.removeprefix("inside_"): a
                for k, a in raw.items()
                if k.startswith("inside_")
            }
        )
    return {
        "run": 6059,
        "registration": REG,
        "models": MODELS,
        "revisions": json.loads(old.DEST.read_text())["revisions"],
        "sources": [PINS[n] for n in (6039, 6046, 6047, 6048)],
        "layout": "Old 72 features, current three flags, up to 23 closed observations (flags, AB, BA, valid). Current outcomes excluded.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
