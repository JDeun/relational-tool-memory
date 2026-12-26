"""R1644. Model unknown finite intervals of flipped confirmation responses."""

from itertools import combinations

import numpy as np
import rtm_carry_crossed_score as source
import torch

trial = source.trial
PATH = trial.PATH.with_name("rtm-autoresearch-1644-reversals.npz")
CASES = ("original", "burst", "scattered", "all")
ARMS = ("accept", "soften", "ignore", "invert", "interval", "half")
J = np.arange(8)
FLIPS = np.array([np.zeros(8, bool), (J >= 2) & (J < 5), J % 3 == 1, np.ones(8, bool)])
INTERVALS = np.array(
    [np.zeros(8, bool)] + [(J >= a) & (J < b) for a, b in combinations(range(9), 2)]
)
FULL = np.flatnonzero(INTERVALS.all(1)).item()


def path(args, picks, received, error):
    z = []

    def select(j, *rest):
        return picks[j]

    def response(j, k):
        assert picks[j] == k
        return received[j]

    _, law, chosen = trial.stream.trace(
        *args[:4], response, args[4], "tool", error, selector=select, evidence=z
    )
    assert np.all(np.asarray(z) > 0) and list(picks) == chosen
    return law[..., 1].sum(-1), np.log(z).cumsum()


def posterior(scores, prior):
    assert len(scores) == 37
    p = np.full(37, (1 - prior) / 36)
    p[0] = prior
    z = scores + np.log(p)[:, None]
    weight = np.exp(z - z.max(0))
    return weight / weight.sum(0)


def predict(args, picks, received, cache):
    def read(mask):
        bits = np.logical_xor(received, mask).astype(int)
        key = tuple(bits)
        if key not in cache:
            cache[key] = path(args, picks, bits, 0.05)
        return cache[key]

    pred, score = np.stack([read(mask) for mask in INTERVALS], axis=1)
    soft, _ = path(args, picks, received, 0.2)
    none, _ = path(args, picks, received, 0.5)
    prob = posterior(score, 0.8)
    alt = posterior(score, 0.5)
    forecasts = np.stack(
        [pred[0], soft, none, pred[FULL], (prob * pred).sum(0), (alt * pred).sum(0)]
    )
    confidence = (prob[:, args[3]] * INTERVALS).sum(0)
    return forecasts, confidence


def prepare():
    old = source.load()[0, 1].reshape(384, 64)
    with np.load(trial.PATH, allow_pickle=False) as f:
        positions = f["choices"][0]
    out = np.empty((4, 6, 384, 64))
    trust = np.empty((4, 384, 8))
    steps = []
    for g, (args, bits) in enumerate(trial.trial.histories()):
        k = positions[g]
        replies = bits[J, k]
        steps.append(args[3])
        cache = {}
        for i, mask in enumerate(FLIPS):
            out[i, :, g], trust[i, g] = predict(args, k, replies ^ mask, cache)
            first = args[3][np.argmax(mask)] if mask.any() else 64
            np.testing.assert_array_equal(out[i, :, g, :first], out[0, :, g, :first])
        np.testing.assert_allclose(out[0, 0, g], old[g], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(out[0, 0, g], out[3, 3, g])
        np.testing.assert_array_equal(
            out[:, 2, g], np.broadcast_to(out[0, 2, g], (4, 64))
        )
        if (g + 1) % 16 == 0:
            print("replayed", g + 1, flush=True)
    assert g == 383 and 0 <= out.min() <= out.max() <= 1
    return {
        "source": np.array(source.LOCK),
        "cases": np.array(CASES),
        "arms": np.array(ARMS),
        "predictions": out,
        "flipProbability": trust,
        "steps": np.array(steps),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **result)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in result.items():
            np.testing.assert_array_equal(f[k], v)
    print(trial.b.decoder.sha256_file(PATH))
