"""R5391. Pairwise hindsight bounds for a fixed interval predictor."""

import json
from functools import partial

import numpy as np
import rtm_carry_online_budget_stream_horizon_score as score
import torch

REG = "dd5efdd3b8e368dcb04a5cf8e9abc8318ea66420"
LOCK = "578cb62cc7fcd6b4df7e6862f581fb8e855dd1cce2a5d230d7963c2620f80b1c"
routes, src, f, gate, prev = score.routes, score.src, score.f, score.gate, score.prev
DEST = f.ROOT / "rtm-autoresearch-5391-stream-horizon-bound.json"


def oracle(d, h, reward):
    if (
        d.shape != h.shape
        or d.shape != reward.shape
        or d.shape[-1] % 2
        or not (
            np.isfinite(reward).all()
            and ((d >= 0) & (d <= 1)).all()
            and ((h >= 1) & (h <= 64)).all()
        )
    ):
        raise ValueError("Invalid paired inputs")
    dl, dr = d[..., ::2], d[..., 1::2]
    hl, hr = h[..., ::2], h[..., 1::2]
    l, r = reward[..., ::2], reward[..., 1::2]
    tie = (dl == dr) & (hl == hr)
    left = (dl >= dr) & (hl >= hr) & ~tie
    right = (dr >= dl) & (hr >= hl) & ~tie
    free = ~(left | right)
    best = np.maximum(l, r)
    limited = np.where(left, l, np.where(right, r, best))
    assert (limited <= best).all()
    # Start from lexicographic order by gap, then by remaining requests.
    chosen = np.where(dl == dr, np.where(hl >= hr, l, r), np.where(dl > dr, l, r))
    np.testing.assert_array_equal(limited, np.where(free, best, chosen))
    return limited, best, free, tie


class Study(src.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.reward = np.zeros((4, 2, 2, 2, 256, 9))
        self.visits = np.zeros((4, 2, 2, 2, 2), int)

    def __call__(self, i, name, j, seed, obs, *args):
        h, b, q = obs[0]
        self.it = (i, f.SCHEDULES.index(name))
        self.index = 9 * h + b
        due = self.docs[i]["steps"][:, 5] + 2
        assert (q >= due[h]).all()
        counts = np.bincount(self.index, minlength=256 * 9).reshape(256, 9)
        np.testing.assert_array_equal(
            counts, np.broadcast_to((64 - due)[:, None], counts.shape)
        )
        super().__call__(i, name, j, seed, obs, *args)

    def measure(self, *args):
        return super().measure(*args)[:, :1]

    def projection(self, key, u, j, valid, mass, w, window):
        self.ix = self.it + (u, j)
        self.visits[self.ix + (gate.risk.ENVS.index(key.split("/")[0]),)] += 1
        self.path_indices = self.index[valid]

    def weight(self, mean, w, enabled):
        row = np.bincount(self.path_indices, mean[0], minlength=256 * 9)
        self.reward[self.ix] += row.reshape(256, 9) / 5
        return mean * w


def evaluate(i, reward, old):
    values, sixth, h, b, _ = routes.load_inputs(False, i)
    weights, _ = routes.decide(values, sixth)
    d = abs(values[0] - values[1])
    H = np.broadcast_to(62 - sixth.astype(int), d.shape)
    # schedule, error rate, model, group, permutation, position
    raw = reward[:, :, :, h, b]
    assert raw.shape == (2, 2, 2, 8, 128, 32)
    scores = np.einsum("tumgkn,atgkn->tguma", raw, weights) / (128 * 32 * 64)
    err = 0.0
    for t, name in enumerate(f.SCHEDULES):
        for e, env in enumerate(gate.risk.ENVS):
            key = env + "/" + name + "/initial"
            target = np.asarray(old["blocks"][key])[4 * i : 4 * i + 4, ..., :60:12]
            err = max(err, float(abs(scores[t, 4 * e : 4 * e + 4] - target).max()))
    assert err < 1e-12, err
    y = raw.mean(1)
    a, c, free, tie = oracle(
        np.broadcast_to(d[:, None], y.shape), np.broadcast_to(H[:, None], y.shape), y
    )
    upper = np.stack([a, c], -1).mean((-3, -2)).transpose(0, 2, 1, 3) / 128
    metrics = np.stack([free[:, 0], tie[:, 0]], -1).mean((-3, -2))
    avg = scores.mean(2)
    assert (upper[..., 1, None] >= avg - 1e-14).all()
    return np.concatenate([avg, upper], -1), metrics, err


def report():
    read = score.bounds.read
    old = read(f.ROOT / "rtm-autoresearch-5390-stream-horizon-score.json", LOCK)
    assert tuple(old["methods"]) == score.NAMES
    selected = read(f.ROOT / "rtm-autoresearch-5384-stream-interval-fit.json", src.LOCK)
    joint = read(f.ROOT / "rtm-autoresearch-5381-stream-regularized.json", prev.LOCK)
    learned = read(
        f.ROOT / "rtm-autoresearch-5373-stream-refit.json", prev.matched.LOCK
    )
    study, ref, test, _ = gate.run_study(
        partial(Study, selected, joint, learned),
        f.ROOT / "rtm-autoresearch-5351-stream-outcomes.json",
    )
    assert (
        old["test"] == test
        and old["hashes"] == study.reader.hashes
        and old["train"]
        == ref["train"]
        == selected["train"]
        == joint["train"]
        == learned["train"]
    )
    assert (study.visits == 5).all()
    blocks, metrics, errors = map(
        np.asarray, zip(*(evaluate(i, x, old) for i, x in enumerate(study.reward)))
    )
    assert blocks.shape == (4, 2, 8, 2, 7) and metrics.shape == (4, 2, 8, 2)
    avg = blocks.mean((0, 1, 2))
    target = np.array([old["comparison"][k][2] for k in ref["arms"]])
    return {
        "run": 5391,
        "registration": REG,
        "source": LOCK,
        "arms": ref["arms"],
        "schedules": f.SCHEDULES,
        "environments": gate.risk.ENVS,
        "rates": old["rates"],
        "methods": [*routes.METHODS, "dominanceOracle", "freeOracle"],
        "target": target.tolist(),
        "excluded": (avg[:, -2:] < target[:, None] - 1e-12).tolist(),
        "mean": avg.tolist(),
        "blocks": blocks.tolist(),
        "metrics": ["free", "equal"],
        "shares": metrics.tolist(),
        "error": max(float(errors.max()), study.request_error),
        "pathGain": study.reward.tolist(),
        "hindsight": True,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
