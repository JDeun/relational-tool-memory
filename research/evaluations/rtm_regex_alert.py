"""R5794. Predict which audit to buy before any query or held-out targets."""

import hashlib
import json
from math import factorial
from pathlib import Path

import numpy as np

REG = "68811a01e6f36b2f69ae30f291cd47bce6c4efb4"
ROOT = Path(__file__).resolve().parents[1] / "results"
DEST = ROOT / "rtm-autoresearch-5794-regex-alert.json"
TRAIN = (579401, 579402, 579403)
TEST = 579404
N = 2048
D = 4096
FEE = 0.04
PAIRS = np.array([[0, 0], [1, 0], [1, 1]], dtype=np.uint8)
ARMS = (
    "hidden",
    "preMLP",
    "coefficients",
    "write",
    "product",
    "logit",
    "silent",
    "bayes",
)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(dest, metadata, arrays):
    raw = dest.with_suffix(".npz")
    if dest.exists() or raw.exists():
        raise FileExistsError(dest)
    with raw.open("xb") as f:
        np.savez_compressed(f, **arrays)
    with np.load(raw, allow_pickle=False) as f:
        assert set(f.files) == set(arrays)
        for k, val in arrays.items():
            np.testing.assert_array_equal(val, f[k])
    with dest.open("x") as f:
        f.write(
            json.dumps(
                {**metadata, "raw": sha(raw)},
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n"
        )
    print(dest.name, sha(dest), sha(raw), flush=True)


def load(dest, digest):
    raw = dest.with_suffix(".npz")
    if sha(dest) != digest or sha(raw) != json.loads(dest.read_text())["raw"]:
        raise ValueError("Unexpected result archive")
    with np.load(raw, allow_pickle=False) as f:
        return dict(f)


def prior(history):
    if (
        history.ndim != 2
        or history.shape[1] != 12
        or not np.isin(history, [0, 1, 2]).all()
    ):
        raise ValueError("Expected twelve three-way observations")
    counts = np.eye(3, dtype=int)[history].reshape(-1, 2, 6, 3).sum(2)
    a, b = counts[:, 0], counts[:, 1]
    fact = np.array([float(factorial(j)) for j in range(15)])

    def evidence(c):
        # Probability of this ordered list, without a multinomial coefficient.
        return 2 * fact[c].prod(-1) / fact[c.sum(-1) + 2]

    joint = evidence(a + b)
    split = evidence(a) * evidence(b)
    w = (joint / (joint + split))[:, None]
    return w * (a + b + 1) / 15 + (1 - w) * (b + 1) / 9


def encode(history, action=0, reply=None, *, prior_fn=prior):
    p = prior_fn(history)
    episode = history[:, -6:].astype(float) - 1
    freq = np.eye(3)[history[:, -6:]].mean(1)
    audit = np.zeros((len(p), 2))
    if action not in (0, 1, 2) or (action == 0) != (reply is None):
        raise ValueError("A check needs its response")
    if action:
        if not np.isin(reply, [0, 1]).all():
            raise ValueError("Expected binary reply")
        bit = np.broadcast_to(np.asarray(reply, dtype=int), (len(p),))
        audit[:, action - 1] = 2 * bit - 1
        p[PAIRS[None, :, action - 1] != bit[:, None]] = 0
        p /= p.sum(1, keepdims=True)
    r = np.column_stack([p, freq, p @ PAIRS])
    return np.column_stack([episode, audit, 2 * r - 1]), p


def choose(prob, *, tie_tolerance=0.0):
    if (
        not np.isfinite(prob).all()
        or np.min(prob) < 0
        or not np.allclose(prob.sum(-1), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Invalid cause probabilities")
    e, t, c = np.moveaxis(prob, -1, 0)
    skip = (e * (1 - e) + c * (1 - c)) / 2

    def cost(x):
        return (
            FEE
            + np.divide(
                t * x, t + x, out=np.zeros_like(t, dtype=float), where=(t + x) > 0
            )
            / 2
        )

    risks = np.stack((skip, cost(c), cost(e)), axis=-1)
    return (
        (risks <= risks.min(-1, keepdims=True) + tie_tolerance)
        .argmax(-1)
        .astype(np.uint8)
    )


def draw(rng, n, alpha, k):
    a, b = rng.dirichlet([alpha] * 3, size=(2, n))
    if k == "train":
        cut = np.where(rng.random(n) < 0.5, 6, 0)
    elif k == "switch":
        cut = rng.choice([4, 8], n)
    elif k == "fixed":
        cut = np.zeros(n, int)
    else:
        raise ValueError("Unknown regime")
    p = np.where(
        np.arange(12)[None, :, None] < cut[:, None, None], a[:, None], b[:, None]
    )
    x = (rng.random((n, 12, 1)) > p.cumsum(-1)[..., :2]).sum(-1).astype(np.uint8)
    return x, b, cut


def dev(seed):
    rng = np.random.default_rng(seed)
    x, b, _ = draw(rng, D, 1, "train")
    y = (rng.random((D, 1)) > b.cumsum(-1)[:, :2]).sum(-1).astype(np.uint8)
    return x, y


def held():
    rng = np.random.default_rng(TEST)
    worlds = [
        draw(rng, N // 4, alpha, k)
        for alpha in (0.35, 2.0)
        for k in ("fixed", "switch")
    ]
    history, law, cut = map(np.concatenate, zip(*worlds, strict=True))
    return history, law, cut, rng.permutation(N)


def report():
    x, y = map(np.stack, zip(*(dev(seed) for seed in TRAIN), strict=True))
    history, _, _, order = held()
    past = history[order]
    seen = set(map(bytes, x.reshape(-1, 12)))
    novel = np.array([bytes(row) not in seen for row in past])
    return (
        {
            "run": 5794,
            "registration": REG,
            "seeds": TRAIN,
            "test": TEST,
            "training": D,
            "held": N,
            "unique": len(set(map(bytes, past))),
            "novel": int(novel.sum()),
            "labels": [np.bincount(row, minlength=3).tolist() for row in y],
            "axes": "history=development sample,row,12 observations; labels=development sample,row; test=shuffled row,12 observations",
        },
        {"history": x, "labels": y, "test": past, "novel": novel},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    save(DEST, *report())
