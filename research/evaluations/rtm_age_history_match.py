"""R1151. Select one historical check, allowing for no damaged records."""

import numpy as np
import rtm_age_history_audit as audit
import torch

test = audit.test
PATH = test.root / "rtm-autoresearch-1151-choices.json.gz"
N = audit.NODES


def cases(x):
    return np.concatenate((x[..., None, :, :], audit.hypotheses(x)), axis=-3)


def first(scores):
    return 1 + (scores >= scores.max(-1, keepdims=True) - 1e-12).argmax(-1)


def decide(w, x):
    assert x.ndim == 3 and x.shape[1:] == (16, 2)
    post, ll, _ = audit.replay(w, cases(x))
    ll[:, 0] += np.log(16)
    p = np.exp(ll - ll.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    m = (post * N).sum(-1)
    mu = (p * m).sum(1, keepdims=True)
    v = p[:, 1:] * (m[:, 1:] - mu) ** 2 / (1 - p[:, 1:])
    choices = {
        "variance": first(v),
        "likely": first(p[:, 1:]),
        "recent": np.full(len(x), 16),
    }
    return post, p, choices


def combine(post, p, chosen, matched):
    # A match rules out just the one reversed orientation tested.
    accept = (np.arange(17) != chosen[:, None]) == matched[:, None]
    weights = p * accept
    weights /= weights.sum(1, keepdims=True)
    return (weights[..., None] * post).sum(1)


def plan(w, x):
    _, p, c = decide(w, cases(x))
    return {"p": p.tolist(), "test": {k: v.tolist() for k, v in c.items()}}


def prepare():
    doc = audit.stream.verified(None, audit.stream.DIRECT)
    rows = [plan(w, x) for _, _, w, x, _, _ in audit.blocks(doc)]
    return {
        "run": 1151,
        "source": audit.stream.DIRECT,
        "rows": rows,
        "blocks": len(rows),
        "damageChance": 0.5,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    test.b.fresh.write(PATH, doc)
    print(test.digest(doc))
