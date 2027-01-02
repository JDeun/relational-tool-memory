"""R7809. Independent ridge reconstruction and one-presentation scoring."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _values
from rtm_repair_memokernel_verify import _choices

_ROW = np.arange(512)
_LANG = (_ROW >> 2) & 1
_SIGN = 1 - 2 * (((_ROW >> 1) ^ _ROW) & 1)


def _unit(x):
    length = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(length, 1e-20)


def _fit(r):
    # A concatenation divided by sqrt(2) contributes half of each
    # block's inner product. Compute these contributions separately.
    gram = np.eye(512) * 0.125
    cross = np.zeros_like(gram)
    for block in ("H", "Skip"):
        raw = np.asarray(r["train" + block])
        if raw.ndim != 2 or raw.shape[1] < 1:
            raise ValueError("Missing state width")
        shape = (512, raw.shape[1])
        train = _unit(_values(raw, shape))
        test = _unit(_values(r["test" + block], shape))
        origin = train.mean(0)
        train -= origin
        test -= origin
        scale2 = np.einsum("ij,ij->", train, train) / 512
        if scale2 <= 0:
            raise ValueError("No training variation")
        gram += (train @ train.T) / (2 * scale2)
        cross += (test @ train.T) / (2 * scale2)
    return np.linalg.solve(gram, cross.T).T


def _gap(logits, shape):
    x = _values(logits, shape)
    return x[..., 0] - x[..., 1]


def _margins(r, kernel):
    train = _gap(r["trainBase"], (512, 2))
    test = _gap(r["testBase"], (512, 2))
    comparisons = _gap(r["replaced"], (512, 4, 2))
    out = np.empty((512, 10))
    out[:, [0, 6, 7, 8]] = (test[:, None] - comparisons) / 2
    out[:, 1] = test
    language_bias = np.bincount(_LANG, weights=train) / 256
    out[:, 2] = test - language_bias[_LANG]
    reverse = train[_ROW ^ 1]
    averaged = (train + reverse) / 2
    center = averaged.mean()
    out[:, 3] = kernel @ ((train - reverse) / 2)
    out[:, 4] = kernel @ _SIGN
    out[:, 5] = test - center - kernel @ (averaged - center)
    # Only this control consumes the alternate test presentation.
    out[:, 9] = (test - test[_ROW ^ 1]) / 2
    return out.reshape(64, 2, 2, 2, 10)


def decisions(raw, z):
    if len(raw) != 2:
        raise ValueError("Expected two backbones")
    margin = _values(z["margins"], (2, 64, 2, 2, 2, 10))
    vote = np.empty(margin.shape, np.int8)
    for i, r in enumerate(raw):
        saved = _values(r["kernel"], (512, 512))
        independent = _fit(r)
        np.testing.assert_allclose(saved, independent, atol=1e-8, rtol=0)
        replay = _margins(r, saved)
        np.testing.assert_allclose(replay, margin[i], atol=1e-12, rtol=0)
        vote[i] = _choices(_margins(r, independent), margin[i])
    _check({"vote": z["vote"]}, {"vote": vote})
    return vote


def recount(vote):
    expected = _SIGN.reshape(64, 2, 2, 2, 1)
    points = 1 + vote * expected
    return {
        "groups": points.reshape(2, 16, 4, 2, 2, 2, 10).sum((2, 3, 4, 5)) / 64,
        "overall": points.sum((1, 2, 3, 4)) / 1024,
        "language": points.sum((1, 3, 4)) / 512,
        "domain": points.reshape(2, 2, 32, 2, 2, 2, 10).sum((2, 3, 4, 5)) / 512,
        "disagreement": (vote.sum(4) != 0).mean((1, 2, 3)),
    }


def verify(raw, z, y):
    metrics = recount(decisions(raw, z))
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memofield_data as src

    sources = (7805, 7806, 7807, 7808)
    labels = ("qwen", "gemma", "policy", "score")
    q, g, z, y = (
        src.io.load(src.file(n, label), src.PINS[n])
        for n, label in zip(sources, labels, strict=True)
    )
    result = verify([q, g], z, y)
    metadata = {
        "run": 7809,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in sources],
        "layout": "Rebuild ridge weights from separately centered block inner products. Replay ten display-oriented margins, decisions and grouped accuracy with order disagreement.",
    }
    if save:
        src.io.save(src.file(7809, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
