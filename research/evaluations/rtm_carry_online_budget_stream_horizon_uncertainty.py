"""R5392. Can doubt about the sixth record overturn a dominant check?"""

import json

import numpy as np
import rtm_carry_online_budget_stream_horizon_bound as base

REG = "72e6038d6460aab1aee0a7198dd3ee8a061175a0"
LOCK = "77415220472d699455822dcaf7fe3d420d93bc362cce33ed98b958080556fa44"
NAMES = ("DH", "DHM", "DHU", "DHMU", "free")
DEST = base.f.ROOT / "rtm-autoresearch-5392-stream-horizon-uncertainty.json"


def dominance(scores):
    if (
        scores.ndim < 2
        or not scores.shape[0]
        or scores.shape[-1] % 2
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected finite scores for paired choices")
    a, b = scores[..., ::2], scores[..., 1::2]
    return np.all(a >= b, axis=0).astype(int) - np.all(a <= b, axis=0).astype(int)


def compare(v, sixth, rewards):
    if (
        v.shape[0] != 2
        or v.shape[2:] != sixth.shape
        or rewards.shape != (v.shape[1], 2, *sixth.shape)
        or not (
            ((v >= 0) & (v <= 1)).all()
            and np.isfinite(rewards).all()
            and ((sixth >= 0) & (sixth <= 61)).all()
        )
    ):
        raise ValueError("Inconsistent observations")
    d = abs(v[0] - v[1])
    h = np.broadcast_to(62 - sixth.astype(int), d.shape)
    m = v.mean(0)
    # min(m, 1-m) has exactly the same ordering as m(1-m), including symmetry.
    u = np.minimum(m, 1 - m)
    panels = np.stack([d, h, m, u])
    choices = [
        dominance(panels[idx]) for idx in ([0, 1], [0, 1, 2], [0, 1, 3], [0, 1, 2, 3])
    ]
    choices = np.stack([*choices, np.zeros_like(choices[0])], axis=-1)
    a, b = rewards[..., ::2, None], rewards[..., 1::2, None]
    selected = choices[:, None]
    y = np.where(selected == 1, a, np.where(selected == -1, b, np.maximum(a, b)))
    gain = y - y[..., :1]
    for weak, strong in ((0, 1), (0, 2), (1, 3), (2, 3), (3, 4)):
        assert (
            (choices[..., strong] == 0) | (choices[..., strong] == choices[..., weak])
        ).all()
        assert (y[..., strong] >= y[..., weak]).all()
    newly = (choices == 0) & (choices[..., :1] != 0)
    assert (np.where(newly[:, None], 0.0, gain) == 0).all()
    avg = y.mean((-3, -2)).swapaxes(1, 2) / 128
    delta = gain.mean((-3, -2)).swapaxes(1, 2) / 128
    shares = (choices == 0).mean((-3, -2))
    return avg, delta, shares


def report():
    old = base.score.bounds.read(base.DEST, LOCK)
    assert old["source"] == base.LOCK
    rows = []
    for i, total in enumerate(np.array(old["pathGain"])):
        values, sixth, h, b, _ = base.routes.load_inputs(False, i)
        rows.append(compare(values, sixth, total.mean(1)[:, :, h, b]))
    avg, delta, shares = map(np.array, zip(*rows))
    assert avg.shape == (4, 2, 8, 2, 5) and shares.shape == (4, 2, 8, 5)
    error = max(
        float(abs(avg[..., [0, -1]] - np.asarray(old["blocks"])[..., -2:]).max()),
        float(abs(shares[..., 0] - np.asarray(old["shares"])[..., 0]).max()),
        float(abs(avg - avg[..., :1] - delta).max()),
    )
    assert error < 1e-12, error
    mean = avg.mean((0, 1, 2))
    return {
        "run": 5392,
        "registration": REG,
        "source": LOCK,
        "hindsight": True,
        "methods": NAMES,
        "arms": old["arms"],
        "target": old["target"],
        "blocks": avg.tolist(),
        "shares": shares.tolist(),
        "extra": delta.tolist(),
        "mean": mean.tolist(),
        "excluded": (mean < np.array(old["target"])[:, None] - 1e-12).tolist(),
        "error": error,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
