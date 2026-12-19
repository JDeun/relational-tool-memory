"""R1127. Value of perfect cause information in the bounded model and a phase diagnostic."""

import numpy as np
import rtm_timing_limit as study
import torch

score = study.score
TARGET = 0.0005
GRID = (0.0, study.EPS, 0.001, 0.005, 0.01, 1.0)


def factors(law):
    assert law.shape[-2:] == (3, 2) and law.min() >= 0
    np.testing.assert_allclose(law.sum((-1, -2)), 1.0, rtol=0, atol=1e-10)
    pi = law.sum(-1)
    center = law[..., 1].sum(-1)
    q = np.divide(
        law[..., 1],
        pi,
        out=np.broadcast_to(center[..., None], pi.shape).copy(),
        where=pi > 0,
    )
    d = q - center[..., None]
    h = np.maximum(0, (-np.sign(d)[..., None] * d[..., None, :]).max(-1))
    return center, pi, d, h


def signal(pi, d, h, eps):
    assert 0 <= eps <= 1
    if eps == 0:
        r = np.zeros_like(d)
    else:
        radius = eps / (np.sqrt(h * h + eps) + h)
        r = np.clip(d, -radius, radius)
    assert np.max(r * r + 2 * abs(r) * h) <= eps + 1e-12
    value = (pi * r * (2 * d - r)).sum(-1)
    assert value.min() >= -1e-12
    return r, value


def threshold(pi, d, h):
    lo, hi = 0.0, 1.0

    def best(e):
        return signal(pi, d, h, e)[1].mean()

    if best(hi) < TARGET:
        return None
    for _ in range(52):
        mid = (lo + hi) / 2
        if best(mid) >= TARGET:
            hi = mid
        else:
            lo = mid
    assert best(lo) < TARGET <= best(hi)
    return hi


def panel(law, matched, phase, y):
    p, pi, d, h = factors(law)
    assert y.shape == p.shape == phase.shape and matched.shape == p.shape[:1]
    cause = np.where((phase == 1) | (phase == 2), phase, 0).astype(int)

    def pick(x):
        return np.take_along_axis(x, cause[..., None], axis=-1)[..., 0]

    def average(x):
        return {
            "all": float(x.mean()),
            "matched": float(x[matched].mean()),
            "unmatched": float(x[~matched].mean()),
        }

    values = {}
    real = {}
    prev = np.zeros_like(p)
    for eps in GRID:
        r, v = signal(pi, d, h, eps)
        assert np.min(v - prev) >= -1e-12
        prev = v
        values[str(eps)] = average(v)
        if eps in (study.EPS, 1.0):
            proposal = p + pick(r)
            if eps == study.EPS:
                bound = study.limit(law, np.clip(p + pick(d), 0, 1))[0]["direction"]
                np.testing.assert_allclose(proposal, bound, rtol=0, atol=1e-12)
            delta = (p - y) ** 2 - (proposal - y) ** 2
            real[str(eps)] = average(delta) | {
                "byPhase": {
                    n: float(delta[matched][phase[matched] == j].mean())
                    for j, n in enumerate(score.direct.phases.NAMES)
                }
            }
    np.testing.assert_allclose(prev, (pi * d * d).sum(-1), atol=1e-12, rtol=0)
    return {
        "ideal": values,
        "phaseRevealed": real,
        "unsupported": int((pick(pi) == 0).sum()),
        "minimumEpsilon": threshold(pi, d, h),
        "enoughUnderModel": values[str(study.EPS)]["all"] >= TARGET,
    }


def report():
    _, x = study.trial.read()
    law = x.numpy().reshape(*study.trial.replay.shape, 3, 2)
    _, _, t, y, phase, _ = score.direct.load()
    rows = {
        name: panel(*args)
        for name, *args in zip(score.direct.phases.IDS, law, t, phase, y, strict=True)
    }
    return {
        "run": 1127,
        "heldTargets": int(y.size),
        "newTargets": 0,
        "source": study.trial.TRAIN,
        "threshold": TARGET,
        "panels": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    study.b.decoder.print_report(report())
