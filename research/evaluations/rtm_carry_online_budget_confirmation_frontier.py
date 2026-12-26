"""R5504. Numerical ceilings for a fixed interpolation of the prior correction."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

REG = "cd827a0d23b0fdf4189a1499e124a7f754505f97"
ROOT = Path(__file__).resolve().parents[1] / "results"
SOURCES = (
    (
        "5498-confirmation-past",
        "4313439b3fe53bfd2180e380ed497fc255aff6664315d003047d08756ca01866",
    ),
    (
        "5502-confirmation-transfer",
        "046d6f375c30a3c76e28afebf912e16a659d56c110a04f46b46c630908700f45",
    ),
)
EPS = 1e-12
GRID = np.linspace(0, 1, 10001)


def polynomial(x):
    if x.shape[-1] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected zero, half and full gains")
    c, h, f = np.moveaxis(x, -1, 0)
    d = 4 * h - 2 * (c + f)
    if (d < -1e-14).any():
        raise ValueError("Gain must be concave")
    d = np.maximum(d, 0)
    return np.stack((c, f - c + d, d), axis=-1)


def gain(poly, a):
    c, b, d = np.moveaxis(poly, -1, 0)
    return c + a * (b - a * d)


def peak(poly):
    _, b, d = np.moveaxis(poly, -1, 0)
    return np.clip(
        np.divide(b, 2 * d, out=np.asarray(b > 0, dtype=float), where=d > 0), 0, 1
    )


def interval(p):
    # For a concave quadratic the admissible set is a single closed interval.
    x = float(peak(p))
    if gain(p, x) < -EPS:
        return None

    def edge(endpoint):
        if gain(p, endpoint) >= -EPS:
            return endpoint
        good, bad = x, endpoint
        for _ in range(64):
            mid = (good + bad) / 2
            if gain(p, mid) >= -EPS:
                good = mid
            else:
                bad = mid
        return good

    return [edge(0.0), edge(1.0)]


def intersect(bounds):
    if any(v is None for v in bounds):
        return None
    left = max(a for a, _ in bounds)
    right = min(b for _, b in bounds)
    return [left, right] if left <= right else None


def analyze(avg, guards):
    bounds = [interval(g) for g in guards]
    allowed = intersect(bounds)
    opt = float(peak(avg))
    best = float(gain(avg, opt))
    values = gain(avg, GRID)
    # The loss between an interior vertex and its closest grid point is at most d * h²/4.
    if not -1e-15 <= best - values.max() <= avg[2] * 2.5e-9 + 1e-15:
        raise ValueError("Grid maximum mismatch")
    valid = (gain(guards[:, None, :], GRID) >= -EPS).all(0)
    rate = score = None
    if allowed is not None:
        rate = float(np.clip(opt, *allowed))
        score = float(gain(avg, rate))
        assert (gain(guards, rate) >= -EPS - 1e-15).all()
        if valid.any():
            assert score >= values[valid].max() - 1e-15
    else:
        assert not valid.any()
    return {
        "rate": opt,
        "maximum": best,
        "gridGap": float(best - values.max()),
        "safeRate": rate,
        "safeMaximum": score,
        "safeInterval": allowed,
        "impossibleWindows": np.flatnonzero(gain(guards, peak(guards)) < -EPS).tolist(),
        "windows": bounds,
        "guardCoefficients": guards.tolist(),
        "meanCoefficients": avg.tolist(),
    }


def evaluate(j):
    name, key = SOURCES[j]
    data = (ROOT / f"rtm-autoresearch-{name}.json").read_bytes()
    assert sha256(data).hexdigest() == key
    doc = json.loads(data)
    assert doc["policies"][4:7] == ["zero", "half", "one"]
    blocks = np.array(doc["blocks"])
    windows = np.array(doc["guards"])
    if j:
        blocks = blocks.transpose(1, 0, 3, 4, 2, 5, 6)
        windows = windows.transpose(0, 2, 3, 1, 4, 5)
    assert blocks.shape == (4, 2, 2, 2, 4, 7, 8) and windows.shape == (2, 2, 2, 6, 7, 8)
    check = blocks.mean((0, 2, 3, 4))
    np.testing.assert_allclose(
        check, windows[:, :, :, 0].mean((1, 2)), atol=1e-12, rtol=0
    )
    block = polynomial(blocks[..., 4:7])
    guard = polynomial(windows[:, :, :, 1:, :, 4:7]).reshape(40, 7, 3)
    mean = block.mean((0, 1, 2, 3, 4))
    np.testing.assert_allclose(
        gain(mean[:, None], np.array([0, 0.5, 1])),
        np.array(doc["means"])[:, 4:7],
        rtol=0,
        atol=1e-12,
    )
    curves = {arm: analyze(mean[k], guard[:, k]) for k, arm in enumerate(doc["names"])}
    rates = peak(block)
    scores = gain(block, rates)
    return {
        "source": key,
        "curves": curves,
        "target": doc["target"],
        "windowOrder": doc["windows"][1:],
        "hindsight": float(scores.max(-1).mean()),
        "bestFixed": max(a["maximum"] for a in curves.values()),
        "blockRates": rates.tolist(),
        "blockMaxima": scores.tolist(),
    }


def report():
    a, b = map(evaluate, (0, 1))
    assert a["target"] == b["target"] and a["windowOrder"] == b["windowOrder"]
    common = {
        k: intersect([study["curves"][k]["safeInterval"] for study in (a, b)])
        for k in a["curves"]
    }
    return {
        "run": 5504,
        "registration": REG,
        "tolerance": EPS,
        "gridPoints": len(GRID),
        "guardAxes": "environment schedule error protected window",
        "blockAxes": "panel environment schedule error family readout",
        "polynomial": "c + b*a - d*a*a",
        "R5264": a,
        "R5473": b,
        "common": common,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
