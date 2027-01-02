"""R3401–3408. When does the asymmetric score veto even a calibrated correction?"""

import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results"
PATH = ROOT / "rtm-autoresearch-3270-replies.npz"
LOCK = "984aa1a4139c42ccbf00946f4162fa10d33395ed64ea8ffa94bbd1da63b9b9af"


def objective(p, q, alpha, penalty):
    r = p + alpha * (q - p)

    def cost(y):
        change = (r - y) ** 2 - (p - y) ** 2
        return change + penalty * max(change, 0)

    return (1 - q) * cost(0) + q * cost(1)


def exact():
    dead = 0
    for j in range(101):
        for k in range(101):
            p, q = F(j, 100), F(k, 100)
            dist = abs(q - p)
            for penalty in (0, 1):
                # Independently reconstruct the polynomial from three actual risks.
                full = objective(p, q, F(1), penalty)
                half = objective(p, q, F(1, 2), penalty)
                assert objective(p, q, F(0), penalty) == 0
                if not dist:
                    assert full == half == 0
                    continue
                square = 2 * full - 4 * half
                linear = full - square
                assert square > 0
                h, r = (1 - q, p) if q > p else (q, 1 - p)
                alpha = max(F(0), (dist - penalty * h * r) / (dist * (1 + penalty * h)))
                assert alpha == min(1, max(0, -linear / (2 * square)))
                risk = objective(p, q, alpha, penalty)
                assert risk == square * alpha**2 + linear * alpha and risk <= min(
                    0, full, half
                )
                if penalty:
                    dead += int(alpha == 0)
                else:
                    assert alpha == 1
    return {"pairs": 10201, "unchanged": 101, "zeroOptima": dead}


def stats(p, q, w, arrival):
    live = np.arange(64) >= arrival[:, None, None]
    assert (p >= 0).all() and (p <= 1).all() and (q >= 0).all() and (q <= 1).all()
    diff = abs(q - p)
    assert not diff[~np.broadcast_to(live, diff.shape)].any()
    h = np.where(q > p, 1 - q, q)
    r = np.where(q > p, p, 1 - p)
    zero = diff <= h * r
    alpha = np.divide(
        np.maximum(0.0, diff - h * r),
        diff * (1 + h),
        out=np.zeros_like(diff),
        where=diff > 0,
    )
    assert np.array_equal(alpha == 0, zero)
    assert alpha.max() <= 1.0
    actual = p + alpha * (q - p)
    harm0 = actual**2 - p**2
    harm1 = (actual - 1) ** 2 - (p - 1) ** 2
    loss = (1 - q) * (harm0 + harm0.clip(min=0)) + q * (harm1 + harm1.clip(min=0))
    formula = (1 + h) * (alpha * diff) ** 2 - 2 * alpha * diff * (diff - h * r)
    err = float(abs(loss - formula).max())
    assert err < 1e-15
    # Exclude zero displacements from both weighted denominators.
    count = w[..., None] * (live & (diff > 0))
    power = count * diff**2
    assert count.sum() > 0 and power.sum() > 0
    return {
        "weight": float(count.sum()),
        "zeroWeight": float((count * zero).sum()),
        "power": float(power.sum()),
        "zeroPower": float((power * zero).sum()),
        "zeroRate": float(np.average(zero, weights=count)),
        "zeroPowerRate": float(np.average(zero, weights=power)),
        "maxError": err,
    }


def report():
    assert hashlib.sha256(PATH.read_bytes()).hexdigest() == LOCK
    with np.load(PATH) as f:
        assert f["policies"][0] == "error" and f["runs"][-2:].tolist() == [3086, 3246]
        # No realized evaluation targets or private phase masks.
        p, q = f["first"][5:], f["second"][5:]
        w = f["weight"][5:, :, 0]
        u = f["arrival"][5:]
    rows = {}
    for i, n in enumerate((3086, 3246)):
        for j, e in enumerate(("usual", "shifted")):
            s = slice(j * 128, (j + 1) * 128)
            for t, k in enumerate(("alarm", "fourth")):
                rows[f"{n}/{e}/{k}"] = stats(
                    p[i, t, s], q[i, t, s], w[i, t, s], u[i, s]
                )
    total = {
        k: sum(v[k] for v in rows.values())
        for k in ("weight", "zeroWeight", "power", "zeroPower")
    }
    return {
        "run": 3408,
        "source": LOCK,
        "grid": exact(),
        "rows": rows,
        "totals": total,
        "zeroRate": total["zeroWeight"] / total["weight"],
        "zeroPowerRate": total["zeroPower"] / total["power"],
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
