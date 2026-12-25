"""Train a pair interaction using levels and changes in direction. No held-out panels."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_cut_rule as rule
from rtm_repair_memodaydory_corroborate import SEAL, C, row_order
from rtm_repair_memodaydory_field_fit import heads
from rtm_repair_memodaydory_site_fit import fit

REG = "472220dba9d49306fb2dd6bb18684c9aa4aa606e"
PLANS = ((28, 31, 33), (25, 28, 30))
META = {
    "registration": REG,
    "parent": SEAL,
    "threshold": C,
    "plans": list(map(list, PLANS)),
    "maxRatio": 0.05,
}


def shrink(x, t):
    if not np.isfinite(x).all() or not np.isfinite(t) or t < 0:
        raise ValueError("Expected finite scores and scale")
    return x / np.hypot(x, t) if t > 0 else np.zeros_like(x)


def interact(level, trend, relation, scales, length):
    if (
        any(
            x.shape != shape or x.dtype != np.float64
            for x, shape in (
                (level, (8,)),
                (trend, (8,)),
                (relation, (4,)),
                (scales, (3,)),
                (length, (8,)),
            )
        )
        or not np.isfinite(length).all()
        or (length <= 0).any()
    ):
        raise ValueError("Expected four finite pairs")
    u = (shrink(level, scales[0]) + shrink(trend, scales[1])) * 0.5
    q = shrink(relation, scales[2])
    partner = u.reshape(4, 2)[:, ::-1].ravel()
    message = np.arctanh(np.tanh(q.repeat(2)) * np.tanh(partner))
    cap = 0.05 * length.reshape(4, 2).min(1).repeat(2)
    a = np.where(abs(level) < C, cap * message, 0.0)
    return {
        "unary": u,
        "coupling": q,
        "message": message,
        "joint": u + message,
        "amplitude": a,
        "cap": cap,
    }


def displace(h, g, w, b, amp):
    v = rule.unit(w)
    if not v.any():
        raise ArithmeticError("No usable direction")
    delta = amp[:, None] * v
    changed = h + delta
    corrected = h.copy()
    restored = corrected + delta
    sign_reverse = h - delta
    return {
        "v": v,
        "laterWeight": b,
        "delta": delta,
        "post": changed,
        "effective": (changed != h).any(1),
        "before": rule.score(h, w),
        "score": rule.score(changed, w),
        "reverse": rule.score(sign_reverse, w),
        "erased": rule.score(corrected, w),
        "reapplied": rule.score(restored, w),
        "scalar": rule.projected(h, w, amp, v),
        "later": rule.score(g, b),
        "virtual": rule.projected(g, b, amp, v),
        "explicitVirtual": rule.score(g + delta, b),
    }


def plan(states, margin, layout, truth, sites):
    rows = row_order(layout)
    y = truth.ravel()[rows]
    earlier, h, g = [states[:8, j].reshape(64, -1)[rows].astype(float) for j in sites]
    data = heads(earlier, h, y)
    items = []
    for i in range(8):
        train = np.arange(8) != i
        b = fit(g[train], y[train])[0]
        signals = interact(
            data["level"][i],
            data["trend"][i],
            data["relation"][i],
            data["scales"][i],
            np.linalg.norm(h[i], axis=1),
        )
        changed = displace(h[i], g[i], data["weight"][i], b, signals["amplitude"])
        items.append({**signals, **changed})
    data.update({k: np.stack([t[k] for t in items]) for k in items[0]})
    data.update(rows=rows, base=margin[:8].ravel()[rows], source=h)
    if any(not np.isfinite(x).all() for x in data.values()):
        raise ArithmeticError("Nonfinite training trace")
    return data


def collect(root, dest):
    from rtm_repair_memodaydory_slope_prepare import design, targets

    if dest.exists():
        raise FileExistsError(dest)
    raw = io.load(root / "sites.json", SEAL)
    layout = design(984101)[1]
    truth = targets(984101)[0]
    dest.mkdir()
    data = {}
    for sites in PLANS:
        record = plan(raw["states"], raw["margin"], layout, truth, sites)
        data.update({f"p{sites[1]}_" + k: v for k, v in record.items()})
    io.save(dest / "fields.json", META, data)


def verify(folder, seal):
    path = folder / "fields.json"
    raw = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Unrecognized manifest")
    return {
        sites[1]: {
            k.split("_", 1)[1]: v
            for k, v in raw.items()
            if k.startswith(f"p{sites[1]}_")
        }
        for sites in PLANS
    }


if __name__ == "__main__":
    collect(*map(Path, sys.argv[1:]))
