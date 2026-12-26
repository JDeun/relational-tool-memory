"""R1596. Distinguish detection utility from conditional forecast residuals."""

import json

import numpy as np
import rtm_carry_activity_score as prior
import rtm_carry_calibration as calibration
import torch

LOCK = "ea7a1c8f3b59910dd36ea843a93b7695862f7e7a81700c9bb61849cc057f8e70"
study, b, direct = prior.study, prior.b, prior.direct


def decompose(u, v, p, q, a, y):
    d = v - u
    before = u + d * p
    after = u + d * q
    detection = (a - p) ** 2 - (a - q) ** 2
    first = d**2 * detection
    second = 2 * d * (q - p) * (y - u - d * a)
    gain = (y - before) ** 2 - (y - after) ** 2
    np.testing.assert_allclose(gain, first + second, atol=1e-12, rtol=0)
    return {
        "detection": detection,
        "sensitivity": d**2,
        "weighted": first,
        "residual": second,
        "tool": gain,
    }


def summarize(rows, mask):
    out = {k: float(row[mask].mean()) for k, row in rows.items()}
    out["product"] = out["sensitivity"] * out["detection"]
    out["covariance"] = out["weighted"] - out["product"]
    out["n"] = int(mask.sum())
    out["residualContribution"] = float((rows["residual"] * mask).mean())
    return out


def report():
    path = study.root / "rtm-autoresearch-1595-activity.json"
    assert b.decoder.sha256_file(path) == LOCK
    previous = json.loads(path.read_bytes())
    frozen = b.fresh.read(study.PATH)
    source = b.fresh.read(study.source.study.PATH)
    assert (
        study.review.prior.digest(frozen) == prior.LOCK
        and study.review.prior.digest(source) == study.source.LOCK
    )
    vals = np.asarray(source["predictions"])
    u, v = vals[..., 1], vals[..., 4]
    p = np.asarray(source["mass"])[..., 1:].sum(-1)
    base = vals[..., 0]
    _, _, _, y, phase, _ = direct.load()
    a = np.isin(phase, [1, 2]).astype(float)
    assert np.isin(y, [0, 1]).all()
    masks = {k: phase == i for i, k in enumerate(direct.phases.NAMES)}
    all_rows = np.ones_like(y, dtype=bool)
    draws = prior.earlier.paired.draws()
    result = {}
    for m, d in frozen["models"].items():
        q = np.asarray(d["activity"]["review"])
        pred = np.asarray(d["predictions"]["review"])
        np.testing.assert_allclose(u + (v - u) * q, pred, atol=1e-12, rtol=0)
        np.testing.assert_allclose(u + (v - u) * p, base, atol=1e-12, rtol=0)
        components = decompose(u, v, p, q, a, y)
        stats = summarize(components, all_rows)
        intervals = {
            k: prior.earlier.paired.estimate(delta, draws, all_rows)["bounds"]
            for k, delta in components.items()
        }
        groups = {k: summarize(components, mask) for k, mask in masks.items()}
        assert (
            abs(
                sum(g["residualContribution"] for g in groups.values())
                - stats["residual"]
            )
            < 1e-12
        )
        row = {"overall": stats, "intervals": intervals, "phases": groups}
        if m in previous["models"]:
            ref = previous["models"][m]
            assert abs(stats["detection"] - ref["activity"]["all"]["mean"]) < 1e-12
            assert abs(stats["tool"] - ref["paired"]["removed"]["all"]["mean"]) < 1e-12
            panels = {}
            for i, k in enumerate(direct.phases.IDS):
                r = ref["panels"][k]
                best = r["brier"] + r["margins"][r["best"]]
                unlimited = float(
                    best
                    - np.minimum((y[i] - base[i]) ** 2, (y[i] - pred[i]) ** 2).mean()
                    + 1e-12
                )
                comp = {
                    name: calibration.certificate(
                        sign * p[i], base[i], pred[i], y[i], best
                    )
                    for name, sign in (("increasing", 1), ("decreasing", -1))
                }
                assert all(vv["gain"] <= unlimited + 1e-12 for vv in comp.values())
                panels[k] = comp | {"free": unlimited}
            row["panels"] = panels
        result[m] = row
    return {
        "run": 1596,
        "parent": LOCK,
        "newTargets": 0,
        "heldTargets": y.size,
        "models": result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
