"""R1263–64. Hindsight ceilings under a per-history read and interval budget."""

import json

import numpy as np
import rtm_age_panel_trial as trial
import torch

seal, b = trial.seal, trial.b
LOCK = "ec178917d7f9f0d543bb8ff08bff416f88b6341dc855a1f35c28d4e83b5c7d41"
HEAD = "72d9d86af21577741b92513dfbe3008e9894fe88"
REFERENCE = ("time_linear", "time_bilinear", "time_reverse")


def frontier(delta):
    """Max sum of selected improvements with at most k reads on each row."""
    assert delta.ndim == 2 and np.isfinite(delta).all()
    n, t = delta.shape
    # Each cell uses exactly j intervals and k reads up to the current time.
    off = np.full((n, 3, t + 1), -np.inf)
    off[:, 0, 0] = 0
    on = np.full_like(off, -np.inf)
    for d in delta.T:
        wait = np.maximum(off, on)
        nxt = np.full_like(on, -np.inf)
        nxt[:, 1:, 1:] = np.maximum(on[:, 1:, :-1], off[:, :-1, :-1]) + d[:, None, None]
        off, on = wait, nxt
    best = np.maximum.accumulate(
        np.maximum.accumulate(np.maximum(off, on), axis=1), axis=2
    )
    any_k = np.c_[np.zeros(n), np.sort(np.maximum(delta, 0), axis=1)[:, ::-1].cumsum(1)]
    assert (best[:, 2] <= any_k + 1e-12).all()
    np.testing.assert_allclose(any_k[:, :3], best[:, 2, :3], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        any_k[:, -1], np.maximum(delta, 0).sum(1), atol=1e-12, rtol=0
    )
    return {"one": best[:, 1], "two": best[:, 2], "free": any_k}


def summarize(losses):
    base = losses["age_both"]
    assert base.shape == (64, 64) and len(losses) == 20
    best = min(
        (k for k in losses if k not in seal.MODELS), key=lambda k: losses[k].mean()
    )
    fixed = float(base.mean() - losses[best].mean())
    curves = {}
    for k in (*REFERENCE, *seal.MODELS):
        gains = frontier(base - losses[k])
        curves[k] = {s: z.mean(0) / 64 for s, z in gains.items()}
    rows = {}
    for k, arms in curves.items():
        rows[k] = {}
        for schedule, gain in arms.items():
            direct = np.maximum.reduce([curves[m][schedule] for m in REFERENCE])
            assert gain[0] == 0 and (np.diff(gain) >= -1e-12).all()
            ok = np.where(gain - fixed >= 0.0005)[0]
            rows[k][schedule] = {
                "gain": gain.tolist(),
                "minReads": int(ok[0]) if ok.size else None,
                "fixedGap8": float(gain[8] - fixed),
                "directGap8": float(gain[8] - direct[8]),
                "directGap": (gain - direct).tolist(),
            }
    return {"best": best, "fixed": fixed, "rows": rows}


def report():
    prior = json.loads((seal.root / "rtm-autoresearch-1044-trial.json").read_bytes())
    items, models, key = seal.load()
    assert key == prior["commitment"] == LOCK
    truth = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        summary = prior["outcomes"][str(v)]
        assert seal.sha(path) == summary["sha256"]
        archive = b.fresh.read(path)
        assert summary["publication"] == archive["publication"] == HEAD
        truth.append(trial.decode(v, item, archive, key)[0])
    y = np.stack(truth)
    valid = np.array([e["matched"] for e in items], bool)
    assert valid.shape == (8, 32) and (valid.sum(1) == 16).all()
    pred = {
        k: np.array([e["predictions"][k] for e in items])
        for k in items[0]["predictions"]
    }
    pred.update({k: np.array(m["predictions"]) for k, m in models.items()})
    panels = {}
    for name, i in (("usual", 0), ("shifted", 4)):
        sl = slice(i, i + 4)
        loss = {k: (v[sl][valid[sl]] - y[sl][valid[sl]]) ** 2 for k, v in pred.items()}
        for k, v in loss.items():
            assert abs(v.mean() - prior["panels"][name]["brier"][k]) < 1e-12
        panels[name] = summarize(loss)
    joint = {}
    for s in ("one", "two", "free"):
        rows = [p["rows"][k][s] for p in panels.values() for k in models]
        joint[s] = {
            "minReads": max(v["minReads"] for v in rows)
            if all(v["minReads"] is not None for v in rows)
            else None,
            "fixedPass8": all(v["fixedGap8"] >= 0.0005 for v in rows),
            "directPass8": all(v["directGap8"] >= 0.0005 for v in rows),
        }
    return {
        "runs": [1263, 1264],
        "eligible": False,
        "postHoc": True,
        "newTargets": 0,
        "source": key,
        "primary": "two",
        "joint": joint,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
