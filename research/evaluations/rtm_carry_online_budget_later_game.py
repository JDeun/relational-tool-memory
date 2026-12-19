"""R4990. Fit the observation-dependent trust gate, preserving the R4985 choices."""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_coordinate_game as base

bound = base.bound
REG = "b0c7222b0b54ca45e7ee8b83e09349b02f3cec73"
LOCK = "cff2d47e07c58462e016561e409fa2caf072d3c0273890f31916fc2fd7b2acab"
GROUPS = tuple(f"{g}/{t}" for g in bound.GROUPS for t in ("initial", "later"))
LABELS = tuple(
    f"{g}/{s}/{a}"
    for g in GROUPS
    for s in ("00", "01", "10", "11")
    for a in ("usual", "fast")
)


def verify(b, c, keys, result):
    peak = 0.0
    guard = np.array([not k.endswith("/all") for k in keys])
    rows = []
    for j, r in enumerate(result["folds"] + [result["pooled"]]):
        train = [i for i in range(4) if i != j]
        assert r["train"] == train
        u = np.array([float(F(r["guards"].get(k, 0))) for k in keys])
        v = np.array([float(F(r["direction"].get(k, 0))) for k in LABELS])
        assert (
            u.min() >= 0
            and v.min() >= 0
            and abs(u[guard].sum() - 1) < 1e-14
            and abs(v.sum() - 1) < 1e-14
        )
        flat = b[train].mean(0).transpose(1, 0, 2).reshape(24, -1)
        use = c[train].diagonal(axis1=-2, axis2=-1).max((0, 2)).ravel() > 0
        assert use.sum() == r["active"] and not v[~use].any() and not u[~guard].any()
        peak = max(
            peak,
            abs((u @ flat)[use].max() - r["margin"]),
            abs((flat @ v)[guard].min() - r["margin"]),
        )
        w = v.reshape(4, 8) * r["step"]
        gains = np.array(
            [
                sum(b[i, h] @ w[h] - w[h] @ c[i, h] @ w[h] for h in range(4))
                for i in range(4)
            ]
        )
        peak = max(peak, abs(gains[train].mean(0)[guard].min() - r["trainMin"]))
        if j < 4:
            peak = max(peak, abs(gains[j] - r["gains"]).max())
            rows.append(gains[j])
    avg = np.mean(rows, 0)
    assert int((avg[guard] < 0).sum()) == result["losses"]
    peak = max(peak, abs(avg - result["means"]).max())
    assert peak < 1e-14
    return float(peak)


def test():
    keys = [f"g/{j}" for j in range(20)] + [f"{j}/all" for j in range(4)]
    b = np.full((4, 4, 24, 8), -0.25)
    c = np.broadcast_to(np.eye(8), (4, 4, 24, 8, 8)).copy()
    # Correction after a new observation is helpful, while early changes hurt.
    b[:, 3, :, 4] = 0.125
    result = base.scores(b, c, keys, LABELS)
    assert result["activeFolds"] == 4 and result["worst"] > 0
    assert result["pooled"]["direction"] == {LABELS[28]: "1"}
    verify(b, c, keys, result)
    collapsed = base.scores(b[:, ::2] + b[:, 1::2], c[:, ::2] + c[:, 1::2], keys)
    assert collapsed["pooled"]["status"] == "excluded"
    b[1, 3, 0, 4] = -1
    alt = base.scores(b, c, keys, LABELS)
    assert alt["folds"][1]["direction"] == result["folds"][1]["direction"]
    assert alt["folds"][1]["exactStep"] == result["folds"][1]["exactStep"]
    assert alt["folds"][1]["gains"][0] < 0
    return True


def report(folder):
    ref = bound.ROOT / "rtm-autoresearch-4985-coordinate-game.json"
    assert bound.sha(ref) == LOCK
    prev = json.loads(ref.read_text())
    files = []
    panels = []
    peak = projection = prefix = 0.0
    keys = prev["keys"]
    for i in range(4):
        p = folder / f"rtm-autoresearch-{4986 + i}-later.npz"
        before = bound.ROOT / f"rtm-autoresearch-{4981 + i}-corners.npz"
        files.append(bound.sha(p))
        with np.load(p) as z, np.load(before) as old:
            assert int(z["run"]) == 4986 + i and str(z["registration"]) == REG
            assert str(z["parent"]) == bound.sha(before) == prev["files"][i]
            assert (
                tuple(z["arms"]) == bound.ARMS and tuple(z["methods"]) == bound.METHODS
            )
            assert tuple(z["groups"]) == GROUPS and tuple(z["modes"]) == base.MODES
            assert z["keys"].tolist() == keys and z["counts"].shape == (2, 4)
            b, c = z["b"], z["c"]
            err = max(
                float(abs(x[:, ::2] + x[:, 1::2] - old[name]).max())
                for x, name in ((b, "b"), (c, "c"))
            )
            assert err == float(z["projection"]) < 1e-14 and float(z["error"]) < 1e-14
            projection = max(projection, err)
            prefix = max(prefix, float(z["prefix"]))
            assert prefix < 1e-8 and np.isfinite(b).all() and np.isfinite(c).all()
            panels.append((b, c))
    B, C = (np.stack(items) for items in zip(*panels, strict=True))
    data = {}
    for a, arm in enumerate(bound.ARMS):
        data[arm] = {}
        for r, mode in enumerate(base.MODES):
            methods = {}
            for m, label in enumerate(bound.METHODS):
                b, c = B[:, r, :, :, a, m], C[:, r, :, :, a, m]
                result = base.scores(b, c, keys, LABELS)
                peak = max(peak, verify(b, c, keys, result))
                methods[label] = result
                if r and m in (2, 6, 7):
                    assert result == data[arm]["separate"]["methods"][label]
            x = methods["internal"]
            wins = np.array(x["main"]) > np.array(
                [methods[k]["main"] for k in ("direct", "relationOff")]
            )
            data[arm][mode] = {
                "methods": methods,
                "wins": int(wins.all(0).sum()),
                "pass": bool(x["worst"] > 0 and wins.all()),
            }
    return {
        "run": 4990,
        "registration": REG,
        "keys": keys,
        "files": files,
        "source": LOCK,
        "results": data,
        "maxError": peak,
        "projection": projection,
        "prefix": prefix,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--check", action="store_true")
    p.add_argument("--folder", type=Path, default=bound.ROOT)
    if not __debug__:
        p.error("Assertions required")
    args = p.parse_args()
    assert test()
    print(
        json.dumps(
            True if args.check else report(args.folder),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
