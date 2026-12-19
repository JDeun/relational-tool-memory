"""R4985. Independent slow checks of causal reads, projected policies and LP witnesses."""

import argparse
import json
from fractions import Fraction as F

import numpy as np
import rtm_carry_online_budget_coordinate_corners as mod
import rtm_carry_online_budget_coordinate_game as score


def clocks():
    steps = np.tile(np.arange(8) * 6, (256, 1))
    steps[:128, 6] = 32
    steps[128:192, 6] = 31
    flips = np.tile(np.r_[0, 1 << np.arange(8)], (256, 1))
    z = np.broadcast_to(np.array([0.25, -0.5])[:, None], (3, 5, 6, 2, 2)).copy()
    z[:, :, 2] = 0
    doc = {
        "steps": steps,
        "flips": flips,
        "indices": np.zeros((2, 2, 256, 9), int),
        "signals": z,
    }
    doc["indices"][1] = 1
    p = np.broadcast_to(np.arange(64) / 64, (256, 9, 64))
    a, b, _ = next(mod.axes(doc, 0, p))
    assert not a[..., :32].any() and not b[..., :32].any()
    doc["signals"][:, :, :2, 1, 0] *= -1
    p2 = p.copy()
    p2[..., 36:] = 1 - p2[..., 36:]
    aa, bb, _ = next(mod.axes(doc, 0, p2))
    assert np.array_equal(aa[..., :36], a[..., :36]) and np.array_equal(
        bb[..., :36], b[..., :36]
    )
    assert np.array_equal(bb[:, :6], b[:, :6]) and not np.array_equal(
        aa[:, :6], a[:, :6]
    )
    assert np.array_equal(aa[:, :, :192], a[:, :, :192])


def synthetic():
    rng = np.random.default_rng(498100)
    s = 40
    w = rng.random((12, s))
    w = w / w.sum(1)[:, None]
    x, y = rng.random((2, 3, 8, s))
    d = rng.random((2, s))
    r = rng.random(s)
    b, c, _ = mod.moments(x, y, d, r, w)
    q = mod.PROJECTION @ mod.head.VERTEX.T
    z = b @ q * 0.5
    g = z[..., None, :] + z[..., :, None] - q.T @ c @ q
    ref, _ = mod.head.moment(d, r, x + y - 1, w)
    assert abs(g - ref).max() < 1e-14
    # Compare against direct interpolation on a set of arbitrary corner policies.
    for _ in range(16):
        policy = rng.dirichlet(np.ones(3), 4)[:, 1:]
        low = (1 - y[..., None]) * policy[0] + y[..., None] * policy[1]
        high = (1 - y[..., None]) * policy[2] + y[..., None] * policy[3]
        step = (((1 - x[..., None]) * low + x[..., None] * high) * d.T).sum(-1)
        direct = (r**2 - (r - step) ** 2) @ w.T
        t = policy.ravel()
        assert abs(direct - (b @ t - t @ c @ t)).max() < 1e-14
    return float(abs(g - ref).max())


def audit():
    folder = score.bound.ROOT
    src = folder / "rtm-autoresearch-4985-coordinate-game.json"
    meta = json.loads(src.read_text())
    assert meta["registration"] == score.REG and meta["reference"] == score.LOCK
    keys = meta["keys"]
    guard = np.array([not k.endswith("/all") for k in keys])
    panels = []
    projection = prefix = err = 0.0
    for i, h in enumerate(meta["files"]):
        p = mod.path(folder, i)
        assert mod.head.sha(p) == h
        with np.load(p) as z:
            panels.append((z["b"], z["c"]))
            projection = max(projection, float(z["projection"]))
            prefix = max(prefix, float(z["prefix"]))
    B, C = (np.stack(q) for q in zip(*panels, strict=True))
    total = 0
    for a, arm in enumerate(score.bound.ARMS):
        for mode, name in enumerate(score.MODES):
            result = meta["results"][arm][name]
            for j, method in enumerate(score.bound.METHODS):
                b = B[:, mode, :, :, a, j]
                c = C[:, mode, :, :, a, j]
                r = result["methods"][method]
                rows = []
                for n, entry in enumerate(r["folds"] + [r["pooled"]]):
                    train = [i for i in range(4) if i != n]
                    assert entry["train"] == train
                    u = np.array([float(F(entry["guards"].get(k, 0))) for k in keys])
                    v = np.array(
                        [float(F(entry["direction"].get(k, 0))) for k in score.LABELS]
                    )
                    assert (
                        min(*u, *v) >= 0
                        and abs(u[guard].sum() - 1) < 1e-14
                        and not u[~guard].any()
                        and abs(v.sum() - 1) < 1e-14
                    )
                    matrix = b[train].mean(0).transpose(1, 0, 2).reshape(24, 16)
                    active = (
                        c[train].diagonal(axis1=-2, axis2=-1).max((0, 2)).ravel() > 0
                    )
                    assert active.sum() == entry["active"] and not v[~active].any()
                    upper = (u @ matrix)[active].max()
                    lower = (matrix @ v)[guard].min()
                    err = max(
                        err, abs(upper - entry["margin"]), abs(lower - entry["margin"])
                    )
                    p = v.reshape(2, 8) * entry["step"]
                    actual = np.array(
                        [
                            sum(
                                b[m, s] @ p[s] - p[s] @ c[m, s] @ p[s] for s in range(2)
                            )
                            for m in range(4)
                        ]
                    )
                    err = max(
                        err, abs(actual[train].mean(0)[guard].min() - entry["trainMin"])
                    )
                    if n < 4:
                        err = max(err, float(abs(actual[n] - entry["gains"]).max()))
                        rows.append(actual[n])
                    total += 1
                avg = np.mean(rows, 0)
                err = max(err, float(abs(avg - r["means"]).max()))
                assert int((avg[guard] < 0).sum()) == r["losses"]
            m = result["methods"]
            win = np.array(m["internal"]["main"]) > np.array(
                [m[k]["main"] for k in ("direct", "relationOff")]
            )
            assert int(win.all(0).sum()) == result["wins"]
            assert bool(win.all() and m["internal"]["worst"] > 0) == result["pass"]
    assert total == 240 and err < 1e-14
    return {
        "programs": total,
        "error": float(err),
        "prefix": prefix,
        "projection": projection,
        "source": mod.head.sha(src),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--check", action="store_true")
    if not __debug__:
        p.error("Assertions required")
    clocks()
    toy = synthetic()
    assert score.test()
    data = {} if p.parse_args().check else audit()
    print(
        json.dumps(
            {"toy": toy, "clocks": True, **data},
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
