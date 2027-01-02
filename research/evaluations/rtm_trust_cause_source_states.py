"""R1756–57. Recombine the state rows of two fixed joint predictions."""

import json

import numpy as np
import rtm_trust_cause_source_limit as limit
import torch

prev, reader, early = limit.prev, limit.reader, limit.early
MASK = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(float)
NAMES = ("internal", "direct", "no_episode")
LOCK = "adfe17c8ac4684498f170636189b29f7ea74d63cfdb8865e116cd5dca56a1690"


def recombine(a, b):
    def rows(v, w):
        return v.sum(-1, keepdims=True) + (w - v) @ MASK.T

    num = rows(a[..., 1], b[..., 1])
    den = rows(a.sum(-1), b.sum(-1))
    base = np.broadcast_to(a[..., 1].sum(-1, keepdims=True), num.shape)
    p = np.divide(num, den, out=base.copy(), where=den > 1e-14)
    assert den.min() > -1e-12 and p.min() > -1e-10 and p.max() < 1 + 1e-10
    return p, int((den <= 1e-14).sum())


def received(data, i, j, t):
    q, z = data
    if t < 0:
        return z[0, i, j][:, None]
    step = 2 ** (7 - t)
    bit = early.BITS[None, ::step, t]
    rate = early.RATES[t][early.PREFIX[None, ::step, t]]
    e = early.flip(rate, q[bit, i[:, None], j[:, None]])[..., None, None]
    return (1 - e) * z[bit, i[:, None], j[:, None]] + e * z[
        1 - bit, i[:, None], j[:, None]
    ]


def evaluate(sets, y, index, idx, arms, ref, prior):
    sums = {k: np.zeros(16) for k in NAMES}
    path = request = fallback = 0
    for t in range(-1, 8):
        local, j = np.nonzero(index[idx] == t)
        if not len(j):
            continue
        i = idx[local]
        count = 2 ** (t + 1)
        mass = early.MASS.reshape(count, -1).sum(1)
        immediate, n = recombine(*(z[0, i, j] for _, z in sets))
        fallback += n
        delayed, n = recombine(*(received(v, i, j, t) for v in sets))
        fallback += n
        now = (immediate - y[i, j, None]) ** 2
        wait = (delayed - y[i, j, None, None]) ** 2
        for k in NAMES:
            if t < 0:
                take = np.zeros((len(i), 1), bool)
            else:
                choose = ((arms[k][idx] >> t) & 1).reshape(len(idx), count, -1)
                assert (choose == choose[:, :, :1]).all()
                take = choose[local, :, 0].astype(bool)
            cost = np.where(take[..., None], now[:, None, :], wait)
            mean = np.einsum("ijk,j->ik", cost, mass)
            sums[k] += mean.sum(0)
            if k == "internal":
                request += mean.min(-1).sum()
                path += np.einsum("ij,j->", cost.min(-1), mass)
    n = len(idx) * 64
    for k in sums:
        sums[k] /= n
        for pos, m in [(0, "original"), (15, "all")]:
            assert abs(sums[k][pos] - ref[m]["means"][k]) < 1e-12
    direct = sums["direct"]
    better = min(direct[0], direct[-1])
    gains = {"request": float(better - request / n), "path": float(better - path / n)}
    assert gains["path"] >= gains["request"] - 1e-12
    assert (
        gains["path"] >= min(v["path"] for v in prior["gainVsFixed"].values()) - 1e-12
    )
    primary = sums["internal"][2]
    return {
        "fallbackCount": fallback,
        "brier": {k: v.tolist() for k, v in sums.items()},
        "oracleVsStrongerEndpoint": gains,
        "bestDirectMask": int(direct.argmin()),
        "gainVsBestDirect": float(direct.min() - primary),
        "gainVsSameDirect": float(direct[2] - primary),
        "gainVsOff": float(sums["no_episode"][2] - primary),
        "gainVsFaultOnly": float(sums["internal"][4] - primary),
    }


def report():
    path = reader.root / "rtm-autoresearch-1754-limit.json"
    ref = reader.root / "rtm-autoresearch-1753-source.json"
    assert reader.sha(path) == LOCK and reader.sha(ref) == limit.REF
    prior = json.loads(path.read_bytes())["panels"]
    ref = json.loads(ref.read_bytes())["panels"]
    data, y, valid, groups = prev.repair.load()
    assert reader.sha(prev.source.PATH) == limit.SOURCE
    with np.load(prev.source.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == ("latest", "all")
        sets = ((data[2], data[4]), (f["weight"][1], f["joint"][1]))
    panels = {}
    for b, _, arms in groups:
        panels[b] = {}
        for name, start in (("usual", 0), ("shifted", 128)):
            idx = np.flatnonzero(valid[start : start + 128]) + start
            assert len(idx) == 64
            panels[b][name] = evaluate(
                sets, y, data[1], idx, arms, ref[str(b)][name], prior[str(b)][name]
            )
    return {
        "runs": [1756, 1757],
        "newTargets": 0,
        "exploratory": True,
        "primaryMask": 2,
        "states": ["stable", "changed", "fault", "restored"],
        "prior": LOCK,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
