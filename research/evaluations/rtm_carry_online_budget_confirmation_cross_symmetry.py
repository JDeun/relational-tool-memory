"""R5582. Test whether unequal cause identities explain direct matching under cyclic pooling."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_cross_direction as direction
import torch

base = direction.base
m = base.match
REG = "0e3b1cf46ebbdd4c9079496f04a3fa9c3e9324e9"
LOCKS = (
    "1a379618ce844b3edc1a19916b153f6f47b699f5fc71e3ba812e9bd0c1fcd066",
    "535d230db142eb68afe4bbe5ff2917eda84ae08e3118deace1859c5c9ec1e1c2",
)
DEST = base.ROOT / "rtm-autoresearch-5582-confirmation-cross-symmetry.json"
EDGES = (1e-12, 1e-9, 1e-6, 1e-3)


def reduce_rows(x, d):
    if d not in (1, 8) or x.shape[-1] not in (3 * d, 6 * d) or not np.isfinite(x).all():
        raise ValueError("Expected one or two blocks of three cause rows")
    return (x.reshape(*x.shape[:-1], -1, 3, d).sum(-2) / np.sqrt(3.0)).reshape(
        *x.shape[:-1], -1
    )


def lift(b, d):
    if b.ndim != 1 or len(b) not in (d, 2 * d):
        raise ValueError("Unexpected number of reduced coefficients")
    return np.repeat(b.reshape(-1, 1, d), 3, axis=1).ravel() / np.sqrt(3.0)


def refit(key, x, d):
    y = reduce_rows(x, d)
    parts = []
    traces = []
    for i in range(4):
        ix = base.select(key, i, 0)
        _, _, w = m.balance(key[ix, 2])
        parts.append(m.moments(y[:, :, ix], w))
        traces.append(np.trace(m.moments(x[:, :, ix], w)[:, :-1]) / x.shape[-1])
    coef = []
    for i in range(4):
        a = sum(v for j, v in enumerate(parts) if i != j)
        reg = m.PENALTY * sum(v for j, v in enumerate(traces) if i != j)
        assert reg > 0
        b = np.linalg.solve(a[:, :-1] + reg * np.eye(len(a)), a[:, -1])
        coef.append(b)
    return y, np.stack(coef)


def bins(key, x):
    if x.shape[-1] != 3:
        raise ValueError("Only the verification bit has three columns")
    rows = []
    for group in range(2):
        sums = np.zeros((5, 3))
        for i in range(4):
            ix = base.select(key, 4 * group + i, 0)
            _, _, w = m.balance(key[ix, 2])
            f = x[:, :, ix]
            r = np.linalg.norm(f, axis=-1)
            b = np.searchsorted(EDGES, r, side="left")
            feature = f.sum(-1)
            unit = np.divide(feature, r, out=np.zeros_like(r), where=r > 1e-12)
            mass = np.broadcast_to(w, r.shape) / (f.shape[0] * f.shape[1])
            for col, z in enumerate((mass, mass * feature * 0.5, mass * unit * 0.5)):
                sums[:, col] += np.bincount(b.ravel(), weights=z.ravel(), minlength=5)
        rows.append(sums.tolist())
    return rows


def compare(key, x, d, archive, view):
    original = np.array(archive["beta"][view])
    reduced, coef = refit(key, x, d)
    elevated = np.stack([lift(z, d) for z in coef])
    err = float(abs(elevated - original).max() / max(1, abs(original).max()))
    if err >= 1e-8:
        raise ArithmeticError(err)
    results = {}
    for g, case in enumerate(base.CASES):
        results[case] = {}
        for t, task in enumerate(base.TASKS):
            ref = archive[case][task]
            histories = []
            ids = []
            worst = 0.0
            close = 0
            all_rows = 0
            flips = 0
            for i in range(4):
                ix = base.select(key, g * 4 + i, t)
                h, inv, w = m.balance(key[ix, 2])
                b = coef[i] if not g else coef.mean(0)
                c = original[i] if not g else original.mean(0)
                a = np.clip(0.5 + x[:, :, ix] @ c, 0.0, 1.0)
                z = np.clip(0.5 + reduced[:, :, ix] @ b, 0.0, 1.0)
                worst = max(worst, float(abs(a - z).max()))
                near = abs(a - 0.5) <= 1e-9
                changed = np.sign(a - 0.5) != np.sign(z - 0.5)
                assert not (changed & ~near).any()
                close += int(near.sum())
                all_rows += near.size
                flips += int(changed.sum())
                scores, _ = m.score(reduced[:, :, ix], b)
                by = np.zeros((len(h), 3))
                np.add.at(by, inv, scores.mean((0, 1)) * w[:, None])
                histories.append(by)
                ids.extend([[i, int(n)] for n in h])
            assert ids == ref["rows"] and worst < 1e-9
            y = np.concatenate(histories)
            gap = y - np.array(ref["histories"])[:, view]
            results[case][task] = {
                "maxProbabilityError": worst,
                "maxHistoryError": abs(gap).max(0).tolist(),
                "means": y.mean(0).tolist(),
                "gap": gap.mean(0).tolist(),
                "nearTies": close,
                "orientationCount": all_rows,
                "signChanges": flips,
                "historyDifference": gap.tolist(),
            }
    return {
        "relativeCoefficientError": err,
        "beta": coef.tolist(),
        "original": original.tolist(),
        **results,
    }


def report():
    paths = (base.path("qwen"), direction.path("qwen"))
    assert tuple(map(base.read.sha, paths)) == LOCKS
    old, new = [json.loads(p.read_text()) for p in paths]
    assert new["parent"] == LOCKS[0] and new["registration"] == direction.REG
    assert base.read.sha(base.SOURCE) == base.read.LOCK
    with np.load(base.SOURCE) as data:
        key = data["key"]
        x = base.read.orient(data["x"]).flatten(-2).numpy()[:, data["index"]]
    bit, outer, norm, *_ = m.direct(x)
    bit, outer, norm = bit[None], outer[None], norm[None]
    results = {}
    for name, f, d, i in (
        ("bit", bit, 1, 4),
        ("outer", outer, 8, 5),
        ("normalized", norm, 8, 6),
    ):
        results["old." + name] = compare(key, f, d, old["four"], i)
    for mode, options in direction.MODES.items():
        for name, f, d, i in (("bit", bit, 1, 4), ("outer", outer, 8, 5)):
            v = direction.normalize(f, *options)
            results[mode + "." + name] = compare(
                key, v, d, new["results"][mode]["reply"], i
            )
    return {
        "run": 5582,
        "registration": REG,
        "parents": LOCKS,
        "views": results,
        "edges": EDGES,
        "bins": bins(key, bit),
        "axes": {
            "bins": "case interval mass/rawNumerator/unitNumerator",
            "historyDifference": "history Brier/accuracy/ties",
            "historyOrder": "as in respective parent",
        },
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    report_data = report()
    raw = (
        json.dumps(report_data, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as f:
            f.write(raw)
    assert DEST.read_text() == raw
    print(base.read.sha(DEST))
    print("coefficient and probability checks passed")
