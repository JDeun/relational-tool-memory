"""R5578–5579. Blind four-cell assignment under changed replies or changed schedules."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_cross_read as read
import rtm_carry_online_budget_confirmation_cross_reference as reference
import torch

from research.runtime import rtm_cross_match as match
from research.runtime.rtm_wide_interaction import controls

ROOT = Path(__file__).resolve().parents[1] / "results"
SOURCE = ROOT / "rtm-autoresearch-5575-confirmation-cross-input.npz"
REV = {
    "qwen": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    "gemma": "433813a669639fd7eaa83155828e9000ed357d53",
}
TASKS = ("reply", "schedule")
CASES = ("R5264", "R5473")


def path(name):
    return ROOT / f"rtm-autoresearch-{read.RUN[name] + 2}-confirmation-cross-match.json"


def validate(name, meta, cal, parent):
    if (
        meta["backbone"] != name
        or meta["revision"] != REV[name]
        or meta["run"] != read.RUN[name]
    ):
        raise ValueError("Different backbone")
    assert (
        cal["source"] == parent
        and cal["input"] == read.LOCK
        and cal["registration"] == reference.REG
    )
    assert meta["registration"] == read.REG and meta["source"] == read.LOCK
    assert cal["run"] == meta["run"] and cal["revision"] == REV[name]
    assert meta["ordinary"] == cal["ordinary"] == [6, 0] and meta["kinds"] == list(
        read.KINDS
    )
    assert len(meta["digests"]) == 5
    for data in (meta, cal):
        assert len(data["errors"]) == 5
        for err in data["errors"]:
            assert np.isfinite(list(err.values())).all() and max(err.values()) < 1e-8
            assert err["maxOff"] < 1e-10
            if name == "gemma":
                assert err["archived"] < 1e-8
                if data is cal:
                    assert err["offScaledBound"] < 1e-10
    rms = np.array(meta["rms"])
    np.testing.assert_allclose(rms[0], cal["twoSlot"], atol=1e-12, rtol=1e-12)
    for x, y in ((meta, rms[0]), (cal, cal["rms"])):
        np.testing.assert_allclose(
            np.array(x["scale"]) * rms[1:], y, atol=1e-12, rtol=1e-12
        )


def load(name):
    import rtm_carry_online_adapter as model

    tag = read.basename(name)
    src = ROOT / f"{tag}.json"
    ref = ROOT / f"{tag}-calibration.json"
    digests = [read.sha(src), read.sha(ref)]
    meta, cal = [json.loads(p.read_text()) for p in (src, ref)]
    validate(name, meta, cal, digests[0])
    inputs = read.read_inputs(SOURCE)
    reference.verify(meta, inputs)
    rows, ws = inputs[:2]
    with np.load(SOURCE) as f:
        key, idx = f["key"], f["index"]
        assert tuple(f["tasks"]) == TASKS and f["errors"].max() < 1e-10
    assert (
        idx.shape == (len(key), 2, 2)
        and idx.min() == 0
        and idx.max() == rows.shape[1] - 1
    )
    assert meta["rows"] == rows.shape[0] * rows.shape[1]
    mass, proj = [
        torch.tensor(meta[k], dtype=torch.float64) for k in ("mass", "projected")
    ]
    views = []
    for i, w in enumerate(ws):
        p = ROOT / f"{tag}-{i}.npz"
        digest = read.sha(p)
        assert digest == meta["digests"][i]
        digests.append(digest)
        with np.load(p) as f:
            assert int(f["run"]) == meta["run"] and str(f["revision"]) == REV[name]
            assert int(f["seedIndex"]) == i and str(f["weights"]) == meta["weights"][i]
            assert str(f["registration"]) == read.REG and str(f["source"]) == read.LOCK
            hidden, pre = f["reads"]
        shape = rows.shape[:2] + (16,)
        assert hidden.shape == pre.shape == shape
        writes = model.write(rows.reshape(-1, 2, 8), w)
        projection, coeff, plain = [
            v.numpy().reshape(shape) for v in controls(writes, mass, proj)
        ]
        if name == "qwen":
            np.testing.assert_allclose(projection, pre, rtol=1e-12, atol=1e-12)
        views.append([hidden, pre, coeff, plain])
    grids = rows.flatten(-2).numpy()[:, idx]
    additional = match.direct(grids)
    assert not additional[0][:, key[:, 1] == 1].any()
    assert not any(x.any() for x in additional[-3:])
    return key, idx, views, additional, digests, cal["scale"], meta["scale"]


def designs(idx, views, extra, scale):
    all_views = []
    for i, v in enumerate(scale):
        cells = np.stack([np.tanh(seed[i] * v)[:, idx] for seed in views])
        d = match.contrast(cells)
        np.testing.assert_array_equal(d, -match.contrast(cells[..., ::-1, :, :]))
        np.testing.assert_allclose(
            d, -match.contrast(cells[..., :, ::-1, :]), atol=1e-14, rtol=0
        )
        all_views.append(d)
    assert not all_views[3].any()
    return (*all_views, *(x[None] for x in extra))


def select(key, panel, task):
    return np.flatnonzero((key[:, 0] == panel) & (key[:, 1] == task))


def fit(key, features):
    coeff = []
    for x, d in zip(features, match.DIMS, strict=True):
        assert x.shape[-1] == d
        stats = []
        for i in range(4):
            ix = select(key, i, 0)
            _, _, w = match.balance(key[ix, 2])
            stats.append(match.moments(x[:, :, ix], w))
        coeff.append(np.stack([match.solve(stats, i) for i in range(4)]))
    return coeff


def evaluate(key, features, coeff, group, task, *, neutral=(3, 7, 8, 9)):
    ids = []
    values = []
    errors = []
    for i in range(4):
        ix = select(key, 4 * group + i, task)
        h, inverse, w = match.balance(key[ix, 2])
        part = []
        for x, bs in zip(features, coeff, strict=True):
            b = bs[i] if not group else bs.mean(0)
            scores, err = match.score(x[:, :, ix], b)
            errors.append(err)
            out = np.zeros((len(h), 3))
            np.add.at(out, inverse, scores.mean((0, 1)) * w[:, None])
            part.append(out)
        ids.extend([[i, int(n)] for n in h])
        values.append(np.stack(part, axis=1))
    rows = np.concatenate(values)
    means = rows.mean(0)
    for index in (*neutral, *([4] if task else [])):
        np.testing.assert_allclose(
            rows[:, index],
            np.broadcast_to([0.25, 0.5, 1.0], rows[:, index].shape),
            atol=1e-12,
            rtol=0,
        )
    loss, acc, _ = means.T
    return {
        "means": means.tolist(),
        "panels": [x.mean(0).tolist() for x in values],
        "rows": ids,
        "eligible": len(ids),
        "excluded": 1024 - len(ids),
        "histories": rows.tolist(),
        "orderError": max(errors),
        "aboveChance": bool(loss[0] < 0.25 and acc[0] > 0.5),
        "pass": bool(loss[0] < min(loss[1:]) and acc[0] > max(acc[1:])),
    }


def study(key, features):
    coeff = fit(key, features)
    result = {}
    for g, case in enumerate(CASES):
        result[case] = {
            task: evaluate(key, features, coeff, g, t) for t, task in enumerate(TASKS)
        }
    return {
        "beta": [x.tolist() for x in coeff],
        "betaTransfer": [x.mean(0).tolist() for x in coeff],
        "pass": all(x[t]["pass"] for x in result.values() for t in TASKS),
        **result,
    }


def report(name):
    key, idx, views, extra, digests, scale, old = load(name)
    data = study(key, designs(idx, views, extra, scale))
    other = study(key, designs(idx, views, extra, old))
    for case in CASES:
        for t in TASKS:
            np.testing.assert_array_equal(
                np.asarray(data[case][t]["means"])[4:],
                np.asarray(other[case][t]["means"])[4:],
            )
    return {
        "run": read.RUN[name] + 2,
        "registration": read.REG,
        "calibration": reference.REG,
        "source": read.LOCK,
        "digests": digests,
        "backbone": name,
        "revision": REV[name],
        "names": match.NAMES,
        "metrics": ["Brier", "accuracy", "ties"],
        "penalty": match.PENALTY,
        "axes": {
            "histories": "eligibleHistory view metric",
            "rows": "panel history",
            "beta": "view excludedPanel feature",
        },
        "primary": "four",
        "four": data,
        "two": other,
        "pass": data["pass"],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=read.RUN)
    args = p.parse_args()
    torch.set_num_threads(1)
    result = report(args.name)
    f = path(args.name)
    raw = (
        json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":"))
        + "\n"
    )
    if not f.exists():
        with f.open("x") as fp:
            fp.write(raw)
    assert f.read_text() == raw
    print(read.sha(f))
    print(result["pass"])
