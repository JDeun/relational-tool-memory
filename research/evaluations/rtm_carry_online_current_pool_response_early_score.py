"""R3055–3058. Change only the frozen reader inside the pre-observation adjustment."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_early_input as export
import rtm_carry_online_current_pool_response_opportunity as prior
import rtm_carry_online_current_pool_response_transfer_score as transfer
import torch

prev, extra, first = prior.prev, prior.extra, prior.first
NAMES = (*transfer.MODELS, *(n + "-linear" for n in transfer.MODELS), "noExtra")
COLUMNS = ("return", "fourth", "firstThree")
OLD = (
    "a969aacd4dab690970809235c12bd3b524926c487510e04b46e568e520bb9db1",
    "0876bac54666a849e9b179aab0edfabe4b0b39c05206ebe7f26015758a7ca051",
    "be3d86187f6f9a0dbaa2cbc7c45fe8f910b9acb660cbbd03b90de972d9e55143",
)
INPUT = "4035730e60494d3712c6e3456c30203a63755d8abf28e4a4f2c142b21be1cfab"


def signals(locks):
    assert len(locks) == 3 and export.old.sha(export.PATH) == INPUT
    expected, unique, index = export.prepare()
    with np.load(export.PATH) as d:
        assert set(d.files) == set(expected)
        for k, v in expected.items():
            np.testing.assert_array_equal(v, d[k])
    x, w = expected["x"], expected["w"]
    local = prev.fit.train.old.score.test
    assert export.old.sha(local.PATHS["0.8B"]) == local.LOCKS[0]
    with np.load(export.old.READ) as r, np.load(local.PATHS["0.8B"]) as ref:
        raw = {
            "0.8B": r["scores"][0, unique],
            "0.8B-linear": transfer.linear(x, w, ref["mixed"], ref["scale"]),
        }
        oldids = np.flatnonzero(r["inputs"][:, 1, 3] == 1)
        np.testing.assert_array_equal(r["ordinary"], [6, 0])
    _, i, j = np.intersect1d(unique, oldids, assume_unique=True, return_indices=True)
    assert len(i) > 0 and len(i) == (x[:, 1, 3] == 1).sum()
    assert export.old.sha(export.old.PATH) == transfer.INPUT
    with np.load(export.old.PATH) as r:
        np.testing.assert_array_equal(x[i], r["x"][j])
        np.testing.assert_array_equal(w, r["w"])
    checks = {}
    for k, (name, stem) in enumerate(transfer.PORTS.items()):
        old = prev.ROOT / f"rtm-autoresearch-{stem}.npz"
        path = prev.ROOT / f"rtm-autoresearch-{int(stem[:4]) + 182}{stem[4:]}.npz"
        assert export.old.sha(old) == OLD[k] and export.old.sha(path) == locks[k]
        with np.load(old) as r, np.load(path) as f:
            assert str(f["input"]) == INPUT and int(f["unique"]) == len(x)
            assert str(f["backbone"]) == name and tuple(f["names"]) == (
                "internal",
                "relationOff",
                "linearized",
            )
            for field in ("mixed", "scale", "revision", "backbone", "compact"):
                np.testing.assert_array_equal(f[field], r[field])
            a = f["scores"]
            assert a.shape == (3, len(x), 4) and np.isfinite(a).all()
            assert (
                abs(f["checks"]).max() < 1e-8
                and f["off_error"] < 1e-8
                and not a[1].any()
            )
            np.testing.assert_array_equal(f["ordinary"], [6, 0])
            gap = float(abs(a[:, i] - r["scores"][:, j]).max())
            assert gap < 1e-8
            np.testing.assert_allclose(
                a[2], transfer.linear(x, w, f["mixed"], f["scale"]), rtol=0, atol=1e-10
            )
            raw[name] = a[0]
            raw[name + "-linear"] = a[2]
            checks[name] = {
                "revision": str(f["revision"]),
                "seconds": f["seconds"].tolist(),
                "overlap": len(i),
                "gap": gap,
            }
    return np.tanh(np.stack([raw[k] for k in NAMES[:-1]], 1))[index], checks


def adjust(x, early, anchor, signal, mlp, mean, doc):
    assert not doc["projection"]["zero"][0]
    p = np.array(doc["projection"]["matrix"])[:, 0]
    theta = np.array(doc["theta"])[0]
    resid = signal - mean[..., None, :] - (mlp @ p)[..., None, :]
    resid = np.concatenate([resid, np.zeros_like(resid[..., :1, :])], axis=-2)
    coeff = resid @ theta
    add = np.einsum("hspmj,hsptj->hspmt", coeff, x)
    u = np.where(early[:, :, :, None], (anchor[:, :, :, None] + add).clip(0, 1), 0.0)
    np.testing.assert_array_equal(u[:, :, :, -1], anchor)
    return u


def evaluate(n, row, features, docs, signal):
    _, project, parent, src, ref = docs
    key = str(n)
    cell = np.array(src["fits"][key]["cell"])
    w = np.array(ref["fits"][key]["weights"]["common"]["theta"])[0]
    initial = np.array(parent["fits"][key]["theta"])[extra.BASE]
    doc = project["fits"][key]
    x, z, _, _, anchor, early = extra.stage(features, cell, w, initial)
    np.testing.assert_array_equal(features[1][:, :, :, 0], signal[:, :, :, 0])
    mean = cell[first.prior.cells(x)][..., 0, :]
    u = adjust(x, early, anchor, signal, z[:, :, :, extra.BASE], mean, doc)
    original, b, y, masks, steps, flips = row[0][1]
    late = original[:, :, :, extra.BASE : extra.BASE + 1]
    base = b[:, None, :, None]
    p = late + u * (base - late)
    off = p[:, :, :, -1:]
    g = x[:, :, :, None, :, 15].clip(0, 1)
    v = off + g * (p - off)
    fourth = x[..., 0, 1, None, None] == 1
    pred = np.stack((v, np.where(fourth, v, off), np.where(fourth, off, v)), -2)
    assert not np.where(
        early[:, :, :, None, None, :], 0, pred - late[..., None, :]
    ).any()
    assert pred.min() >= -1e-12 and pred.max() <= 1 + 1e-12
    checks = prior.audit(pred, steps, flips)
    target = y[:, None, None, None, None, :]
    gain = (base[..., None, :] - target) ** 2 - (pred - target) ** 2
    scores = np.einsum("hspmkt,p->hsmkt", gain, prev.old.W)
    return (np.einsum("hsmkt,lht->hslmk", scores, masks), masks.sum(-1)), checks


def report(lock, *locks):
    path = prev.ROOT / "rtm-autoresearch-3050-opportunity.json"
    assert export.old.sha(path) == lock
    source = json.loads(path.read_text())
    docs = prior.sources(source["source"])
    signal, info = signals(locks)
    data, features = first.prior.materials()
    scores = []
    checks = {}
    for i, n in enumerate(prev.TRIALS):
        s, checks[n] = evaluate(n, data[i], features[i], docs, signal[i])
        scores.append(s)
    rows = {}
    for key, old, count, by, m in first.study.partial.aggregate(scores, source):
        before = np.array(old["byTrial"])
        np.testing.assert_allclose(
            by[:, 0], before[:, 0, [1, 4, 3]], atol=1e-13, rtol=0
        )
        np.testing.assert_allclose(
            by[:, -1],
            np.broadcast_to(before[:, 0, :1], by[:, -1].shape),
            atol=1e-13,
            rtol=0,
        )
        np.testing.assert_allclose(
            by[:, :, 1] + by[:, :, 2], by[:, :, 0] + by[:, -1:, 0], atol=1e-13, rtol=0
        )
        rows[key] = {
            "counts": count.tolist(),
            "byTrial": by.tolist(),
            "means": dict(zip(NAMES, m.tolist(), strict=True)),
        }
    return {
        "run": 3058,
        "source": lock,
        "ports": locks,
        "input": INPUT,
        "columns": COLUMNS,
        "trials": prev.TRIALS,
        "models": NAMES,
        "checks": checks,
        "transfer": info,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, indent=2, allow_nan=False))
