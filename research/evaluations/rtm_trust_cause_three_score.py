"""R1749. Keep every three-verification comparison paired at history level."""

import json
import sys
from itertools import combinations

import numpy as np
import rtm_trust_cause_allowance_score as measure
import rtm_trust_cause_three as learn
import torch

audit = measure.audit
reader = learn.reader
study = learn.fit.study
REF = "81e418791d3534454c03a45fc886ad949a44116bacae5ba09c8b11c3ffa5a053"


def load(key):
    assert reader.sha(learn.PATH) == key
    _, margin, base, old = learn.held()
    with np.load(learn.plan.PATH, allow_pickle=False) as f:
        controls = dict(zip(learn.early.NAMES, f["mask"][3], strict=True))
    with np.load(learn.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == learn.NAMES and str(f["source"]) == learn.LOCK
        assert f["checks"].max() <= 1e-8 and (f["firstGrad"] > 0).all()
        assert f["losses"].shape == (5, 512) and np.isfinite(f["losses"]).all()
        assert f["matrix"].shape == (5, 2, 8, 8) and np.isfinite(f["matrix"]).all()
        np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
        np.testing.assert_array_equal(f["order"], learn.fit.order())
        np.testing.assert_array_equal(f["offset"][-1], old.numpy())
        for name, s, mask in zip(learn.NAMES, f["offset"], f["chosen"], strict=True):
            assert np.isfinite(s).all() and np.abs(s).max() <= 2
            choice = learn.choose(margin, torch.from_numpy(s).reshape(2, 256, 8))
            np.testing.assert_array_equal(choice, mask)
            controls[name] = mask
    for k in ("no_episode", "no_relation"):
        np.testing.assert_array_equal(controls[k], base)
    return controls


def realized(loss, benefit, index, mask):
    a = np.zeros_like(loss)
    used = np.zeros_like(mask, int)
    for t in range(8):
        use = (mask >> t) & 1
        used += use
        a += use[:, :, None] * (index == t)[:, None]
    assert (used == 3).all() and a.max() <= 1
    return np.einsum("ijk,j->ik", loss - benefit * a, learn.early.MASS)


def report(lock):
    controls = load(lock)
    doc, valid, gains, base, _ = audit.held()
    path = reader.root / "rtm-autoresearch-1747-allowance.json"
    assert reader.sha(path) == REF
    reference = json.loads(path.read_bytes())["budgets"]["3"]
    archive, data = reader.inputs()
    decoded = []
    for item in archive["entries"]:
        raw = audit.seal.target(item["version"])
        decoded.append(
            audit.trial.decode(item, reader.panel.b.fresh.read(raw), doc["seal"])
        )
    y, phase = [a.reshape(256, 64) for a in map(np.stack, zip(*decoded, strict=True))]
    novel = np.array([e["data"]["novel"] for e in archive["entries"]], bool).reshape(
        256, -1
    )[:, 0]
    loss, benefit, _ = study.paths(data, y)
    results = {}
    for k, mask in controls.items():
        r = realized(loss, benefit, data[1], mask)
        expected = base - measure.earned(gains, mask, 3)
        np.testing.assert_allclose(r.sum(1), expected, rtol=0, atol=1e-10)
        results[k] = r
    ordinary = np.einsum("ijk,j->ik", loss, learn.early.MASS)
    delta = np.einsum("ijk,j->ik", benefit, learn.early.MASS)
    results["uniform"] = ordinary - 3 * delta / 8
    fixed = {}
    for selected in combinations(range(8), 3):
        name = "fixed_" + "".join(str(t + 1) for t in selected)
        fixed[name] = ordinary - np.isin(data[1], selected) * delta
    np.testing.assert_allclose(
        sum(fixed.values()) / 56, results["uniform"], rtol=0, atol=1e-12
    )
    results.update(fixed)
    counts = study.trial.grade.prev.previous.old.earlier.score.draws()
    out = {}
    for name, start in (("usual", 0), ("shifted", 128)):
        sl = slice(start, start + 128)
        good = valid[sl]
        assert (good.reshape(4, 2, 16).sum(-1) == 8).all()

        def take(a, sl=sl, good=good):
            return a[sl][good].reshape(4, 2, 8, 64)

        def test(delta, mask=None, take=take):
            d = take(delta)
            return study.compare(
                d, np.ones_like(d, bool) if mask is None else take(mask), counts
            )

        brier = {k: float(take(v).mean()) for k, v in results.items()}
        for k, v in reference[name]["brier"].items():
            assert abs(brier[k] - v) < 1e-12
        pred = results["internal"]
        vs = {k: test(v - pred) for k, v in results.items() if k != "internal"}
        stable = np.broadcast_to(
            (np.arange(len(valid)) % 32 >= 16)[:, None], phase.shape
        )
        masks = {k: phase == i for i, k in enumerate(study.trial.grade.score.NAMES)}
        masks.update(
            stable=stable,
            dynamic=~stable,
            novel=np.broadcast_to(novel[:, None], phase.shape),
        )
        d = results["value"] - pred
        groups = {g: test(d, m) for g, m in masks.items()}
        mismatch = float(d[sl][~good].mean())
        win = all(study.trial.grade.score.better(s) for s in vs.values())
        safe = mismatch >= 0 and all(
            q["n"] > 0 and q["gain"] >= 0
            for k, q in groups.items()
            if k != "unaffected"
        )
        changed = {
            k: float(
                (
                    (v[sl][good] != controls["internal"][sl][good]) @ learn.early.MASS
                ).mean()
            )
            for k, v in controls.items()
        }
        out[name] = {
            "brier": brier,
            "vs": vs,
            "groups": groups,
            "mismatch": mismatch,
            "changed": changed,
            "pass": bool(win and safe),
        }
    return {
        "run": 1749,
        "source": lock,
        "trial": audit.REF,
        "panels": out,
        "exploratory": True,
        "pass": all(v["pass"] for v in out.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
