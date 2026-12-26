"""R1706. Transfer trust decisions and measure paired one-reply corruption."""

import json
import sys

import numpy as np
import rtm_trust_cause_reply_paired_reader as trial
import rtm_trust_cause_transfer_score as old
import torch

prior, seal = old.prior, old.seal
arms = trial.ARMS


def read(lock):
    assert seal.sha(trial.PATH) == lock and seal.sha(trial.pairs.PATH) == trial.LOCK
    assert seal.sha(trial.fit.PATH) == trial.READER
    with (
        np.load(trial.PATH, allow_pickle=False) as f,
        np.load(trial.pairs.PATH, allow_pickle=False) as g,
    ):
        assert str(f["source"]) == str(g["source"]) == old.trial.SOURCE
        assert str(f["pairs"]) == trial.LOCK and str(f["reader"]) == trial.READER
        assert tuple(f["names"]) == arms and tuple(f["conditions"]) == trial.NAMES
        checks = json.loads(str(f["checks"]))
        assert len(checks) == 2 and all(
            max(x.values()) <= 1e-8 for x in checks.values()
        )
        np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
        assert float(f["restore"]) <= 1e-10
        z = g["joint"].reshape(3, -1, 4, 2)
        d, w, p = f["delta"], f["discount"], f["tool"]
    assert w.shape == p.shape == (2, 8, 16384) and w.min() >= 0 and w.max() <= 1
    forecasts = []
    factor = trial.fit.old.last.factor
    b, c, _ = factor(z[-1])
    for i, off in enumerate(z[:2]):
        a, r, _ = factor(off)
        np.testing.assert_allclose(
            d[i], np.where((a > 0) & (b > 0), r - c, 0), rtol=0, atol=1e-12
        )
        q = trial.pairs.base.forecasts(off, d[i])
        np.testing.assert_allclose(
            p[i], q[4] + w[i] * (q[0] - q[4]), atol=1e-10, rtol=0
        )
        np.testing.assert_array_equal(p[i, -1], q[4])
        vals = dict(zip(arms, p[i], strict=True))
        vals.update(half=q[1], undo=q[0], omit=z[2, ..., 1].sum(-1))
        forecasts.append({k: v.reshape(8, 32, 64) for k, v in vals.items()})
    return forecasts, d.reshape(2, 8, 32, 64), w.reshape(2, 8, 8, 32, 64)


def contrast(delta, weights, counts):
    live = (np.abs(delta) > 1e-12).all(0)
    results = {}
    for i, k in enumerate(arms):
        diff = weights[1, i] - weights[0, i]
        sign = trial.fit.old.last.direction(diff[live])
        results[k] = prior.score.compare(diff, live, counts) | {
            "higher": int((sign > 0).sum()),
            "lower": int((sign < 0).sum()),
            "ties": int((sign == 0).sum()),
            "original": float(weights[0, i][live].mean()),
            "flipped": float(weights[1, i][live].mean()),
        }
    return results


def report(lock):
    forecasts, d, w = read(lock)
    items, models, key = seal.load()
    path = seal.root / "rtm-autoresearch-1116-timing.json"
    assert seal.sha(path) == old.REF
    ref = json.loads(path.read_bytes())
    assert ref["commitment"] == key == old.trial.SOURCE
    counts = old.earlier.score.draws()
    panels = {}
    for name, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        rows = items[sl]
        outcomes = []
        for item in rows:
            v = item["version"]
            path = seal.target(v)
            assert seal.sha(path) == ref["outcomes"][str(v)]["sha256"]
            outcomes.append(old.earlier.decode(v, item, seal.b.fresh.read(path), key))
        y, phase = map(np.stack, zip(*outcomes, strict=True))
        valid = np.array([e["matched"] for e in rows], bool)
        delta = np.stack([v[sl][valid] for v in d]).reshape(2, 4, 2, 8, 64)
        ww = np.stack([[a[sl][valid] for a in v] for v in w]).reshape(2, 8, 4, 2, 8, 64)
        out = {"paired": contrast(delta, ww, counts)}
        controls = {
            k: np.array([e[field][k] for e in rows])
            for field in ("direct", "predictions")
            for k in rows[0][field]
        }
        controls.update(
            {
                m + "_" + kind: np.asarray(p)[sl]
                for m, rec in models.items()
                for kind, p in rec["predictions"].items()
            }
        )
        expected = ref["panels"][name]["brier"]
        assert len(controls) == 46 and set(controls) == set(expected)
        for k, v in controls.items():
            assert abs(((v - y) ** 2)[valid].mean() - expected[k]) < 1e-12
        for label, vec in zip(trial.NAMES, forecasts, strict=True):
            vals = {k: v[sl] for k, v in vec.items()}
            baseline = (
                controls if label == "original" else {"age_both": vals["no_relation"]}
            )
            out[label] = prior.evaluate(
                rows,
                y,
                phase,
                baseline,
                counts,
                vals,
                expected=57 if label == "original" else 12,
            )
        out["pass"] = all(out[k]["pass"] for k in trial.NAMES)
        panels[name] = out
    return {
        "run": 1706,
        "source": lock,
        "archive": key,
        "newTargets": 0,
        "primary": "internal",
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report(sys.argv[1]))
