"""R1708. Hold the discount fixed, compare both recovery targets, decompose noise."""

import json
import sys

import numpy as np
import rtm_trust_cause_reply_full as trial
import torch

seal, prior, old = trial.seal, trial.paired.prior, trial.paired.old
REF = "58aa25e239f8926060af50950250d0d5b0f90b76a16852ec6f09a6d1aa8a47cd"


def equal_mix(left, right, omit, y, counts):
    mean = (left + right) / 2
    variance = (left - right) ** 2 / 4
    mse = (mean - y) ** 2
    total = ((left - y) ** 2 + (right - y) ** 2) / 2
    np.testing.assert_allclose(total, mse + variance, atol=1e-12, rtol=0)
    return {
        "brier": float(total.mean()),
        "meanBrier": float(mse.mean()),
        "noisePenalty": float(variance.mean()),
        "meanEqualsOmit": bool(np.allclose(mean, omit, rtol=0, atol=1e-10)),
        "maxDiff": float(abs(mean - omit).max()),
        "vsOmit": prior.score.compare(
            (omit - y) ** 2 - total, np.ones_like(y, bool), counts
        ),
    }


def report(lock):
    assert seal.sha(trial.PATH) == lock
    path = seal.root / "rtm-autoresearch-1706-paired.json"
    assert seal.sha(path) == REF
    ref = json.loads(path.read_bytes())
    assert ref["source"] == trial.LOCK
    doc = trial.prepare()
    with np.load(trial.PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    forecasts, _, _ = trial.paired.read(trial.LOCK)
    items, models, key = seal.load()
    assert key == ref["archive"] == old.trial.SOURCE
    path = seal.root / "rtm-autoresearch-1116-timing.json"
    assert seal.sha(path) == old.REF
    targets = json.loads(path.read_bytes())["outcomes"]
    counts = old.earlier.score.draws()
    panels = {}
    for name, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        rows = items[sl]
        data = []
        for item in rows:
            v = item["version"]
            path = seal.target(v)
            assert seal.sha(path) == targets[str(v)]["sha256"]
            data.append(old.earlier.decode(v, item, seal.b.fresh.read(path), key))
        y, phase = map(np.stack, zip(*data, strict=True))
        valid = np.array([e["matched"] for e in rows], bool)
        out = {}

        def select(v, valid=valid):
            return v[valid].reshape(4, 2, 8, 64)

        for label, q, tool in zip(
            trial.trial.NAMES, forecasts, doc["tool"], strict=True
        ):
            baseline = {k: v[sl] for k, v in q.items()}
            if label == "original":
                baseline.update(
                    {
                        k: np.array([e[field][k] for e in rows])
                        for field in ("direct", "predictions")
                        for k in rows[0][field]
                    }
                )
                baseline.update(
                    {
                        m + "_" + kind: np.asarray(p)[sl]
                        for m, rec in models.items()
                        for kind, p in rec["predictions"].items()
                    }
                )
            else:
                baseline["age_both"] = baseline["no_relation"]
            expected = ref["panels"][name][label]["brier"]
            assert set(baseline) == set(expected)
            for k, v in baseline.items():
                assert abs(((v - y) ** 2)[valid].mean() - expected[k]) < 1e-12
            controls = {
                ("cause_" + k if k in trial.ARMS else k): v for k, v in baseline.items()
            }
            vals = dict(zip(trial.ARMS, tool[:, sl], strict=True))
            result = prior.evaluate(
                rows,
                y,
                phase,
                controls,
                counts,
                vals,
                expected=len(expected) + len(vals),
            )
            result["vsCauseByPhase"] = old.trial.study.by_phase(
                select((baseline["internal"] - y) ** 2 - (vals["internal"] - y) ** 2),
                select(phase),
                counts,
            )
            out[label] = result
        omit = select(forecasts[0]["omit"][sl])
        out["equal"] = {}
        for i, k in enumerate(trial.ARMS):
            for prefix, left, right in (
                ("full", *doc["tool"][:, i, sl]),
                ("cause", forecasts[0][k][sl], forecasts[1][k][sl]),
            ):
                out["equal"][prefix + "_" + k] = equal_mix(
                    select(left), select(right), omit, select(y), counts
                )
        out["pass"] = all(out[k]["pass"] for k in trial.trial.NAMES)
        panels[name] = out
    return {
        "run": 1708,
        "archive": key,
        "source": lock,
        "newTargets": 0,
        "primary": "internal",
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report(sys.argv[1]))
