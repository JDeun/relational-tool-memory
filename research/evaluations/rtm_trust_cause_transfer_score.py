"""R1682. Score cause-only transfer from sealed schedules and signed outcomes."""

import json
import sys

import numpy as np
import rtm_timing_trial as earlier
import rtm_trust_cause_transfer as trial
import torch

seal = trial.timing
prior = trial.study.prior
REF = "c5aac7933fe28b26a4810a94acb73a03273dda686ac9be745a4ead0d2ab4549b"


def report(lock):
    assert seal.sha(trial.PATH) == lock
    items, models, key = seal.load()
    path = seal.root / "rtm-autoresearch-1116-timing.json"
    assert seal.sha(path) == REF
    ref = json.loads(path.read_bytes())
    assert ref["commitment"] == key == trial.SOURCE
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == key and str(f["weights"]) == trial.archive.LOCK
        assert max(json.loads(str(f["checks"])).values()) <= 1e-8
        np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
        names = f["names"].tolist()
        z = f["joint"].reshape(13, 8, 32, 64, 4, 2)
        assert set(names) == {
            "no_relation",
            *trial.KINDS,
            *("full_" + k for k in trial.KINDS),
        }
        values = dict(zip(names, z, strict=True))
    for k in trial.KINDS:
        np.testing.assert_allclose(
            values[k],
            trial.cause_only(values["no_relation"], values["full_" + k]),
            atol=1e-10,
            rtol=0,
        )
    counts = earlier.score.draws()
    panels = {}
    for name, i in (("usual", 0), ("shifted", 4)):
        sl = slice(i, i + 4)
        rows = items[sl]
        data = []
        for item in rows:
            v = item["version"]
            path = seal.target(v)
            assert seal.sha(path) == ref["outcomes"][str(v)]["sha256"]
            data.append(earlier.decode(v, item, seal.b.fresh.read(path), key))
        y, phase = map(np.stack, zip(*data, strict=True))
        controls = {
            k: np.array([e[field][k] for e in rows])
            for field in ("direct", "predictions")
            for k in rows[0][field]
        }
        assert len(controls) == 34
        controls.update(
            {
                m + "_" + kind: np.asarray(p)[sl]
                for m, rec in models.items()
                for kind, p in rec["predictions"].items()
            }
        )
        assert len(controls) == 46 and set(controls) == set(
            ref["panels"][name]["brier"]
        )
        forecasts = {k: v[sl, ..., 1].sum(-1) for k, v in values.items()}
        report = prior.evaluate(
            rows, y, phase, controls, counts, forecasts, expected=59
        )
        for k, v in ref["panels"][name]["brier"].items():
            assert abs(report["brier"][k] - v) < 1e-12
        valid = np.array([e["matched"] for e in rows], bool)
        ph = phase[valid].reshape(4, 2, 8, 64)
        gain = (forecasts["full_internal"] - y) ** 2 - (forecasts["internal"] - y) ** 2
        report["vsFull"] = trial.study.by_phase(
            gain[valid].reshape(ph.shape), ph, counts
        )
        panels[name] = report
    return {
        "run": 1682,
        "source": lock,
        "archive": key,
        "heldTargets": 16384,
        "newTargets": 0,
        "primary": "internal",
        "panels": panels,
        "pass": all(p["pass"] for p in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report(sys.argv[1]))
