"""R1733. Grade signed tool outcomes only after locking one-stop choices."""

import json
import sys

import numpy as np
import rtm_trust_cause_stop as fit
import torch

study, seal = fit.study, fit.seal
BASE = "0e6b064468f8ad4d7a3a88c3d1f522187b0601c76218a40fbeb9238ffb0fe196"


def load(lock):
    assert seal.sha(fit.PATH) == lock
    choices = study.load(fit.LOCK)
    limits = fit.early.thresholds(fit.early.opportunities(fit.early.read(True)))
    _, m = fit.features(fit.early.read(), limits)
    with np.load(fit.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == fit.fit.ARMS and str(f["source"]) == fit.LOCK
        assert f["matrix"].shape == (5, 2, 8, 8) and np.isfinite(f["matrix"]).all()
        assert f["losses"].shape == (5, 512) and np.isfinite(f["losses"]).all()
        assert (f["firstGrad"] > 0).all() and f["checks"].max() <= 1e-8
        np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
        np.testing.assert_array_equal(f["order"], fit.order())
        for k, v, c in zip(fit.fit.ARMS, f["offset"], f["chosen"], strict=True):
            assert np.isfinite(v).all() and np.abs(v).max() <= 2
            b = fit.expand(torch.from_numpy(v).reshape(2, 256, 8))
            np.testing.assert_array_equal(fit.choose(m + b), c)
            for t in range(8):
                prefix = c.reshape(len(c), 2 ** (t + 1), -1)
                assert ((prefix <= t) == (prefix[:, :, :1] <= t)).all()
            choices[k] = c
    for k in ("no_episode", "no_relation"):
        np.testing.assert_array_equal(choices[k], choices["value"])
    return choices


def report(lock):
    choices = load(lock)
    key, y, phase, valid, novel = study.held()
    raw = study.policies(fit.early.read(), y, choices)
    panels = study.summarize(raw, choices, "internal", phase, valid, novel)
    path = seal.root / "rtm-autoresearch-1731-early.json"
    assert seal.sha(path) == BASE
    ref = json.loads(path.read_bytes())
    for name, v in panels.items():
        for k, p in ref["panels"][name]["brier"].items():
            assert abs(v["brier"][k] - p) < 1e-12
        lower = 0 if name == "usual" else 128
        sl = slice(lower, lower + 128)
        good = valid[sl]
        actual = choices["internal"][sl][good]
        v["changed"] = {
            k: float(((actual != c[sl][good]) @ fit.early.MASS).mean())
            for k, c in choices.items()
        }
        control = v["effects"]["value"]
        win = all(
            study.trial.grade.score.better(s)
            for k, s in v["vs"].items()
            if k not in ("oracle", "delayed")
        )
        safe = control["mismatch"] >= 0 and all(
            q["n"] > 0 and q["gain"] >= 0
            for k, q in control["groups"].items()
            if k != "unaffected"
        )
        v["earlier"] = v["timing"]["internal"][-1] < v["timing"]["value"][-1]
        v["pass"] = bool(win and safe)
    return {
        "run": 1733,
        "source": lock,
        "seal": key,
        "exploratory": True,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), indent=2, sort_keys=True, allow_nan=False))
