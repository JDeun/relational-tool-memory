"""R2431–2432. Compare score ordering after training-only monotone calibration."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_isotonic as cal
import rtm_carry_online_current_trust_port_score as transfer
import torch

old = cal.old
port = cal.port
model = cal.model
TRAIN = "427de9a177e187381175414ab8662404334c1503d399789d5ee5204220be8dad"


def policies(ctx, lock):
    assert model.sha(cal.PATH) == lock
    j, wrong, common = old.verified(port.LOCK, ctx)
    with redirect_stdout(sys.stderr):
        check = cal.prepare(TRAIN)
    with np.load(cal.PATH) as f:
        assert set(check) == set(f.files)
        for k, v in check.items():
            np.testing.assert_array_equal(f[k], v)
        scores = f["alpha"]
    assert np.isfinite(scores).all() and scores.min() >= 0 and scores.max() <= 1
    old.data.rank.audit(np.moveaxis(scores, 0, -1)[:, :, old.data.rank.T], ctx[2])
    mapping = dict(zip(old.fit.READ, scores, strict=True))
    np.testing.assert_allclose(
        mapping["relationOff"], common["conditional"], rtol=0, atol=1e-12
    )
    alpha = {"original" if k == "internal" else k: v for k, v in common.items()}
    for k, v in mapping.items():
        if k != "relationOff":
            alpha["internal" if k == "internal" else "cal_" + k] = v
    return j, wrong, alpha


def report(replay, lock):
    ref = port.DATA.with_name("rtm-autoresearch-2418-trust.json")
    base = port.DATA.with_name("rtm-autoresearch-2408-rank.json")
    assert model.sha(ref) == transfer.REF and model.sha(base) == old.sweep.REF
    original = json.loads(ref.read_text())["profiles"]
    baseline = json.loads(base.read_text())["profiles"]
    ctx = old.score.test.prepare(replay)
    inputs = policies(ctx, lock)
    alpha = inputs[-1]
    early = ctx[4]["internal"]
    profiles = {}
    for key, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        idx = (*np.indices(stop.shape), stop)
        p = old.evaluate(replay, ctx, stop, inputs, baseline[key])
        for k, v in original[key]["brier"].items():
            assert abs(p["brier"]["original" if k == "internal" else k] - v) < 1e-13
        # Replace the legacy half-weight difference with the registered two-constant control.
        rows = p["gains"]
        del rows["relationOff"]["changed"]
        for k, v in rows.items():
            v["changed"] = old.mean(abs(alpha["internal"][idx] - alpha[k][idx]) >= 0.05)
        checks = old.prior.prev.gates(
            {
                (
                    "half"
                    if k == "relationOff"
                    else "relationOff"
                    if k == "conditional"
                    else k
                ): v
                for k, v in rows.items()
            },
            p["protected"],
        )
        p["checks"] = checks
        p["pass"] = all(checks.values())
        profiles[key] = p
    return {
        "run": 2432,
        "source": lock,
        "train": TRAIN,
        "reference": transfer.REF,
        "profiles": profiles,
        "draws": len(ctx[-1]),
        "pass": all(p["pass"] for p in profiles.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(old.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
