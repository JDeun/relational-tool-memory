"""R1840. Evaluate a shared tilt against the complete R1834 control set."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_trust_analog_learn_bound as reference
import rtm_trust_analog_learn_score as base
import rtm_trust_analog_tilt as tilt
import torch

ORIGINAL_VERIFY = base.verify
ORIGINAL_RISKS = base.risks
PRIMARY = "tilt_internal_after"


def verify(f, key, pair, training, ytrain, bank, old):
    assert tuple(f["names"]) == tilt.ARMS
    assert tuple(f["sources"]) == (tilt.learn.LOCK, tilt.exp.LOCK)
    np.testing.assert_array_equal(f["order"], tilt.exp.order().numpy())
    np.testing.assert_array_equal(f["states"], tilt.learn.schedule().numpy())
    np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
    assert f[key + "Checks"].max() < 1e-8
    x, z, pick = tilt.learn.inputs(
        pair, training, ytrain, bank[key + "Index"], bank[key + "Distance"]
    )
    prior = old[key][:, 1, :, 1]
    np.testing.assert_array_equal(prior, np.broadcast_to(pick, prior.shape))
    s = f[key]
    assert s.shape == (6, 2, 8, 1792, 4) and np.isfinite(s).all()
    for k in tilt.exp.KINDS:
        assert f[k + "Trace"].shape == (448,) and np.isfinite(f[k + "Trace"]).all()
        assert f[k + "W"].shape == (24, 8) and f[k + "Grad"] > 0
        if k in ("direct", "nonlinear"):
            w = torch.from_numpy(f[k + "W"])
            for i, features in enumerate((x, z)):
                v = tilt.score(None, features.flatten(0, 1), w, k)
                np.testing.assert_allclose(
                    v.numpy().reshape(8, -1, 4),
                    s[tilt.ARMS.index(k), i],
                    atol=1e-10,
                    rtol=0,
                )
    return s


def risks(scores, pair, y, e):
    original, s = scores
    rows = ORIGINAL_RISKS(original, pair, y, e)
    j, _ = tilt.causes.joint(pair, e)
    for arm, views in zip(tilt.ARMS, s, strict=True):
        for name, values in zip(("before", "after"), views, strict=True):
            tensor = torch.from_numpy(values)
            p, err = tilt.causes.verify(pair, e, tilt.factors(tensor).numpy())
            assert err < 1e-10 and p.min() >= -1e-12 and p.max() <= 1 + 1e-12
            np.testing.assert_allclose(
                p, tilt.predict(torch.from_numpy(j), tensor).numpy(), atol=1e-12, rtol=0
            )
            rows["tilt_" + arm + "_" + name] = (1 - e) * (
                p[:, 0] - y.ravel()
            ) ** 2 + e * (p[:, 1] - y.ravel()) ** 2
    return rows


def evaluate(lock):
    sha = tilt.mem.data.seal.sha
    path = tilt.mem.data.root / "rtm-autoresearch-1834-learn.json"
    assert sha(path) == reference.REF and sha(tilt.PATH) == lock
    prev = json.loads(path.read_text())["panels"]
    with np.load(tilt.PATH, allow_pickle=False) as new:

        def both(f, *args):
            return ORIGINAL_VERIFY(f, *args), verify(new, *args)

        with patch.multiple(base, PRIMARY=PRIMARY, verify=both, risks=risks):
            result = base.evaluate(reference.LOCK)
    for tag, panels in result["panels"].items():
        for name, period in panels.items():
            for rate, panel in period.items():
                for mode in ("matched", "mismatch"):
                    prev_rows = prev[tag][name][rate][mode]
                    new_rows = panel[mode]
                    assert len(new_rows) == len(prev_rows) + 12
                    for k, row in prev_rows.items():
                        assert abs(new_rows[k]["brier"] - row["brier"]) < 1e-12
    return result | {"run": 1840, "lock": lock, "previous": reference.REF}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(sys.argv[1]), sort_keys=True, allow_nan=False))
