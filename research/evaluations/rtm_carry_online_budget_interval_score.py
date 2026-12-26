"""R3334–3336. Matched scoring and verification of interval-specific training."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_interval as fit
import rtm_carry_online_budget_order_checks as checks
import torch

score = checks.score
data = score.data


def verify_batch(d, rows):
    x, keep, b, a = fit.batch(d, rows)
    # Alter every target and forecast in both held-out panels.
    scrambled = {k: v.copy() for k, v in d.items()}
    for key in ("first", "second"):
        scrambled[key][5:] = 1 - scrambled[key][5:]
    scrambled["targets"][5:] = ~scrambled["targets"][5:]
    altered = rows.copy()
    altered[5:] = 0
    for u, v in zip((x, keep, b, a), fit.batch(scrambled, altered), strict=True):
        assert torch.equal(u, v)
    # Reconstruct mixed probabilities without using summed moments.
    w = d["weight"][:5, :, 0]
    t = np.arange(64)
    p, q = d["first"][:5], d["second"][:5]
    y = d["targets"][:5, None, :, None, :]
    u, v = d["arrival"][:5], d["nextStep"][:5]
    rng = np.random.default_rng(333401)
    alpha = rng.random((2560, 2, 9))
    use = (v > u)[..., None] & (t >= v[..., None])
    values = alpha.reshape(5, 2, 256, 2, 9, 1)
    fraction = np.where(use[:, None, :, None], values[:, :, :, 1], values[:, :, :, 0])
    mixed = p + fraction * (q - p)
    gain = w * ((p - y) ** 2 - (mixed - y) ** 2).sum(-1)
    algebra = (b.numpy() * alpha - a.numpy() * alpha**2).sum(1)
    np.testing.assert_allclose(gain.reshape(2560, 9), algebra, rtol=0, atol=1e-14)
    return int(keep.sum()) * 9


def report():
    assert (
        data.sha(score.REF)
        == "a98ea6447c738db0f109a23c652acdaef7da7d48f1a8859d4c7240e52555d192"
    )
    ref = json.loads(score.REF.read_text())
    d, x = score.fit.inputs()
    count = verify_batch(d, x)
    tests = fit.previous.stages(d, x)
    with np.load(fit.PATH) as z, np.load(fit.fit.base.rank.PATH) as base:
        np.testing.assert_array_equal(z["active"], fit.batch(d, x)[1].numpy())
        for name, test in zip(fit.previous.STAGES, tests, strict=True):
            checks.validate_readers(
                z, name, test.numpy().reshape(-1, 16), base["h"][3] / base["scale"]
            )
    with patch.object(fit.previous, "output", return_value=fit.PATH):
        first, second, audits = score.read(fit.fit.SEED, tests)
    table, _ = score.trial.evaluate(d, first, second)
    for k, v in table.items():
        np.testing.assert_allclose(
            v[[5, 8, 9]], np.array(ref["rows"][k])[[5, 8, 9]], atol=1e-15, rtol=0
        )
    result = score.summarize(table)
    wins = sum(
        bool(v[0] > ref["rows"][k][0]) for k, v in table.items() if k.endswith("/all")
    )
    passed = (
        result["conditionPass"]
        and wins >= 5
        and result["mean"][0] >= ref["mean"][0]
        and result["losses"][0] <= ref["losses"][0]
    )
    return {
        "run": 3336,
        "source": data.sha(fit.PATH),
        "baseline": data.sha(score.REF),
        "methods": score.METHODS,
        "trainingReads": count,
        "priorWins": wins,
        "audit": audits,
        "pass": passed,
        **result,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
