"""R896. Reopen a strongly rejected or accepted record after four requests."""

import numpy as np
import rtm_pair_trust_error as error
import torch

trial, b = error.trial, error.b


def revise(r, on, off, bit, rate):
    if bit is None:
        return off + r * (on - off)
    pos = np.where(bit, 1 - rate, rate)
    q = r * pos / (r * pos + (1 - r) * (1 - pos))
    return off + q * (on - off)


def summary(mask, benefit):
    count = mask.reshape(12, 4, 8).sum(-1)
    total = (mask * benefit).reshape(12, 4, 8).sum(-1)
    indices = (
        np.arange(12)[None, :, None],
        np.random.default_rng(89601).integers(4, size=(50000, 12, 4)),
    )
    den = count[indices].sum((1, 2))
    assert np.all(den > 0)
    draws = total[indices].sum((1, 2)) / den
    return {
        "mean": float(benefit[mask].mean()),
        "bounds": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def evaluate(x, t, y):
    r, off, on, p = trial.choice.decode(x)
    np.testing.assert_allclose(revise(r, on, off, None, 0), p, atol=1e-12, rtol=0)
    truth = t[..., None]
    correct = np.where(truth, on, off)
    wrong = np.where(truth, off, on)
    np.testing.assert_allclose(
        revise(r, on, off, truth, 0), correct, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(revise(r, on, off, ~truth, 0), wrong, atol=1e-12, rtol=0)
    restored = revise(r, on, off, None, 0.05)
    np.testing.assert_allclose(restored, p, atol=1e-12, rtol=0)
    groups = {}

    def loss(pred):
        return ((pred - y) ** 2)[..., 4:].mean(-1)

    for label, mask, initial, wrong_first in (
        ("return", r[..., 0] < 0.2, off, t),
        ("withdraw", r[..., 0] > 0.8, on, ~t),
    ):
        changed = mask & wrong_first
        fixed = loss(initial)
        gain = fixed - loss(correct)
        np.testing.assert_array_equal(gain[mask & ~wrong_first], 0)
        summary_all = summary(mask, gain)
        a = summary_all["mean"]
        c = float((fixed - loss(wrong))[mask].mean())
        zero = a / (a - c) if a != c else None
        rows = {}
        for rate in (0, 0.01, 0.05, 0.1):
            raw = (1 - rate) * loss(correct) + rate * loss(wrong)
            soft = (1 - rate) * loss(revise(r, on, off, truth, rate)) + rate * loss(
                revise(r, on, off, ~truth, rate)
            )
            hard = float((fixed - raw)[mask].mean())
            np.testing.assert_allclose(hard, a + (c - a) * rate, rtol=0, atol=1e-12)
            rows[str(rate)] = {
                "hardGain": hard,
                "softGain": float((fixed - soft)[mask].mean()),
                "softVsMixture": float((loss(p) - soft)[mask].mean()),
            }
        groups[label] = {
            "n": int(mask.sum()),
            "byPanel": mask.sum(-1).tolist(),
            "changed": int(changed.sum()),
            "changedByPanel": changed.sum(-1).tolist(),
            "onChanged": float(gain[changed].mean()) if changed.any() else None,
            "fixedBrier": float(fixed[mask].mean()),
            "mixBrier": float(loss(p)[mask].mean()),
            "all": summary_all,
            "errorAtTie": zero if zero is not None and 0 <= zero <= 1 else None,
            "deliveryError": rows,
            "pass": bool(
                changed.sum() >= 8 and a >= 0.0005 and summary_all["bounds"][0] > 0
            ),
        }
    return {"groups": groups, "maxRestorationError": float(np.abs(restored - p).max())}


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(
        {
            "run": 896,
            "newTargets": 0,
            "heldTargets": 3072,
            "simulatedNotices": True,
            **evaluate(*error.data()),
        }
    )
