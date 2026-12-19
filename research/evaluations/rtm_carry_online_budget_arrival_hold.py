"""R4701-4720. Hold one prediction on concurrent, matching confirmation."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_posterior_routed_score as prior
import torch

REGISTER = "5ae6e52791d20c22583f282fecaf3257146378c0"
REF = prior.study.ROOT / "rtm-autoresearch-4476-posterior-routed.json"
LOCK = "9add897c55f0c0159c5f61dcd4024f4d16a36e594b78149945f97588cd158d2c"
SEEDS = tuple(range(472001, 472007))
METHODS = (
    *prior.METHODS[:7],
    "heldFixed",
    "first",
    "original",
    "originalDirect",
    "originalOff",
    "fixed",
    "holdBoth",
    "holdCorrection",
)


def masks(steps, flips):
    arrival = steps[:, 5] + 2
    observed = (steps[:, 6] == arrival)[:, None, None]
    clock = np.arange(64) == arrival[:, None, None]
    same = ((flips >> 5) & 1) == 0
    both = np.broadcast_to(observed & clock, (*flips.shape, 64))
    match = both & same[..., None]
    corrected = both & ~same[..., None]
    assert np.array_equal(match | corrected, both) and not (match & corrected).any()
    assert both.sum(-1).max() <= 1
    return match, corrected, both


def check():
    s = np.tile(np.array([1, 2, 4, 5, 7, 9, 11, 13]), (4, 1))
    s[:, 6] = [11, 10, 12, 11]
    f = np.broadcast_to(np.arange(9) % 2 * 32, (4, 9))
    a, b, c = masks(s, f)
    assert a.sum() == 10 and b.sum() == 8 and c.sum() == 18
    assert a[0, 0, 11] and b[3, 1, 11] and not c[:, :, 12].any()
    for bit in [6, 7]:
        for left, right in zip((a, b, c), masks(s, f ^ (1 << bit)), strict=True):
            np.testing.assert_array_equal(left, right)


def report():
    assert prior.study.sha(REF) == LOCK
    ref = json.loads(REF.read_text())
    features, _, readers, weights, untied, info = prior.inputs(False)
    assert weights == ref["weights"] and untied == ref["untied"]
    assert prior.study.sha(prior.study.old.TABLE) == prior.study.old.TABLE_LOCK
    table = np.array(
        json.loads(prior.study.old.TABLE.read_text())["development"]["direction"][
            "beta"
        ]
    )
    coef = np.array([r["fraction"] for r in info["fit"]])
    opportunities = {}
    metadata = list(prior.score.study.old.metadata())

    def compute(panel, i, t):
        n, p, q, w, _, v, *_ = panel
        num, lock = prior.score.factor.alignment.SOURCES[i]
        file = prior.study.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
        assert prior.study.sha(file) == lock
        with np.load(file) as f:
            steps, flips = f["steps"], f["flips"]
        np.testing.assert_array_equal(steps[:, 6], v)
        same, correction, both = masks(steps, flips)
        count, error = prior.trace.prefix.audit(
            np.stack([same, correction, both], -1).astype(float), steps, flips
        )
        assert count > 0 and error == 0
        raw, errors = prior.gains(panel, i, t, features, readers, table, coef, False)
        assert not raw[10].any()
        held = np.where(same, 0.0, raw[[0, 1, 2, 3, 4, 5, 6, 11]])
        all_hold = np.where(both, 0.0, raw[0])
        fix_hold = np.where(correction, 0.0, raw[0])
        np.testing.assert_allclose(
            held[0] + fix_hold, raw[0] + all_hold, atol=1e-15, rtol=0
        )
        result = np.concatenate(
            [held, raw[[10, 0, 1, 5, 11]], all_hold[None], fix_hold[None]]
        )
        # Only predictability of a change is measured here. No labels are used.
        a = p[t]
        ab, ba = prior.score.study.cross_predictions(i)[:, t]
        gate = prior.route.conflict(a, q[t], ab, ba)
        ix = features[f"{n}_initial_index"].reshape(2, 256, 9)[t]
        live = same & (w[t, ..., None] > 0)
        h, j, k = np.where(live)
        z = np.tanh(readers[0][:, 0, ix[h, j]])
        c, r = np.moveaxis(coef * (1 - abs(z)) + np.maximum(z, 0), -1, 0)
        b = q[t, h, j, k]
        pred = b + np.where(gate[h, j, k], c * (ab[h, j, k] - b), r * (ba[h, j, k] - b))
        changed = np.zeros_like(same)
        changed[h, j, k] = (abs(pred - a[h, j, k]) > 1e-12).any(0)
        values = {}
        assert metadata[i][0] == n
        for label, mask in metadata[i][2].items():
            values[label] = {
                "eligible": int((live.any(1) & mask).sum()),
                "changed": int((changed.any(1) & mask).sum()),
                "mass": float((w[t, ..., None] * live * mask[:, None]).sum()),
            }
        opportunities[f"{n}/{prior.score.factor.seal.SCHEDULES[t]}"] = values
        return result, errors

    def validate(k, row):
        original = np.asarray(ref["rows"][k])
        return float(abs(row[8:13] - original[[10, 0, 1, 5, 11]]).max())

    out = prior.paired.evaluate(METHODS, SEEDS, compute, validate)
    assert len(out["tests"]) == 168
    return {
        "run": 4720,
        "registration": REGISTER,
        "original": LOCK,
        "observations": opportunities,
        **out,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check()
    if not p.parse_args().check:
        print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
