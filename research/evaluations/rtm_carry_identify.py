"""R1629. Identify which hypothesis odds a single confirmation can change."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_confirmation_score as previous
import torch

check = previous.trial
trial = check.trial
study, b = check.study, check.b
PATH = check.PATH.with_name("rtm-autoresearch-1629-identify.npz")
MODES = ("primary", "positive", "agreement", "joint", "continuous")


def shift(a, c, include_fault):
    def pair(x):
        return x[..., 1], x[..., 0] + (x[..., 2] if include_fault else 0.0)

    p, q = pair(a)
    r, s = pair(c)
    valid = (p > 0) & (q > 0) & (r > 0) & (s > 0)
    i, j, k, l = (np.log(np.where(valid, v, 1.0)) for v in (p, q, r, s))
    return (k - l) - (i - j)


def audit(row, mix, law, e):
    first, prior, blank, obs, fault, same = row
    n = len(same)
    zeros = np.zeros((1, n, 3))
    state = check.timed.timing.state
    hazard = check.timed.timing.prior.hazards(mix[None])

    def run(values):
        likelihood = np.empty((1, n))
        post = state.kernel(values, zeros, onset=hazard, observation_out=likelihood)[2][
            0
        ]
        return post.sum(-1), likelihood[0]

    full, p = run(row)
    np.testing.assert_allclose(full, law.sum(-1), rtol=0, atol=1e-12)
    rows = []
    for k in np.flatnonzero(same != 1):
        dropped = fault.copy()
        dropped[k] = blank[k]
        altered = same.copy()
        altered[k] = 1.0
        alt, q = run((first, prior, blank, obs, dropped, altered))
        raw = alt[k]
        s = same[k]
        # Predictive joint mass of the report and cause before normalization.
        updated = full[k] * p[k] / q[k]
        np.testing.assert_allclose(updated[:2], raw[:2] * s, rtol=1e-10, atol=1e-14)
        valid = bool(raw[1] > 0 and raw[0] > 0)
        invariant = float(shift(raw, full[k], False))
        assert abs(invariant) < 1e-10
        likelihood = updated[2] / raw[2] if raw[2] > 0 else s
        assert 0.01 - 1e-10 <= likelihood <= 0.99 + 1e-10
        a = raw[0] + raw[2]
        f = raw[2] / a if a > 0 else 0.0
        delta = -np.log1p(f * (likelihood / s - 1)) if a > 0 and raw[1] > 0 else 0.0
        assert abs(delta - e[k]) < 1e-10 and (s - 0.5) * e[k] >= -1e-12
        rows.append([k, s, likelihood, f, invariant, delta - e[k], float(valid)])
    return np.array(rows)


def directions(before, after, same):
    primary = shift(before, after, False)
    joint = shift(before, after, True)
    checked = same != 1
    return np.stack(
        (
            primary * checked,
            checked.astype(float),
            np.sign(same - 0.5) * checked,
            joint * checked,
            primary,
        )
    )


def prepare(folder):
    ref = previous.load()
    with np.load(check.PATH, allow_pickle=False) as f:
        evidence = f["evidence"]
        checked = f["checked"]
    assert b.decoder.sha256_file(trial.PATH) == check.previous.LOCK
    with np.load(trial.PATH, allow_pickle=False) as f:
        scores = f["contrast"]
    data, x = trial.timing.read()
    law = x.numpy().reshape(384, 64, 3, 2)
    before = np.array([r["before"] for r in data["sets"][4:]]).reshape(law.shape)
    mix, _ = study.timed.inputs()
    weights = study.timed.ratios(mix)
    audits = []
    directions_by_row = []
    out = np.empty((5, 5, 384, 64))
    for g, row in enumerate(check.timed.timing.prior.records(folder, 4, 16)):
        np.testing.assert_array_equal(checked[g], row[-1] != 1)
        audits.append(audit(row, mix, law[g], evidence[g]))
        signals = directions(before[g].sum(-1), law[g].sum(-1), row[-1])
        directions_by_row.append(signals)
        idle, paths, _ = study.split.review.spans(row)
        live = trial.active(study.timed.adjust(idle, paths, weights)[1])
        d = scores[:, g]
        masks = [
            check.policy(d, e, checked[g] if i < 4 else np.ones_like(checked[g]))[:, 0]
            for i, e in enumerate(signals)
        ]
        masks.append(check.policy(d, evidence[g], checked[g])[:, 0])
        z = check.forecast(law[g], live, d, np.stack(masks, axis=1))
        out[:, :, g] = z[:, :5]
        for i, m in enumerate(trial.READERS):
            np.testing.assert_allclose(
                z[i, -1], ref[m]["support"].reshape(384, 64)[g], rtol=0, atol=1e-12
            )
        if g % 96 == 95:
            print(g + 1, flush=True)
    assert g == 383 and 0 <= out.min() <= out.max() <= 1
    return {
        "predictions": out.reshape(5, 5, 3, 128, 64),
        "audit": np.stack(audits),
        "signals": np.stack(directions_by_row),
        "names": np.array(MODES),
        "readers": np.array(trial.READERS),
        "source": np.array(previous.LOCK),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    result = prepare(parser.parse_args().folder)
    trial.prior.trial.freeze(PATH, result)
    t = result["audit"].reshape(-1, 7)
    print(t[:, 6].sum(), abs(t[:, 4:6]).max(0), np.unique(t[:, 1], return_counts=True))
