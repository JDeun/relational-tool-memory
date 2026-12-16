"""R966. Evaluate a change signal independently of the policy it drives."""

import json

import numpy as np
import rtm_retention_trial as trial
import torch

plan, score = trial.plan, trial.score


def optimum(applied, soft, y):
    delta = applied - soft
    slope = float(2 * ((applied - y) * delta).mean())
    curve = float((delta**2).mean())
    alpha = float(np.clip(slope / (2 * curve), 0, 1)) if curve else 0.0
    gain = alpha * slope - alpha**2 * curve
    np.testing.assert_allclose(
        gain,
        ((applied - y) ** 2 - (applied - alpha * delta - y) ** 2).mean(),
        atol=1e-13,
        rtol=0,
    )
    return {
        "slope": slope,
        "curvature": curve,
        "alpha": alpha,
        "fullGain": slope - curve,
        "bestGain": gain,
        "belowMargin": gain < 0.0005,
    }


def collect():
    entries, key = trial.load()
    all_pairs = []
    for v in trial.versions:
        if (v - 949) % 8 >= 4:
            continue
        group = []
        left, right = [entries[str(j)] for j in (v, v + 4)]
        phase = plan.phases(v, left)
        opposite = plan.phases(v + 4, right)
        labels = [
            trial.decode(j, entries[str(j)], key, trial.b.fresh.read(trial.target(j)))
            for j in (v, v + 4)
        ]
        for i, matched in enumerate(left["matched"]):
            if not matched:
                continue
            cells = [e["cells"][i] for e in (left, right)]
            cut = int(plan.paths.divergence(*cells).min())
            pair = []
            for j, cell in enumerate(cells):
                _, a, q, c, _ = cell["p"]
                t = [phase, opposite][j][i]
                pair.append([t, labels[j][i], a, q, c, np.arange(64) < cut])
            if 2 in phase[i]:
                pair.reverse()
            group.append(pair)
        assert len(group) == 8
        all_pairs.append(group)
    return key, np.asarray(all_pairs).reshape(2, 4, 8, 2, 6, 64)


def report():
    key, raw = collect()
    phase, y, a, q, c, blind = np.moveaxis(raw, -2, 0)
    assert not (phase[..., 0, :] == 2).any() and not (phase[..., 1, :] == 1).any()
    active = phase == 1
    lag = np.zeros_like(q)
    lag[..., 1:] = q[..., :-1]
    indices = (
        np.arange(2)[None, :, None, None],
        np.arange(4)[None, None, :, None],
        np.random.default_rng(94901).integers(8, size=(50000, 2, 4, 8)),
    )
    gains = {
        k: score.contrasts((p - active) ** 2 - (q - active) ** 2, phase, indices)
        for k, p in (("vsConstant", 7 / 64), ("vsLag", lag))
    }
    delta = q[..., 0, :] - q[..., 1, :]
    assert np.all(delta[blind[..., 0, :] == 1] == 0)
    mask = active[..., 0, :]
    comparison = score.describe(
        np.stack([delta, delta], axis=-2), (phase == 1) | (phase == 2), indices
    )
    bound = optimum(a, c, y)
    path = trial.root / "rtm-autoresearch-949-retention.json"
    original = json.loads(path.read_bytes())
    assert original["commitment"] == key
    np.testing.assert_allclose(
        bound["fullGain"],
        original["results"]["matched"]["softVsApply"]["all"]["gain"],
        rtol=0,
        atol=1e-13,
    )
    return {
        "run": 966,
        "commitment": key,
        "newTargets": 0,
        "signal": gains,
        "signalPass": all(score.uniform(x["all"]) for x in gains.values()),
        "ruleMinusFault": comparison,
        "unrevealedDuringChange": int((mask & (blind[..., 0, :] == 1)).sum()),
        "larger": int((delta[mask] > 0).sum()),
        "smaller": int((delta[mask] < 0).sum()),
        "equal": int((delta[mask] == 0).sum()),
        "bound": bound,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial.b.decoder.print_report(report())
