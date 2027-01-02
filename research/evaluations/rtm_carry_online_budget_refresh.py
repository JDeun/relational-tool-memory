"""R3310–3312. Compare a refreshed internal read with fixed and reset policies."""

import json

import numpy as np
import rtm_carry_online_budget_update as update
import torch

fit = update.fit
data = update.data
METHODS = (*fit.base.base.KINDS, "hold", "reset", "full", "common20")
REF = data.root / "rtm-autoresearch-3296-trust-score.json"


def rates(d, rows):
    initial, n, _ = update.score.read(fit.PATH, rows)
    unique, index, pos = update.update(d, rows)
    after = initial[:6].copy()
    with np.load(update.PATH) as saved, np.load(fit.PATH) as base:
        assert data.sha(fit.PATH) == update.SOURCE == str(saved["source"])
        for k in fit.base.FIT:
            np.testing.assert_array_equal(saved["w_" + k], base["w_" + k])
        for k, v in (("positions", pos), ("index", index), ("unique", unique)):
            np.testing.assert_array_equal(saved[k], v)
        assert saved["ordinary"].tolist() == [6, 0] and saved["audit"].max() < 1e-8
        assert not saved["relationOff"].any()
        for j, k in enumerate(METHODS[:6]):
            after[j][tuple(pos)] = fit.ratio(torch.from_numpy(saved[k][index])).numpy()
        error = float(saved["audit"].max())
    assert (after[5] == 0.8).all()
    return initial, after, [n, len(unique)], error


def evaluate(d, initial, after):
    # Evaluate by trial and schedule separately to keep the target axis explicit.
    records = {}
    parts = []
    for r, n in enumerate(data.RUNS[5:]):
        i = r + 5
        later = d["nextStep"][i] > d["arrival"][i]
        live = np.arange(64) >= d["nextStep"][i, :, None, None]
        for t, schedule in enumerate(data.primary.SCHEDULES):
            p, q = d["first"][i, t], d["second"][i, t]
            y = d["targets"][i, :, None, :]
            w = d["weight"][i, t, 0]
            first = initial[:, r, t, :, :, None]
            new = after[:, r, t, :, :, None]
            alpha = np.where(live, new, first[:6])
            hold = np.broadcast_to(first[0], p.shape)
            reset = np.where(live, 1.0, hold)
            combined = np.concatenate(
                [alpha, np.stack((hold, reset, np.ones_like(p), np.full_like(p, 0.2)))]
            )
            pred = p + combined * (q - p)
            diff = (p - y) ** 2 - (pred - y) ** 2
            gain = np.einsum("hp,mhpt->mht", w, diff)
            assert np.array_equal(
                pred[:6, ~later], (p + first[:6] * (q - p))[:, ~later]
            )
            np.testing.assert_allclose(
                pred[7], np.where(live, q, pred[6]), atol=2e-16, rtol=0
            )
            np.testing.assert_array_equal(pred[0, ~later], pred[6, ~later])
            parts.append((gain.mean(-1), later))
            for j, env in enumerate(data.primary.gate.prior.ENVS):
                sl = slice(j * 128, (j + 1) * 128)
                for phase, m in zip(data.PHASES, d["masks"][i], strict=True):
                    tag = f"{n}/{env}/{schedule}/{phase}"
                    records[tag] = gain[:, sl][:, m[sl]].mean(1)
    return records, parts


def report():
    assert (
        data.sha(REF)
        == "4f023e1a62959b7a71d4c2e6a5659a6a923eab1ac6b78d2de91243eaaab80d35"
    )
    baseline = json.loads(REF.read_text())
    d, rows = fit.inputs()
    initial, after, counts, error = rates(d, rows)
    records, parts = evaluate(d, initial, after)
    for k, v in records.items():
        expected = np.array(baseline["rows"][k])
        np.testing.assert_allclose(
            v[[5, 6, 8, 9]], expected[[5, 0, 6, 7]], atol=1e-15, rtol=0
        )
    overall = np.stack([v for k, v in records.items() if k.endswith("/all")])
    guards = np.stack([v for k, v in records.items() if not k.endswith("/all")])
    assert overall.shape == (8, 10) and guards.shape == (40, 10)
    wins = (overall[:, 0, None] > overall[:, 1:]).sum(0)
    losses = (guards < 0).sum(0)
    mean = overall.mean(0)
    passed = (
        (wins >= 5).all()
        and (losses[0] <= losses[1:]).all()
        and (mean[0] > mean[1:]).all()
    )
    by_history = np.concatenate([v for v, _ in parts], axis=1)
    eligible = np.concatenate([mask for _, mask in parts])
    np.testing.assert_allclose(mean, by_history.mean(1), atol=1e-15, rtol=0)
    return {
        "run": 3312,
        "source": data.sha(update.PATH),
        "base": update.SOURCE,
        "audit": error,
        "unique": counts,
        "methods": METHODS,
        "pass": bool(passed),
        "wins": wins.tolist(),
        "losses": losses.tolist(),
        "mean": mean.tolist(),
        "groups": {
            name: {
                "histories": int(mask.sum() // 2),
                "mean": by_history[:, mask].mean(1).tolist(),
            }
            for name, mask in (("eligible", eligible), ("other", ~eligible))
        },
        "rows": {k: v.tolist() for k, v in records.items()},
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
