"""R3821-3828. Reconstruct literal forecasts by training order and measure variance."""

import json

import numpy as np
import rtm_carry_online_budget_shared_fallback as bound
import torch

fallback = bound.fallback
score = fallback.score
IDS = [0, 1, 5, 6, 7, 8, 9, 10]


def report():
    ref = json.loads(bound.PATH.read_text())
    assert ref["names"] == list(fallback.NAMES)
    _, features = fallback.train.train.material()
    weights = []
    for i, seed in enumerate(fallback.train.train.SEEDS):
        file = fallback.training.output(seed)
        assert fallback.previous.sha(file) == ref["weights"][i]
        with np.load(file) as z:
            assert int(z["seed"]) == seed
            weights.append(z["scores"][:2])
    raw = np.stack(weights)
    rates = 1 / (1 + np.exp(-np.log(4) - 2 * raw))
    internal = rates[:, 0]
    means = internal.mean(1)
    rows = {}
    checks = []
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n, p, q, w, y, when, *_ = panel
        assert n == meta[0] == score.factor.RUNS[i]
        num, lock = score.factor.alignment.SOURCES[i]
        source = bound.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
        assert fallback.previous.sha(source) == lock
        with np.load(source) as f:
            u = f["steps"][:, 5] + 2
            np.testing.assert_array_equal(when, f["steps"][:, 6])
        index = features[f"{n}_initial_index"].reshape(2, 256, 9)
        refresh = features[f"{n}_refresh_index"].reshape(2, -1, 9)
        valid = when > u
        np.testing.assert_array_equal(features[f"{n}_refresh_use"], valid)
        updated = index.copy()
        updated[:, valid] = refresh
        ab = score.study.cross_predictions(i)[0]
        fixed = ab + 0.8 * (q - ab)
        for t, schedule in enumerate(score.factor.seal.SCHEDULES):
            h, r, k = np.where((fixed[t] != p[t]) & (w[t, :, :, None] > 0))
            first = p[t, h, r, k]
            endpoint = fixed[t, h, r, k]
            assert (k >= u[h]).all()
            late = valid[h] & (k >= when[h])
            which = np.where(late, updated[t, h, r], index[t, h, r])
            held = (k != np.where(late, when[h], u[h])).astype(int)
            current = internal[:, which, held]
            direct = rates[:, 1][:, which, held]
            now = internal[:, which, 0]
            later = internal[:, which, 1]
            reverse = internal[:, which, 1 - held]
            beta = np.stack(
                [
                    current,
                    direct,
                    np.full_like(current, 0.8),
                    now,
                    later,
                    reverse,
                    np.ones_like(current),
                    np.zeros_like(current),
                ],
                axis=1,
            )
            forecast = first + beta * (endpoint - first)
            outcome = y[h, k]
            base = (first - outcome) ** 2
            gain = base - (forecast - outcome) ** 2
            pooled = base - (forecast[:, 0].mean(0) - outcome) ** 2
            variance = forecast[:, 0].var(0)
            checks.append(abs(pooled - gain[:, 0].mean(0) - variance).max())
            for j, env in enumerate(("usual", "shifted")):
                for part, mask in meta[2].items():
                    key = f"{env}/{schedule}/{part}"
                    active = mask & (np.arange(256)[:, None] // 128 == j)
                    mass = w[t, h, r] * active[h, k] / active.sum()
                    values = gain @ mass
                    avg = np.array(ref["trials"][str(n)]["rows"][key])[IDS]
                    checks.append(abs(values.mean(0) - avg).max())
                    rows[f"{n}/{key}"] = {
                        "gain": values.tolist(),
                        "pooled": float(pooled @ mass),
                        "variance": float(variance @ mass),
                    }
    assert len(rows) == 72 and max(checks) < 2e-15
    full = np.array([v["gain"] for k, v in rows.items() if k.endswith("/all")])
    assert full.shape == (12, 5, 8)
    wins = full[:, :, :1] > full
    protected = {
        k: np.array(v["gain"])[:, 0].tolist()
        for k, v in rows.items()
        if k.startswith("3456/shifted/") and k.endswith("/change")
    }
    assert len(protected) == 2
    doc = {
        "run": 3828,
        "registration": "9131713e",
        "source": fallback.previous.sha(bound.PATH),
        "seeds": list(fallback.train.train.SEEDS),
        "names": [fallback.NAMES[j] for j in IDS],
        "rates": means.tolist(),
        "rows": rows,
        "winsByOrder": wins.sum(0).tolist(),
        "unanimous": wins.all(1).sum(0).tolist(),
        "protected": protected,
        "maxError": float(max(checks)),
    }
    print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    report()
