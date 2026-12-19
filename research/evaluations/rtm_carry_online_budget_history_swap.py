"""R3913-3924. Preserve routing and swap complete readers within matched history blocks."""

import json

import numpy as np
import rtm_carry_online_budget_common_blend as blend
import torch

study = blend.study
score = study.score
sha = study.previous.sha
IDS = [0, 1, 5]


def signals(features, n, t, raw):
    first = features[f"{n}_initial_index"].reshape(2, 256, 9)[t]
    valid = features[f"{n}_refresh_use"]
    last = first.copy()
    last[valid] = features[f"{n}_refresh_index"].reshape(2, -1, 9)[t]
    return raw[:, :, np.stack([first, last])]


def compare(panel, i, t, features, raw, table):
    n, p, q, w, y, v, *_ = panel
    num, lock = score.factor.alignment.SOURCES[i]
    source = blend.cross.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
    assert sha(source) == lock
    with np.load(source) as z:
        u = z["steps"][:, 5] + 2
    use = v > u
    np.testing.assert_array_equal(features[f"{n}_refresh_use"], use)
    sig = signals(features, n, t, raw)
    assert sig.shape == (5, 3, 2, 256, 9, 2) and not sig[:, 2].any()
    ab = score.study.cross_predictions(i)[0, t]
    delta = ab + 0.8 * (q[t] - ab) - p[t]
    h, r, k = np.where((delta != 0) & (w[t, :, :, None] > 0))
    out = np.zeros((2, 3, 256, 64))
    sizes = []
    error = 0.0
    covered = 0
    for block in range(8):
        for update in (False, True):
            members = np.flatnonzero((np.arange(256) // 32 == block) & (use == update))
            if not len(members):
                continue
            sizes.append(len(members))
            keep = (h // 32 == block) & (use[h] == update)
            a, j, b = h[keep], r[keep], k[keep]
            covered += len(a)
            if not len(a):
                continue
            late = update & (b >= v[a])
            stage = late.astype(int)
            age = b - np.where(late, v[a], u[a])
            assert age.min() >= 0
            d = delta[a, j, b]
            side = (d < 0).astype(int)
            base = table[2 * (age + 64 * stage) + (d > 0)]
            residual = y[a, b] - p[t, a, j, b]
            positions = np.searchsorted(members, a)
            moved = np.zeros((3, len(a)))
            for shift in range(len(members)):
                donors = members[(positions + shift) % len(members)]
                s = sig[:, :, stage, donors, j, side]
                beta = (1 - abs(s)) * base + np.maximum(s, 0)
                g = (residual**2 - (residual - d * beta) ** 2).mean(0)
                if shift == 0:
                    np.testing.assert_array_equal(a, donors)
                    matched = g
                assert np.array_equal(g[2], matched[2])
                moved += g / len(members)
            # Average over donors and training orders before evaluating the quadratic.
            population = np.take(sig, members, axis=3)
            first = np.zeros_like(moved)
            second = np.zeros_like(moved)
            for term, scale in (
                (np.minimum(population, 0), base),
                (np.maximum(population, 0), 1 - base),
            ):
                first += term.mean((0, 3))[:, stage, j, side] * scale
                second += (term**2).mean((0, 3))[:, stage, j, side] * scale**2
            mean = base + first
            square = base**2 + 2 * base * first + second
            check = 2 * residual * d * mean - d**2 * square
            error = max(error, float(abs(check - moved).max()))
            # Every shift has the same disabled result. Suppress numerical summation noise.
            moved[2] = matched[2]
            for m, values in enumerate((matched, moved)):
                for method in range(3):
                    np.add.at(out[m, method], (a, b), values[method] * w[t, a, j])
    assert sum(sizes) == 256 and covered == len(h) and error < 2e-15
    np.testing.assert_array_equal(out[0, 2], out[1, 2])
    return out, sizes, error


def report():
    ref = json.loads(blend.PATH.read_text())
    assert (
        ref["run"] == 3904
        and ref["registration"] == "39b3e61a"
        and sha(study.TABLE) == study.TABLE_LOCK
    )
    table = np.array(
        json.loads(study.TABLE.read_text())["development"]["direction"]["beta"]
    )
    _, _, features = study.training.prepare()
    values = []
    for i, seed in enumerate(study.train.train.SEEDS):
        path = study.training.output(seed)
        assert sha(path) == ref["weights"][i]
        with np.load(path) as z:
            values.append(np.tanh(z["scores"][IDS]))
    raw = np.stack(values)
    rows = {}
    errors = []
    groups = {}
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == score.factor.RUNS[i]
        for t, schedule in enumerate(score.factor.seal.SCHEDULES):
            gains, sizes, error = compare(panel, i, t, features, raw, table)
            errors.append(error)
            groups[f"{n}/{schedule}"] = sizes
            for j, env in enumerate(("usual", "shifted")):
                for part, mask in meta[2].items():
                    active = mask & (np.arange(256)[:, None] // 128 == j)
                    matched, swapped = gains[:, :, active].mean(-1)
                    key = f"{env}/{schedule}/{part}"
                    errors.append(
                        abs(
                            matched - np.array(ref["trials"][str(n)]["rows"][key])[IDS]
                        ).max()
                    )
                    gap = matched - swapped
                    assert gap[2] == 0
                    rows[f"{n}/{key}"] = {
                        "own": matched.tolist(),
                        "swapped": swapped.tolist(),
                        "gap": gap.tolist(),
                    }
    full = np.array([v["gap"] for k, v in rows.items() if k.endswith("/all")])
    assert full.shape == (12, 3) and len(rows) == 72 and max(errors) < 2e-15
    contrast = np.stack([full[:, 0], full[:, 0] - full[:, 1]], axis=1)
    counts = (contrast > 0).sum(0)
    avg = contrast.reshape(3, 4, 2).mean(1)
    doc = {
        "run": 3924,
        "registration": "abf348c1",
        "source": sha(blend.PATH),
        "methods": ["internal", "direct", "relationOff"],
        "counts": counts.tolist(),
        "trialContrasts": avg.tolist(),
        "rows": rows,
        "groups": groups,
        "maxError": float(max(errors)),
        "pass": bool((counts >= 8).all() and (avg > 0).all()),
    }
    print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    report()
