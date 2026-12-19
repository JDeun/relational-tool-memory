"""R5273. Does blind cause repair improve the tool forecast that used the memory?"""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_binding_veto as veto
import rtm_carry_online_budget_cause_residual as centered
import torch

archive, f, run = centered.archive, centered.f, centered.run
base = veto.base
REG = "aeb5b657625bee863620b71cc161df25057f21c0"
TUNING = base.ROOT / "rtm-autoresearch-5272-binding-veto.json"
LOCK = "86fb53a272a6ccd5bcf3fb84d2c362ebb56a22699c800618486e42582653096b"
METRICS = (
    "internalRepair",
    "directRepair",
    "difference",
    "internalVsRaw",
    "directVsRaw",
    "internalVsDirect",
    "internalVsOff",
    "internalVsOdds",
)
SEEDS = (527301, 527302)
DRAWS = 20000
PRIOR = (0.90, 0.05, 0.05)


def stage_scores(table, indices):
    early = table[:, indices[0]]
    return torch.stack((early, (early + table[:, indices[1]]) * 0.5), 1)


def choices(density, classifier, cut):
    votes = []
    for received in range(3):
        first, second = (
            s.roll(-received, 0).movedim(0, -1) for s in (density, classifier)
        )
        action = veto.decisions(first, second, cut)[..., 2]
        votes.append((action + received) % 3)
    return torch.stack(votes).numpy()


def select(rows, vote, late):
    # Select a complete pair of writes for both stages. Previously issued
    # forecasts always use the earlier choice, even if the binding changes.
    assert vote.shape == (2, *rows.shape[1:-1])
    first, later = np.take_along_axis(rows, vote[..., None], axis=0)
    return np.where(late, later, first)


def evaluate(one, y, odds, raw, late, common, own):
    loss = np.zeros((3, 2, *one.shape))
    for received, weight in enumerate(PRIOR):
        unchanged = raw[received, :2]
        assisted = np.stack(
            [select(raw[:, k], common[received], late) for k in range(2)]
        )
        actual = np.stack([select(raw[:, k], own[k][received], late) for k in range(2)])
        off = select(raw[:, 2], own[0][received], late)
        np.testing.assert_array_equal(off, raw[0, 2])
        loss += weight * (y - np.stack([unchanged, assisted, actual])) ** 2
    untouched, context, live = loss
    gain = (y - one) ** 2 - live
    repair = untouched - live
    metrics = np.stack(
        [
            *repair,
            repair[0] - repair[1],
            *(context - live),
            live[1] - live[0],
            (y - raw[0, 2]) ** 2 - live[0],
            (y - odds) ** 2 - live[0],
        ]
    )
    return gain, metrics


def proposals(doc, t, prob, values, weights, result, j):
    a = centered.prior.MODELS[j]
    signals = np.concatenate([result[:, j], np.zeros_like(result[:, j, :, :1])], axis=2)
    np.testing.assert_allclose(signals[0], doc["signals"][a, :, :3], atol=1e-8, rtol=0)
    modes = (*run.KINDS, "off")
    coeff = {(b, name): weights[a, name] for b in range(3) for name in modes}
    with (
        patch.object(f, "LEARNED", modes),
        patch.object(f, "METHODS", (*modes, "first", "F", "odds")),
    ):
        for step in f.changes({**doc, "signals": signals}, t, prob, values, coeff):
            one = doc["one"][t]
            yield one + step[0, -1], one + step[:, :3]


def panel(i, doc, labels, values, result, trained):
    y, masks = labels
    prob, _ = f.inputs(i, doc)
    weights = f.coefficients(i)
    guards = {}
    blocks = []
    rows = base.alternatives(torch.from_numpy(run.original(i)[0]))
    models, classifier, cut = trained
    direct = classifier(rows)
    conditional = models["conditional"](rows)
    _, late = centered.prior.inc.phases(doc["steps"])
    due = doc["steps"][:, 5] + 2
    before = np.arange(64) < due[:, None, None]
    for t, schedule in enumerate(f.SCHEDULES):
        gain = np.zeros((2, 2, 256, 9, 64))
        series = np.zeros((2, len(METRICS), 256, 9))
        indices = doc["indices"][:, t]
        secondary = stage_scores(direct, indices)
        common = choices(stage_scores(conditional, indices), secondary, cut)
        for j, arm in enumerate(base.ARMS):
            for k, (odds, raw) in enumerate(
                proposals(doc, t, prob[t], values, weights, result, j)
            ):
                vote = []
                for m, name in enumerate(run.KINDS):
                    detector = models[arm + "/" + name][k]
                    density = detector(rows, torch.from_numpy(result[:, j, k, m]))
                    vote.append(choices(stage_scores(density, indices), secondary, cut))
                g, d = evaluate(
                    doc["one"][t], y[:, None], odds, raw, late, common, vote
                )
                assert abs(np.where(before, d, 0)).max() < 1e-14
                gain[j] += g / 5
                series[j] += d.mean(-1) / 5
            assert k == 4
        weight = doc["prob"][t]
        for e, env in enumerate(centered.ENVS):
            sl = slice(128 * e, 128 * (e + 1))
            scores = (gain[:, :, sl] * weight[sl, :, None]).sum(-2)
            for part, mask in masks.items():
                guards[f"{env}/{schedule}/{part}"] = (
                    scores[:, :, mask[sl]].mean(-1).tolist()
                )
        jack = []
        for h in range(0, 256, 32):
            sl = slice(h, h + 32)
            data = series[:, :, sl].reshape(-1, 32, 9)
            e = doc["error"][t, sl]
            s = centered.prior.inc.s.score
            sample = s.joint.group(e, data, weight[sl]).T
            np.testing.assert_allclose(
                sample, s.checks.pairs(e, data), atol=2e-14, rtol=0
            )
            np.testing.assert_allclose(
                sample.mean(0), (data * weight[sl]).sum(-1).mean(-1), atol=1e-14, rtol=0
            )
            jack.append(sample.reshape(32, 2, len(METRICS)))
        blocks.append(np.concatenate(jack))
    assert len(guards) == 24
    return guards, np.stack(blocks, axis=1).reshape(2, 128, 2, 2, len(METRICS))


def summary(guards, data):
    avg = {k: np.mean([row[k] for row in guards], axis=0) for k in guards[0]}
    keys = [f"{e}/{t}/all" for e in centered.ENVS for t in f.SCHEDULES]
    points = []
    samples = []
    for e, seed in enumerate(SEEDS):
        x = data[:, e].reshape(512, -1)
        counts = np.random.default_rng(seed).multinomial(32, [1 / 32] * 32, (DRAWS, 16))
        points.append(x.mean(0).reshape(2, 2, -1))
        samples.append((counts.reshape(DRAWS, 512) @ x / 512).reshape(DRAWS, 2, 2, -1))
    mu = np.concatenate(points)
    sims = np.concatenate(samples, axis=1)
    mu = np.concatenate((mu, mu.mean(0, keepdims=True)))
    sims = np.concatenate((sims, sims.mean(1, keepdims=True)), axis=1)
    assert sims.shape == (DRAWS, 5, 2, 8)
    se = sims.std(axis=0, ddof=1)
    valid = (se > 0) & (np.ptp(sims, axis=0) > 0)
    z = np.divide(abs(sims - mu), se, out=np.zeros_like(sims), where=valid)
    critical = float(np.quantile(z.max((1, 2, 3)), 0.95, method="higher"))
    details = {}
    decisions = {}
    prior = json.loads(f.WEIGHTS.read_text())
    errors = []
    for j, arm in enumerate(base.ARMS):
        rows = np.stack([v[j] for k, v in avg.items() if k not in keys])
        assert rows.shape == (20, 2)
        losses = (rows < -1e-14).sum(0).tolist()
        wins = 0
        for i, key in enumerate([*keys, "pooled"]):
            if i < 4:
                ix = prior["keys"].index("R5124/" + key)
                ref = prior["results"][arm]["penalized"]["means"]
                errors.append(abs(mu[i, j, 5] - avg[key][j, 0] + avg[key][j, 1]))
                for col, m in [(6, "off"), (7, "odds")]:
                    errors.append(abs(mu[i, j, col] - avg[key][j, 0] + ref[m][ix]))
            stats = {}
            for k, name in enumerate(METRICS):
                value = float(mu[i, j, k])
                gap = float(se[i, j, k] * critical)
                lo = value - gap if valid[i, j, k] else None
                hi = value + gap if valid[i, j, k] else None
                stats[name] = {"estimate": value, "lo": lo, "hi": hi}
                if i < 4 and k in (0, 2, 3, 5, 6, 7) and lo is not None and lo > 0:
                    wins += 1
            details.setdefault(key, {})[arm] = stats
        decisions[arm] = {
            "bounds": wins,
            "losses": losses,
            "pass": wins == 24 and losses[0] == 0,
        }
    assert max(errors) < 1e-12
    return {
        "results": details,
        "critical": critical,
        "valid": int(valid.sum()),
        "maxError": float(max(errors)),
        "decisions": decisions,
        "means": {k: v.tolist() for k, v in avg.items()},
    }


def training():
    assert run.pred.sha(TUNING) == LOCK
    x, signals, _, _ = base.train_rows()
    models = base.fit(x, signals, True)
    direct = models["discriminative"]
    cut = veto.calibrate(direct(base.alternatives(x)))
    assert cut == json.loads(TUNING.read_text())["cut"]
    return models, direct, cut


def report():
    trained = training()
    ref = json.loads((f.ROOT / "rtm-autoresearch-5124-wait-trial.json").read_text())
    entries, key, docs = archive.seal.load()
    assert key == ref["seal"]
    with archive.trial_context():
        head, files, labels = archive.prior.outcomes(entries, key)
    assert (
        head == ref["publication"]
        and {str(k): v for k, v in files.items()} == ref["sources"]
    )
    guards, rows = [], []
    with np.load(run.PATH) as reads, patch.object(f, "value", archive.forecast.value):
        np.testing.assert_array_equal(reads["ordinary"], [6, 0])
        for i, (doc, lab) in enumerate(zip(docs, labels, strict=True)):
            run.check(i, reads)
            values = archive.forecast.duration.verify(i)
            g, r = panel(i, doc, lab, values, reads[f"panel{i}"], trained)
            guards.append(g)
            rows.append(r)
            print(i, file=sys.stderr, flush=True)
    data = np.stack(rows)
    return {
        "run": 5273,
        "registration": REG,
        "reader": run.pred.sha(run.PATH),
        "prior": PRIOR,
        "archive": key,
        "metrics": METRICS,
        "arms": base.ARMS,
        "seeds": SEEDS,
        "tuning": LOCK,
        "kinds": run.KINDS,
        "draws": DRAWS,
        "panels": guards,
        "jack": data.tolist(),
        **summary(guards, data),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
