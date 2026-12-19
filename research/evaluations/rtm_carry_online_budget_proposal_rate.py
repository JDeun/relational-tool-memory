"""R5281. Delayed, label-free switching under changing binding error rates."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_binding_margin as margin
import rtm_carry_online_budget_short_rematch as matching
import torch

from research.runtime.rtm_proposal_rate import estimate, select

ctx, transfer = margin.ctx, margin.transfer
REG = "86d55bfef3e0353c60206b39b13bc1296e54cc66"
SEEDS = (528101, 528102)
TRIALS = 512
SCENARIOS = {
    "rare": (0.01, 0.01),
    "frequent": (0.1, 0.1),
    "rise": (0.01, 0.1),
    "fall": (0.1, 0.01),
}
METRICS = (
    "mae",
    "keepShare",
    "strictShare",
    "oldShare",
    "vsKeep",
    "vsStrict",
    "vsOld",
    "vsKnown",
)
WINDOWS = {"all": slice(None), "after": slice(8, 10), "end": slice(14, 16)}


def decisions(scores, cut):
    # The deployed decision receives scores relative to the presented order.
    picks = []
    for r in range(3):
        relative = scores.roll(-r, 0)
        strict = margin.decide(relative, cut)
        old = ctx.choose_binding(relative.T)
        picks.append(torch.stack([strict, old], dim=-1))
    return torch.stack(picks, dim=1).numpy().astype(np.int8)


def records(base, cuts, calibrate):
    output = {}
    source = ctx.run.PATH if calibrate else transfer.QWEN
    with np.load(source) as archive:
        for i in range(4):
            if calibrate:
                ctx.run.check(i, archive)
                routes = ctx.routing(i)
            else:
                transfer.validate_qwen(i, archive)
                with patch.object(ctx.run.pred, "output", transfer.pred.output):
                    routes = ctx.routing(i)
            z = margin.scores(
                base,
                torch.from_numpy(archive[f"writes{i}"]),
                torch.from_numpy(archive[f"panel{i}"]),
            )
            votes = {
                (name, j): decisions(scores, cuts[name][j])
                for name, series in z.items()
                if name not in ("off", "discriminative")
                for j, scores in enumerate(series)
            }
            source_file = (
                ctx.run.pred.output(i) if calibrate else transfer.pred.output(i)
            )
            with np.load(source_file) as f:
                error = f["grid"][..., 5, 0]
            for key, (idx, weight) in routes.items():
                if not key.endswith("/initial"):
                    continue
                assert idx.shape == (128, 9) and np.min(weight) >= 0
                env, clock, _ = key.split("/")
                start = 0 if env == "usual" else 128
                err = error[ctx.source.SCHEDULES.index(clock), start : start + 128]
                for h in range(0, 128, 32):
                    sl = slice(h, h + 32)
                    ref = matching.allocation(err[sl]).sum(1) / 31
                    np.testing.assert_allclose(weight[sl], ref, atol=1e-14, rtol=0)
                    np.testing.assert_allclose(weight[sl].sum(), 16, atol=1e-12, rtol=0)
                output.setdefault(key, []).append(
                    (weight, {k: v[idx] for k, v in votes.items()}, err)
                )
    assert len(output) == 4
    return {
        key: (
            np.concatenate([x[0] for x in panels]),
            {k: np.concatenate([x[1][k] for x in panels]) for k in panels[0][1]},
            np.concatenate([x[2] for x in panels]),
        )
        for key, panels in output.items()
    }


def stats(data, model):
    rows = []
    for w, d, _ in data.values():
        picks = d[model]
        assert picks.shape == (512, 9, 3, 2)
        # A false change on a clean example and an unsuccessful change on
        # a corrupt example have different effects on accuracy.
        changed = picks != 0
        active = (changed * w[..., None, None]).sum((0, 1)) / w.sum()
        correct = picks[:, :, 1:] == np.array([2, 1])[None, None, :, None]
        recover = (correct * w[..., None, None]).sum((0, 1)).mean(0) / w.sum()
        rows.append([active[0, 1], active[1:, 1].mean(), *active[0], *recover])
    a, b, f, g, c, d = np.mean(rows, axis=0)
    return float(a), float(b), [[float(f), float(c)], [float(g), float(d)]]


def draw(error, seed):
    rng = np.random.default_rng(seed)
    path, corrupt, orientation = rng.random((3, TRIALS, 512))
    index = (path[..., None] >= np.cumsum(matching.W)[:-1]).sum(-1)
    assert matching.W[index].min() > 0
    # Random perfect matching inside each fixed 32-history cohort.
    ids = rng.random((TRIALS, 16, 32)).argsort(-1) + np.arange(16)[None, :, None] * 32
    left, right = (
        ids[:, :, ::2].reshape(TRIALS, -1),
        ids[:, :, 1::2].reshape(TRIALS, -1),
    )
    row = np.arange(TRIALS)[:, None]
    scores = error[np.arange(512), index]
    a, b = scores[row, left], scores[row, right]
    choice = np.where((a > b) | ((a == b) & (rng.random(a.shape) < 0.5)), left, right)
    assert (np.sort(choice, axis=1)[:, 1:] != np.sort(choice, axis=1)[:, :-1]).all()
    return (
        choice,
        index[row, choice],
        corrupt[row, choice],
        1 + (orientation[row, choice] > 0.5).astype(np.int8),
    )


def simulate(votes, sample, calibration, schedule):
    a, b, performance = calibration
    idx, route, uniform, side = sample
    actual = np.repeat(schedule, 8)
    received = np.where(uniform < np.repeat(actual, 16), side, 0)
    proposed = votes[idx, route, received]
    changed = (proposed[..., 1] != 0).reshape(TRIALS, 16, 16).mean(-1)
    prior = estimate(changed, a, b)
    choice = select(prior, performance)
    oracle = select(actual, performance)
    correct = (proposed + received[..., None]) % 3 == 0
    gain = correct.astype(float) - (received == 0)[..., None]
    mean = gain.reshape(TRIALS, 16, 16, 2).mean(2)
    all_gains = np.concatenate([np.zeros_like(prior[..., None]), mean], axis=-1)
    adaptive = np.take_along_axis(all_gains, choice[..., None], axis=-1)[..., 0]
    known = np.take_along_axis(all_gains, oracle[None, :, None], axis=-1)[..., 0]
    data = np.stack(
        [
            abs(prior - actual),
            choice == 0,
            choice == 1,
            choice == 2,
            adaptive,
            adaptive - mean[..., 0],
            adaptive - mean[..., 1],
            adaptive - known,
        ],
        axis=-1,
    )
    return np.stack([data[:, sl].mean((0, 1)) for sl in WINDOWS.values()])


@torch.no_grad()
def report():
    x, signals, hashes, _ = ctx.train_rows()
    base = ctx.fit(x, signals, True)
    cuts, _, _ = margin.thresholds(base)
    reference = ctx.ROOT / "rtm-autoresearch-5279-binding-margin.json"
    ref = json.loads(reference.read_text())
    assert cuts == ref["thresholds"] and hashes == ref["training"]
    assert ctx.run.pred.sha(ctx.run.PATH) == ref["calibration"]
    assert transfer.pred.sha(transfer.QWEN) == ref["reads"]
    calibration = records(base, cuts, True)
    test = records(base, cuts, False)
    models = list(next(iter(test.values()))[1])
    assert len(models) == 21
    coeff = {m: stats(calibration, m) for m in models}
    by_key = {}
    for key, (_, d, err) in test.items():
        seed = SEEDS[0 if key.startswith("usual/") else 1]
        sample = draw(err, seed)
        by_key[key] = {}
        for name, schedule in SCENARIOS.items():
            groups = {}
            for m in models:
                table = simulate(d[m], sample, coeff[m], schedule)
                groups.setdefault(m[0], []).append(table)
            by_key[key][name] = {k: np.mean(v, axis=0) for k, v in groups.items()}
        print(key, file=sys.stderr, flush=True)
    pooled = {}
    for name in SCENARIOS:
        pooled[name] = {
            k: np.mean([entry[name][k] for entry in by_key.values()], axis=0)
            for k in groups
        }
    decisions = {}
    for arm in ctx.ARMS:
        wins = []
        for name, row in pooled.items():
            v = row[arm + "/internal"][0]
            if (
                min(v[4:7]) > 1e-12
                and v[4]
                > max(row[arm + "/direct"][0, 4], row["conditional"][0, 4]) + 1e-12
            ):
                wins.append(name)
        decisions[arm] = {"wins": wins, "pass": len(wins) == 4}
    by_key["pooled"] = pooled
    return {
        "run": 5281,
        "registration": REG,
        "correction": "2566ae7d545c85a809217b95f22209d6268e1e3e",
        "exploratory": True,
        "source": transfer.pred.sha(reference),
        "seeds": SEEDS,
        "draws": TRIALS,
        "scenarios": SCENARIOS,
        "windows": list(WINDOWS),
        "metrics": METRICS,
        "calibration": {str(k): v for k, v in coeff.items()},
        "results": {
            key: {
                name: {k: v.tolist() for k, v in group.items()}
                for name, group in record.items()
            }
            for key, record in by_key.items()
        },
        "decisions": decisions,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
