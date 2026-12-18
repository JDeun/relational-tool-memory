"""R3176–3178. Replicate delayed second-review controls on five historical trials."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_limits as labels
import rtm_carry_online_current_second_archive as archive
import rtm_carry_online_current_second_score as score
import torch

panel = archive.panel
TRIALS = archive.TRIALS
NAMES = ("none", "first", *score.METHODS)
CONTROLS = ("first", "recent", "error", "blind")
SEEDS = (317801, 317802)
DRAWS = 20000
PILOT = panel.PATH.with_name("rtm-autoresearch-3170-second-score.json")


def development(locks):
    path = labels.ROOT / "rtm-autoresearch-2769-verification.json"
    assert panel.seal.sha(path) == labels.old.BASELINE
    hashes = json.loads(path.read_text())["hashes"]
    ids = set()
    for n, key, digest in zip(TRIALS, locks, hashes, strict=True):
        d, stops, first, one, doc = archive.load(n, key)
        y, masks = labels.outcomes(n, digest, ids)
        yield (
            n,
            (
                doc,
                d["steps"],
                d["flips"],
                d["base"],
                first,
                one,
                y,
                dict(zip(labels.PHASES, masks, strict=True)),
            ),
            d,
            stops,
        )
    assert len(ids) == 81920


def predictions(data, t):
    doc, _, flips, b, first, one, _, _ = data
    h, p = np.indices(flips.shape)
    choices = score.select(doc["grid"][t], doc["blind"][t], first[t])
    pred = np.stack([b, one[t], *(doc["pairs"][t, h, p, c] for c in choices)])
    return choices, pred


def bootstrap(effects, seed):
    # Sample 32 histories within each of four families and each trial.
    assert effects.shape[:2] == (5, 128)
    rng = np.random.default_rng(seed)
    boot = np.zeros((DRAWS, effects.shape[-1]))
    for rows in effects:
        counts = rng.multinomial(32, np.full(32, 1 / 32), (DRAWS, 4))
        boot += counts.reshape(DRAWS, 128) @ rows
    return effects.mean((0, 1)), boot / 640


def stats(target, controls, keys, envs, seeds):
    rows = {}
    samples = []
    means = []
    lines = []
    for i, env in enumerate(envs):
        s = slice(i * 128, (i + 1) * 128)
        vals = []
        for schedule in panel.frozen.SCHEDULES:
            gain, mask = keys[schedule]
            for phase, m in mask.items():
                tag = f"{env}/{schedule}/{phase}"
                counts = m[:, s].sum((1, 2))
                num = (gain[:, :, s] * m[:, None, s]).sum((2, 3))
                assert (counts > 0).all()
                rows[tag] = {
                    "counts": counts.tolist(),
                    "byTrial": (num / counts[:, None]).tolist(),
                    "mean": dict(
                        zip(target, (num.sum(0) / counts.sum()).tolist(), strict=True)
                    ),
                }
            whole = gain[:, :, s].mean(-1)
            for a, b in controls:
                vals.append(whole[:, target.index(a)] - whole[:, target.index(b)])
                lines.append(f"{env}/{schedule}/{a}/{b}")
        point, sample = bootstrap(np.stack(vals, axis=-1), seeds[i])
        means.append(point)
        samples.append(sample)
    z = np.concatenate(means)
    critical, lower = panel.trial.previous.simultaneous.simultaneous(
        z, np.column_stack(samples)
    )
    return rows, {
        "critical": critical,
        "contrasts": {
            label: {
                "mean": float(z[i]),
                "lower": None if lower is None else float(lower[i]),
            }
            for i, label in enumerate(lines)
        },
    }


def report(prior, *locks):
    assert panel.seal.sha(PILOT) == prior
    docs = {}
    gains = {s: [] for s in panel.frozen.SCHEDULES}
    masks = {k: [] for k in labels.PHASES}
    for n, data, _, _ in development(locks):
        _, steps, flips, b, _, _, y, mask = data
        check = []
        for t, s in enumerate(panel.frozen.SCHEDULES):
            c, p = predictions(data, t)
            count, err = panel.prefix.audit(np.moveaxis(p, 0, -1), steps, flips)
            assert count > 0 and err < 1e-10
            g = np.average(
                (b - y[:, None, :]) ** 2 - (p - y[:, None, :]) ** 2,
                axis=2,
                weights=score.W,
            )
            gains[s].append(g)
            check.append({"prefix": [count, err], "choices": c.tolist()})
        for k, v in mask.items():
            masks[k].append(v)
        docs[n] = {
            "schedule": check,
            "delivered": int((steps[:, panel.N - 1] + panel.DEPTH < 64).sum()),
        }
        print(n, file=sys.stderr, flush=True)
    grouped = {k: np.stack(v) for k, v in masks.items()}
    stats_by_schedule = {s: (np.stack(v), grouped) for s, v in gains.items()}
    rows, tests = stats(
        NAMES,
        [("variance", k) for k in CONTROLS],
        stats_by_schedule,
        ("usual", "shifted"),
        SEEDS,
    )
    assert len(rows) == 24 and len(tests["contrasts"]) == 16
    return {
        "run": 3178,
        "pilot": prior,
        "sources": locks,
        "names": NAMES,
        "trials": TRIALS,
        "seeds": SEEDS,
        "draws": DRAWS,
        "audit": docs,
        "rows": rows,
        "primary": tests,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, allow_nan=False))
