"""R4250-4264. Assess selective fallback relative to a fixed update."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_retreat as train
import rtm_carry_online_budget_reward_factor_joint as study
import torch

score = study.score
dual = train.dual
SEEDS = tuple(range(426401, 426407))
NAMES = (
    "internal",
    "direct",
    "mixed",
    "mlp",
    "linearized",
    "relationOff",
    "first",
    "R3856",
    "R4164",
)
LOCKS = {
    "3856-direction-reader-score": "9eab8be80815c5150f82032d4af4c36a6f9fee620d9fdfe97f60b64856871ea7",
    "4164-exposure-score": "174a087c4a09ba5a6eb49c47886ccef2c6c94cfa65bddc36c9c1d57fb16dcf54",
}


def inputs(check):
    docs = []
    for name, lock in LOCKS.items():
        path = study.ROOT / f"rtm-autoresearch-{name}.json"
        assert study.sha(path) == lock
        docs.append(json.loads(path.read_text()))
    ref, baseline = docs
    batch, locks, features = train.prior.prepare()
    key = dual.base.batch_key(batch)
    with np.load(dual.fit.base.rank.PATH) as f:
        h = f["h"] / f["scale"]
    paths = []
    samples = []
    fractions = []
    for i, seed in enumerate(dual.train.SEEDS):
        src = train.prior.output(seed)
        other = study.factor.exposure.output(seed)
        assert (
            study.sha(src) == ref["weights"][i]
            and study.sha(other) == baseline["weights"][i]
        )
        with np.load(src) as a, np.load(other) as b:
            old = 1 / (1 + 0.25 * np.exp(-2 * a["scores"][0]))
            centered = np.tanh(b["scores"][0])
            np.testing.assert_array_equal(a["batch"], key)
            np.testing.assert_array_equal(b["batch"][0], key[0])
        path = src if check else train.output(seed)
        paths.append(study.sha(path))
        with np.load(path) as z:
            np.testing.assert_array_equal(
                z["order"].ravel(), np.random.default_rng(seed).permutation(2560)
            )
            assert (
                int(z["seed"]) == seed
                and z["ordinary"].tolist() == [6, 0]
                and z["audit"].max() < 1e-8
            )
            np.testing.assert_array_equal(z["batch"], key)
            np.testing.assert_array_equal(z["training"], locks)
            np.testing.assert_array_equal(z["slots"], dual.SLOTS)
            dual.verify(z, features["x"], h)
            values = z["scores"]
        s = np.minimum(np.tanh(values), 0)
        np.testing.assert_allclose(
            s + 1, train.ratio(torch.from_numpy(values)).numpy(), atol=1e-15, rtol=0
        )
        assert not s[5].any()
        fractions.append((values < 0).mean(axis=1).tolist())
        samples.append(
            np.concatenate([s, np.stack([-np.ones_like(old), old - 1, centered])])
        )
    z = np.stack(samples)
    assert z.shape == (5, 9, 6971, 2)
    return features, ref, baseline, z, paths, fractions


def gains(panel, i, t, z, features, table):
    # An all-ones reference makes the zero-signal control equal to F.
    s = z[:, :8].reshape(5, 4, 2, 6971, 2).transpose(1, 0, 2, 3, 4)
    old = study.gains(panel, i, t, s, features, np.ones_like(table)).reshape(
        8, 256, 9, 64
    )
    centered = np.broadcast_to(z[None, :, 8:9], s.shape)
    last = study.gains(panel, i, t, centered, features, table)[0, :1]
    assert not old[6].any()
    return np.concatenate([old, last])


def report(check):
    features, ref, baseline, z, paths, fractions = inputs(check)
    assert study.sha(study.old.TABLE) == study.old.TABLE_LOCK
    table = np.array(
        json.loads(study.old.TABLE.read_text())["development"]["direction"]["beta"]
    )
    err = score.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(score.prior.reader.PATH) as f:
        err = np.concatenate([err, f["grid"][None, ..., 5, 0]])
    rows = {}
    points, draws, keys, audit = [], [], [], []
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == score.factor.RUNS[i]
        w = panel[3]
        blocks = [[], []]
        for t, s in enumerate(score.factor.seal.SCHEDULES):
            g = gains(panel, i, t, z, features, table)
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(128 * j, 128 * (j + 1))
                values = (g[:, sl] * w[t, sl, :, None]).sum(-2)
                for part, mask in meta[2].items():
                    tag = f"{env}/{s}/{part}"
                    row = values[:, mask[sl]].mean(-1)
                    old = ref["trials"][str(n)]["rows"][tag]
                    other = baseline["trials"][str(n)]["rows"][tag]
                    audit.append(
                        float(
                            abs(row[[5, 6, 7, 8]] - [old[9], 0, old[0], other[0]]).max()
                        )
                    )
                    rows[f"{n}/{tag}"] = row.tolist()
                jack = []
                for h in range(sl.start, sl.stop, 32):
                    b = slice(h, h + 32)
                    diff = (g[:1, b] - g[1:, b]).mean(-1)
                    e = err[i, t, b]
                    x = score.study.joint.group(e, diff, w[t, b]).T
                    np.testing.assert_allclose(
                        x, score.prior.audit.pairs(e, diff), atol=2e-14, rtol=0
                    )
                    jack.append(x)
                pseudo = np.concatenate(jack)
                full = np.array(rows[f"{n}/{env}/{s}/all"])
                audit.append(float(abs(pseudo.mean(0) - (full[0] - full[1:])).max()))
                blocks[j].append(pseudo)
        for j, env in enumerate(("usual", "shifted")):
            data = np.column_stack(blocks[j])
            ns = np.random.default_rng(SEEDS[2 * i + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            draws.append(ns.reshape(20000, 128) @ data / 128)
            points.extend(data.mean(0))
            keys.extend(
                f"{n}/{env}/{s}/{m}"
                for s in score.factor.seal.SCHEDULES
                for m in NAMES[1:]
            )
    assert len(set(keys)) == 96 and len(rows) == 72 and max(audit) < 2e-15
    sample = np.column_stack(draws)
    point = np.array(points)
    se = sample.std(0, ddof=1)
    assert sample.shape == (20000, 96)
    critical, lower = score.study.joint.simultaneous.simultaneous(point, sample)
    tests = {}
    for i, k in enumerate(keys):
        prefix, m = k.rsplit("/", 1)
        row = rows[prefix + "/all"]
        assert abs(point[i] - (row[0] - row[NAMES.index(m)])) < 2e-15
        tests[k] = {
            "mean": float(point[i]),
            "se": float(se[i]),
            "lower": None if lower is None else float(lower[i]),
        }
    guards = np.array([v for k, v in rows.items() if not k.endswith("/all")])
    assert guards.shape == (60, 9)
    losses = (guards < 0).sum(0).tolist()
    wins = {
        m: sum(v["mean"] > 0 for k, v in tests.items() if k.endswith("/" + m))
        for m in NAMES[1:]
    }
    positive = sum(v["lower"] is not None and v["lower"] > 0 for v in tests.values())
    return {
        "run": 4264,
        "registration": train.REGISTER,
        "methods": NAMES,
        "weights": paths,
        "controls": LOCKS,
        "negativeFraction": fractions,
        "seeds": SEEDS,
        "draws": 20000,
        "critical": critical,
        "tests": tests,
        "rows": rows,
        "wins": wins,
        "losses": losses,
        "positive": positive,
        "pass": positive == 96 and losses[0] == 0,
        "maxError": max(audit),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    torch.set_num_threads(1)
    check = p.parse_args().check
    if check:
        print("fixture", report(True)["maxError"])
    else:
        print(json.dumps(report(False), indent=2, sort_keys=True, allow_nan=False))
