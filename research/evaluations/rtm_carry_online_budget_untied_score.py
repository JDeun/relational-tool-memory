"""R4221-4224. Compare each registered reader to an independent bilinear pair."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_untied as train
import torch

study = train.study
score = study.score
SEEDS = tuple(range(422401, 422407))
METHODS = ("internal", "direct")
REGISTER = "a338782bb4e05276ea46bf40a46c16605fbca1cd"


def inputs(check):
    features, refs, signals, hashes = study.sources(False)
    if check:
        return features, refs, signals, signals[:, :, 1] * 0.75, hashes, {}
    weights = {}
    values = []
    x = features["x"].reshape(-1, 2, 8)
    for arm, ref in zip(study.ARMS, refs, strict=True):
        rows = []
        for seed, lock in zip(train.dual.train.SEEDS, ref["weights"], strict=True):
            p = train.path(arm, seed)
            weights[p.name] = study.sha(p)
            with np.load(p) as z:
                assert (
                    str(z["arm"]) == arm
                    and int(z["seed"]) == seed
                    and str(z["source"]) == lock
                )
                assert z["audit"].max() < 1e-10 and z["losses"].shape == (640,)
                np.testing.assert_array_equal(
                    z["order"].ravel(), np.random.default_rng(seed).permutation(2560)
                )
                w = z["weights"]
                assert w.shape == (2, 8, 8)
                out = np.einsum("bi,kij,bj->bk", x[:, 0], w, x[:, 1])
                np.testing.assert_allclose(out, z["scores"], atol=1e-12, rtol=0)
                rows.append(np.tanh(z["scores"]))
        values.append(rows)
    new = np.array(values)
    assert new.shape == signals[:, :, 0].shape
    return features, refs, signals, new, hashes, weights


def report(check):
    features, refs, signals, new, hashes, weights = inputs(check)
    assert study.sha(study.old.TABLE) == study.old.TABLE_LOCK
    table = np.array(
        json.loads(study.old.TABLE.read_text())["development"]["direction"]["beta"]
    )
    err = score.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(score.prior.reader.PATH) as f:
        err = np.concatenate([err, f["grid"][None, ..., 5, 0]])
    rows = {}
    means, draws, keys, audit = [], [], [], []
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == score.factor.RUNS[i]
        w = panel[3]
        blocks = [[], []]
        for t, s in enumerate(score.factor.seal.SCHEDULES):
            old = study.gains(panel, i, t, signals, features, table)
            pair = study.gains(
                panel, i, t, np.stack([new, signals[:, :, 1]], axis=2), features, table
            )
            np.testing.assert_array_equal(pair[:, 1], old[:, 1])
            g = np.concatenate([old, pair[:, :1]], axis=1)
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(128 * j, 128 * (j + 1))
                v = (g[:, :, sl] * w[t, sl, :, None]).sum(-2)
                for part, mask in meta[2].items():
                    tag = f"{env}/{s}/{part}"
                    row = v[:, :, mask[sl]].mean(-1)
                    for a, ref in enumerate(refs):
                        audit.append(
                            float(
                                abs(
                                    row[a, :2] - ref["trials"][str(n)]["rows"][tag][:2]
                                ).max()
                            )
                        )
                    rows[f"{n}/{tag}"] = row.tolist()
                jack = []
                for h in range(sl.start, sl.stop, 32):
                    b = slice(h, h + 32)
                    diff = (old[:, :, b] - pair[:, :1, b]).mean(-1).reshape(8, 32, 9)
                    e = err[i, t, b]
                    x = score.study.joint.group(e, diff, w[t, b]).T
                    np.testing.assert_allclose(
                        x, score.prior.audit.pairs(e, diff), atol=2e-14, rtol=0
                    )
                    jack.append(x)
                pseudo = np.concatenate(jack)
                full = np.asarray(rows[f"{n}/{env}/{s}/all"])
                audit.append(
                    float(
                        abs(pseudo.mean(0) - (full[:, :2] - full[:, 2:]).ravel()).max()
                    )
                )
                blocks[j].append(pseudo)
        for j, env in enumerate(("usual", "shifted")):
            data = np.column_stack(blocks[j])
            ns = np.random.default_rng(SEEDS[2 * i + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            draws.append(ns.reshape(20000, 128) @ data / 128)
            means.extend(data.mean(0))
            keys.extend(
                f"{n}/{env}/{s}/{arm}/{m}"
                for s in score.factor.seal.SCHEDULES
                for arm in study.ARMS
                for m in METHODS
            )
    assert len(set(keys)) == 96 and len(rows) == 72 and max(audit) < 2e-15
    sample = np.column_stack(draws)
    point = np.array(means)
    se = sample.std(0, ddof=1)
    assert sample.shape == (20000, 96) and (se > 0).all()
    critical = float(np.percentile(abs((sample - point) / se).max(1), 95))
    tests = {}
    for i, k in enumerate(keys):
        prefix, arm, m = k.rsplit("/", 2)
        row = rows[prefix + "/all"][study.ARMS.index(arm)]
        assert abs(point[i] - (row[METHODS.index(m)] - row[2])) < 2e-15
        tests[k] = {
            "mean": float(point[i]),
            "se": float(se[i]),
            "lower": float(point[i] - critical * se[i]),
            "upper": float(point[i] + critical * se[i]),
        }
    guards = np.array([v for k, v in rows.items() if not k.endswith("/all")])
    assert guards.shape == (60, 4, 3)
    summary = {}
    for a, arm in enumerate(study.ARMS):
        item = {"losses": (guards[:, a] < 0).sum(0).tolist()}
        for m in METHODS:
            subset = [v for k, v in tests.items() if k.endswith(f"/{arm}/{m}")]
            assert len(subset) == 12
            item[m] = [sum(v[key] > 0 for v in subset) for key in ("mean", "lower")] + [
                sum(v["upper"] < 0 for v in subset)
            ]
        item["pass"] = item["losses"][0] == 0 and item["internal"][1] == 12
        summary[arm] = item
    return {
        "run": 4224,
        "registration": REGISTER,
        "arms": study.ARMS,
        "methods": [*METHODS, "untied"],
        "weights": weights,
        "sources": hashes,
        "seeds": SEEDS,
        "draws": 20000,
        "critical": critical,
        "tests": tests,
        "rows": rows,
        "summary": summary,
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
        assert len(REGISTER) == 40
        print(json.dumps(report(False), indent=2, sort_keys=True, allow_nan=False))
