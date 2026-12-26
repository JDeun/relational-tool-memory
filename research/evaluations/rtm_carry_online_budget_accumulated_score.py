"""R3718-3732. Matched trajectory stability and simultaneous response contrasts."""

import argparse
import json
from itertools import combinations
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_accumulated as fit
import rtm_carry_online_budget_deviation_scale as scale
import torch

prev = scale.candidate
score = prev.score
train = fit.train
SEEDS = tuple(range(373201, 373207))
LOCK = "519872021d5929d9944ba2cb3af92c66fdc82ff66ab3788e308dfb126d0bbae1"
LABELS = (*prev.LABELS, "R3700")


def stability(source):
    rows = []
    hashes = []
    for seed in train.SEEDS:
        path = source(seed)
        hashes.append(prev.sha(path))
        with np.load(path) as f:
            assert f["neutral"].max() < 1e-8
            for k in ("internal", "direct", "mixed"):
                init = fit.base.model.policy.policy.initial(k).numpy()
                np.testing.assert_array_equal(f["w_" + k][1, 0], init[1, 0])
            rows.append(np.stack([f[k] for k in score.NAMES]))
    raw = np.stack(rows)
    assert raw.shape == (5, 7, 6971)
    rates = 1 / (1 + 0.25 * np.exp(-2 * raw))
    by_input = rates.var(0)
    other = sum((rates[i] - rates[j]) ** 2 for i, j in combinations(range(5), 2)) / 25
    np.testing.assert_allclose(by_input, other, atol=1e-15, rtol=0)
    return hashes, {
        k: {
            "order": float(by_input[m].mean()),
            "input": float(rates[:, m].var(-1).mean()),
            "means": rates[:, m].mean(-1).tolist(),
        }
        for m, k in enumerate(score.NAMES)
    }


def joint(primary, past, reference, previous, current, check):
    early = score.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(score.prior.reader.PATH) as f:
        errors = np.concatenate([early, f["grid"][None, ..., 5, 0]])
    points, samples, labels = [], [], []
    audit = []
    for i, n in enumerate(score.factor.RUNS):
        for j, env in enumerate(("usual", "shifted")):
            columns = []
            for t, s in enumerate(score.factor.seal.SCHEDULES):
                key = f"{env}/{s}/all"
                k = n, t
                base, w = past[k]
                old, v = previous[k]
                now, u = current[k]
                np.testing.assert_array_equal(w, v)
                np.testing.assert_array_equal(w, u)
                diff = now[:1] - np.concatenate([now[[1, 5, 6, 7]], base[:1], old[:1]])
                groups = []
                for h in range(128 * j, 128 * (j + 1), 32):
                    sl = slice(h, h + 32)
                    e, g = errors[i, t, sl], diff[:, sl]
                    a = score.prior.audit.pairs(e, g)
                    b = score.study.joint.group(e, g, w[sl]).T
                    np.testing.assert_allclose(a, b, atol=1e-14, rtol=0)
                    groups.append(b)
                x = np.concatenate(groups)
                tag = f"{n}/{env}/{s}/"
                expected = [primary["contrasts"][tag + k]["mean"] for k in prev.LABELS]
                expected.append(
                    primary["trials"][n]["rows"][key][0]
                    - reference["trials"][str(n)]["rows"][key][0]
                )
                audit.append(float(abs(x.mean(0) - expected).max()))
                columns.append(x)
                labels.extend(tag + k for k in LABELS)
            x = np.column_stack(columns)
            ns = np.random.default_rng(SEEDS[2 * i + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            points.extend(x.mean(0))
            samples.append(ns.reshape(20000, 128) @ x / 128)
    mu = np.array(points)
    draws = np.column_stack(samples)
    assert max(audit) < 1e-15 and draws.shape == (20000, 72) and len(set(labels)) == 72
    critical, lo = score.study.joint.simultaneous.simultaneous(mu, draws)
    se = draws.std(0, ddof=1)
    if check:
        assert not draws[:, 5::6].any() and lo is None
    else:
        for i, k in enumerate(labels):
            if not k.endswith("/R3700"):
                assert abs(se[i] - primary["contrasts"][k]["se"]) < 1e-15
        if lo is not None:
            z = np.percentile(np.max((draws - mu) / se, axis=1), 95)
            np.testing.assert_allclose(lo, mu - z * se, rtol=0, atol=1e-15)
    contrasts = {
        k: {
            "mean": float(mu[i]),
            "se": float(se[i]),
            "lower": None if lo is None else float(lo[i]),
        }
        for i, k in enumerate(labels)
    }
    return {
        "contrasts": contrasts,
        "critical": critical,
        "positive": None if lo is None else int((lo > 0).sum()),
        "jointError": max(audit),
    }


def run(check):
    assert prev.sha(scale.PATH) == LOCK
    ref = json.loads(scale.PATH.read_text())
    old, past = prev.previous()
    hashes, prior = stability(train.output)
    assert hashes == ref["weights"]
    with train.centered():
        # Replay R3700 using its own bootstrap seeds, not R3608 defaults.
        with patch.object(score, "SEEDS", prev.SEEDS):
            first, previous = prev.capture()
        assert list(first["seeds"]) == ref["seeds"]
        verified = prev.evaluate(old, past, first, previous)
        assert json.loads(json.dumps(verified, allow_nan=False)) == ref
        if check:
            proof = joint(verified, past, ref, previous, previous, True)
            print(
                "R3700 stability", prior["internal"], "joint error", proof["jointError"]
            )
            return
        with (
            patch.object(fit.base, "output", fit.output),
            patch.object(score, "SEEDS", SEEDS),
            patch.object(prev, "SEEDS", SEEDS),
        ):
            second, current = prev.capture()
            primary = prev.evaluate(old, past, second, current)
    hashes, after = stability(fit.output)
    assert hashes == primary["weights"]
    full = joint(primary, past, ref, previous, current, False)
    ratio = after["internal"]["order"] / prior["internal"]["order"]
    passed = primary["pass"] and ratio <= 0.5
    for n, item in primary["trials"].items():
        earlier = ref["trials"][str(n)]
        item["vs3700"] = sum(
            v[0] > earlier["rows"][k][0]
            for k, v in item["rows"].items()
            if k.endswith("/all")
        )
        item["pass"] = (
            item["pass"]
            and item["mean"][0] > earlier["mean"][0]
            and item["losses"][0] <= earlier["losses"][0]
        )
        passed = passed and item["pass"]
    doc = {
        **primary,
        **full,
        "run": 3732,
        "registration": "9d9b24d7",
        "reference": LOCK,
        "priorStability": prior,
        "stability": after,
        "varianceRatio": ratio,
        "pass": bool(passed),
        "seeds": SEEDS,
    }
    print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
