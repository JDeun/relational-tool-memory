"""R3967-3972. Factorial decomposition of history swaps with both writes crossed."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_crossed_writes as bank
import rtm_carry_online_budget_history_swap as swap
import torch

study = swap.study
score = study.score
sha = bank.export.sha
SOURCE = bank.ROOT / "rtm-autoresearch-3944-centered-score.json"
LOCK = "960aae8605df23942f9f5d5aeeacec102c0732c55d35e8f7aa611b511719f6c3"
BANK = "9a2d59553634853567aa713d3a2fc0463912c22455d905273b1d0e192aaafbac"


def gains(signed, baseline, start, target, d):
    rate = baseline + signed * np.where(signed < 0, baseline, 1 - baseline)
    forecast = start + rate * d
    value = ((target - start) ** 2 - (target - forecast) ** 2).mean(0)
    check = 2 * (target - start) * d * rate.mean(0) - d**2 * (rate**2).mean(0)
    return value, float(abs(check - value).max())


def evaluate(
    panel, i, t, features, keys, codes, signals, table, *, measure=gains, channels=2
):
    n, p, q, w, y, v, *_ = panel
    num, lock = score.factor.alignment.SOURCES[i]
    source = bank.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
    assert sha(source) == lock
    with np.load(source) as f:
        u = f["steps"][:, 5] + 2
    valid, ids = bank.placement(features, n, t)
    np.testing.assert_array_equal(valid, v > u)
    ab = score.study.cross_predictions(i)[0, t]
    delta = ab + 0.8 * (q[t] - ab) - p[t]
    h, r, k = np.where((delta != 0) & (w[t, :, :, None] > 0))
    sums = np.zeros((channels, 4, 256, 64))
    covered = 0
    error = 0.0
    for block in range(8):
        for update in (False, True):
            members = np.flatnonzero(
                (np.arange(256) // 32 == block) & (valid == update)
            )
            mask = (h // 32 == block) & (valid[h] == update)
            a, j, b = h[mask], r[mask], k[mask]
            if not len(a):
                continue
            covered += len(a)
            late = update & (b >= v[a])
            stage = late.astype(int)
            age = b - np.where(late, v[a], u[a])
            assert age.min() >= 0
            d = delta[a, j, b]
            side = (d < 0).astype(int)
            baseline = table[2 * (age + 64 * stage) + (d > 0)]
            start = p[t, a, j, b]
            target = y[a, b]
            own = ids[stage, a, j]
            ranges = np.searchsorted(members, a)
            total = np.zeros((channels, 4, len(a)))
            for shift in range(len(members)):
                donor = members[(ranges + shift) % len(members)]
                other = ids[stage, donor, j]
                left = np.stack((own, own, other, other))
                right = np.stack((own, other, own, other))
                code = codes[left] * len(codes) + right
                pos = np.searchsorted(keys, code)
                np.testing.assert_array_equal(keys[pos], code)
                value, err = measure(
                    signals[:, :, pos, side], baseline, start, target, d
                )
                error = max(error, err)
                if shift == 0:
                    np.testing.assert_array_equal(
                        value, np.repeat(value[:, :1], 4, axis=1)
                    )
                total += value / len(members)
            for method in range(channels):
                for cell in range(4):
                    np.add.at(
                        sums[method, cell], (a, b), total[method, cell] * w[t, a, j]
                    )
    assert covered == len(h) and error < 2e-15
    return sums, error


def report(check):
    assert sha(SOURCE) == LOCK and sha(study.TABLE) == study.TABLE_LOCK
    ref = json.loads(SOURCE.read_text())
    table = np.array(
        json.loads(study.TABLE.read_text())["development"]["direction"]["beta"]
    )
    features, x, keys, codes, original, locks = bank.plan()
    assert bank.digest(x) == BANK and list(locks) == ref["weights"]
    raw = []
    files = []
    for i in range(5):
        if check:
            # Use the genuine direct weights for both channels to test all crossed paths.
            with np.load(bank.train.output(bank.dual.train.SEEDS[i])) as z:
                w = z["w_direct"]
                u = (x[:, 0] @ w[0]) * (x[:, 1] @ w[1])
                q = u[:, ::2] - u[:, 1::2]
                pred = (q - q.mean(1, keepdims=True))[:, bank.dual.SLOTS]
                raw.append(np.stack([pred, pred]))
        else:
            path = bank.output(i)
            assert path.with_suffix(".json").exists()
            with np.load(path) as z:
                raw.append(bank.validate(z, x, original, locks, i))
            files.append(sha(path))
    signals = np.tanh(np.stack(raw))
    errors = []
    rows = {}
    compare = [1, 1] if check else [0, 1]
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == bank.RUNS[i]
        for t, schedule in enumerate(score.factor.seal.SCHEDULES):
            effects, err = evaluate(panel, i, t, features, keys, codes, signals, table)
            errors.append(err)
            for j, env in enumerate(("usual", "shifted")):
                for name, flag in meta[2].items():
                    mask = flag & (np.arange(256)[:, None] // 128 == j)
                    key = f"{env}/{schedule}/{name}"
                    tag = f"{n}/{key}"
                    values = effects[:, :, mask].mean(-1)
                    aa, ab, ba, bb = values.T
                    left = (aa - ba + ab - bb) / 2
                    right = (aa - ab + ba - bb) / 2
                    interaction = aa - ab - ba + bb
                    old = np.array(ref["trials"][str(n)]["rows"][key])[compare]
                    gap = np.array(ref["swaps"]["gaps"][tag])[compare]
                    errors.extend(
                        [
                            abs(aa - old).max(),
                            abs(aa - bb - gap).max(),
                            abs(left + right - gap).max(),
                        ]
                    )
                    rows[tag] = {
                        "gains": values.tolist(),
                        "first": left.tolist(),
                        "second": right.tolist(),
                        "joint": interaction.tolist(),
                    }
    assert len(rows) == 72 and max(errors) < 2e-15
    full = [r for k, r in rows.items() if k.endswith("/all")]
    values = np.array([r["gains"] for r in full])
    interaction = np.array([r["joint"] for r in full])
    paired = np.column_stack([interaction[:, 0], interaction[:, 0] - interaction[:, 1]])
    counts = (paired > 0).sum(0)
    means = paired.reshape(3, 4, 2).mean(1)
    both = (values[:, :, 0] > values[:, :, 1:3].max(-1)).sum(0)
    passed = bool((counts >= 8).all() and (means > 0).all())
    if check:
        assert np.array_equal(values[:, 0], values[:, 1]) and counts[1] == 0
        print("direct reconstruction", max(errors))
        return
    doc = {
        "run": 3972,
        "registration": "1215a7f6",
        "source": LOCK,
        "bank": BANK,
        "files": files,
        "methods": ["internal", "direct"],
        "cells": ["AA", "AB", "BA", "BB"],
        "rows": rows,
        "counts": counts.tolist(),
        "both": both.tolist(),
        "means": means.tolist(),
        "maxError": float(max(errors)),
        "pass": passed,
    }
    print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    report(parser.parse_args().check)
