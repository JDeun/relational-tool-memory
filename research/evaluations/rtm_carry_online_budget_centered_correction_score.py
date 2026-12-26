"""R3930-3944. Joint evaluation of centered trust and matched history swaps."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_centered_correction as training
import rtm_carry_online_budget_correction_score as base
import rtm_carry_online_budget_history_swap as swap
import torch

score = base.score
TABLE = base.TABLE
TABLE_LOCK = base.TABLE_LOCK
PATH = swap.blend.PATH
LOCK = "26a21a8edec5a73fd5b043ec86e0bfe9017180e2c771cb872e88cecc703af72b"
SEEDS = tuple(range(394401, 394407))
NAMES = (*base.NAMES, "R3904")
IDS = [*base.IDS, 13]


def report(
    check,
    *,
    candidate=training,
    run=3944,
    registration="65bbccc1",
    seeds=SEEDS,
    extra=None,
    additional=(),
    annotate=None,
):
    ids = list(IDS)
    names = NAMES
    references = []
    if extra is not None:
        saved, centered, digest, check_inputs = extra
        references = [(saved, centered, digest), *additional]
        for source, _, _ in references:
            ids.append(len(names))
            names = (*names, f"R{source['run']}")
    assert len(set(names)) == len(names)

    assert swap.sha(PATH) == LOCK
    previous = json.loads(PATH.read_text())
    ref, features, original, baseline, oldhash = base.load(False)
    assert oldhash == previous["weights"]
    if extra is None or check:
        with patch.object(base, "training", candidate):
            _, data, _, rates, hashes = base.load(check)
        if extra is not None:
            data = candidate.prepare()[2]
    else:
        with (
            patch.object(base.train, "output", candidate.output),
            patch.object(base.train, "prepare", candidate.prepare),
        ):
            _, data, rates, hashes = base.previous.load(False)
    for k in features:
        if extra is None or k != "x":
            np.testing.assert_array_equal(data[k], features[k])
    if extra is not None:
        check_inputs(data, features, check)
    outputs = []
    for index, seed in enumerate(candidate.dual.train.SEEDS):
        path = base.training.output(seed) if check else candidate.output(seed)
        with np.load(path) as z:
            if not check:
                np.testing.assert_allclose(
                    base.signed(rates[index, :6]),
                    np.tanh(z["scores"]),
                    atol=4e-15,
                    rtol=0,
                )
            outputs.append(np.tanh(z["scores"][swap.IDS]))
    raw = np.stack(outputs)
    exchange = {}
    improved = 0
    external = json.loads(TABLE.read_text())
    table = np.array(external["development"]["direction"]["beta"])
    old = score.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(score.prior.reader.PATH) as f:
        errs = np.concatenate([old, f["grid"][None, ..., 5, 0]])
    trials = {}
    audit = []
    samples = []
    mu = []
    labels = []
    wins = 0
    hold = 0
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == score.factor.RUNS[i]
        weights = panel[3]
        rows = {}
        refrows = ref["trials"][str(n)]["rows"]
        gains = []
        for t, schedule in enumerate(score.factor.seal.SCHEDULES):
            new, error = base.effects(features, panel, original, rates, i, t, table)
            reference, err = base.effects(
                features, panel, original, baseline, i, t, table
            )
            g = np.concatenate([new, reference[:1]])
            for _, previous_rates, _ in references:
                earlier, residual = base.effects(
                    features, panel, original, previous_rates, i, t, table
                )
                audit.append(residual)
                g = np.concatenate([g, earlier[:1]])
            switched, _, swap_error = swap.compare(panel, i, t, features, raw, table)
            audit.extend((err, swap_error))
            gains.append(g.mean(-1))
            audit.append(error)
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(j * 128, (j + 1) * 128)
                values = (g[:, sl] * weights[t, sl, :, None]).sum(2)
                for part, mask in meta[2].items():
                    k = f"{env}/{schedule}/{part}"
                    row = values[:, mask[sl]].mean(-1)
                    audit.extend(abs(row[[9, 11]] - np.array(refrows[k])[[9, 0]]))
                    audit.append(abs(row[12] - external["rows"][f"{n}/{k}"][4] * 1e-6))
                    prev = np.array(previous["trials"][str(n)]["rows"][k])
                    audit.append(abs(row[13] - prev[0]))
                    for idx, (doc, _, _) in enumerate(references, 14):
                        value = doc["trials"][str(n)]["rows"][k][0]
                        audit.append(abs(row[idx] - value))
                    own, moved = switched[:, :, sl][:, :, mask[sl]].mean(-1)
                    expected = prev if check else row
                    audit.append(abs(own - expected[swap.IDS]).max())
                    gap = own - moved
                    assert gap[2] == 0
                    exchange[f"{n}/{k}"] = gap.tolist()
                    if check:
                        np.testing.assert_allclose(
                            row[[0, 2, 3, 4, 6, 7, 8]], row[9], atol=1e-15, rtol=0
                        )
                        np.testing.assert_allclose(row[[1, 10]], 0, atol=1e-15, rtol=0)
                    rows[k] = row
        for j, env in enumerate(("usual", "shifted")):
            cols = []
            for t, schedule in enumerate(score.factor.seal.SCHEDULES):
                blocks = []
                k = f"{env}/{schedule}/all"
                diff = gains[t][:1] - gains[t][ids]
                for h in range(128 * j, 128 * (j + 1), 32):
                    sl = slice(h, h + 32)
                    e = errs[i, t, sl]
                    x = score.study.joint.group(e, diff[:, sl], weights[t, sl]).T
                    np.testing.assert_allclose(
                        x, score.prior.audit.pairs(e, diff[:, sl]), rtol=0, atol=1e-14
                    )
                    blocks.append(x)
                b = np.concatenate(blocks)
                audit.append(abs(b.mean(0) - (rows[k][0] - rows[k][ids])).max())
                cols.append(b)
                labels.extend(f"{n}/{env}/{schedule}/{names[m]}" for m in ids)
            paired = np.column_stack(cols)
            ns = np.random.default_rng(seeds[2 * i + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            mu.extend(paired.mean(0))
            samples.append(ns.reshape(20000, 128) @ paired / 128)
        full, guards = [
            np.stack([v for k, v in rows.items() if k.endswith("/all") == flag])
            for flag in (True, False)
        ]
        assert full.shape == (4, len(names)) and guards.shape == (20, len(names))
        avg = full.mean(0)
        losses = (guards < 0).sum(0)
        protected = (
            [float(rows[f"shifted/{s}/change"][0]) for s in score.factor.seal.SCHEDULES]
            if n == 3456
            else []
        )
        ok = (
            avg[0] > max(avg[1:])
            and avg[0] * 1e6 >= external["developmentTargets"][i]
            and losses[0] <= losses[12]
            and all(x >= 0 for x in protected)
        )
        counts = (full[:, :1] > full).sum(0)
        improved += int(counts[13])
        wins += int(counts[12])
        hold += int(counts[1])
        trials[n] = {
            "mean": avg.tolist(),
            "losses": losses.tolist(),
            "wins": counts.tolist(),
            "protected": protected,
            "pass": bool(ok),
            "rows": {k: v.tolist() for k, v in rows.items()},
        }
    matrix = np.column_stack(samples)
    point = np.array(mu)
    assert (
        len(set(labels)) == 12 * len(ids)
        and matrix.shape == (20000, 12 * len(ids))
        and max(audit) < 2e-15
    )
    for key, value in zip(labels, point, strict=True):
        trial, env, schedule, method = key.split("/")
        row = trials[int(trial)]["rows"][f"{env}/{schedule}/all"]
        assert abs(value - (row[0] - row[names.index(method)])) < 2e-15
    critical, lo = score.study.joint.simultaneous.simultaneous(point, matrix)
    gaps = np.array([v for k, v in exchange.items() if k.endswith("/all")])
    effects = np.column_stack([gaps[:, 0], gaps[:, 0] - gaps[:, 1]])
    counts = (effects > 0).sum(0)
    averages = effects.reshape(3, 4, 2).mean(1)
    swap_pass = bool((counts >= 8).all() and (averages > 0).all())
    if check:
        assert counts.tolist() == [2, 1]
        assert max(audit) < 2e-15
        print("R3856, R3880, R3904 and R3924 replay and both endpoints", max(audit))
        return
    se = matrix.std(0, ddof=1)
    if lo is not None:
        z = np.percentile(np.max((matrix - point) / se, axis=1), 95)
        np.testing.assert_allclose(lo, point - z * se, atol=1e-15, rtol=0)
    contrasts = {
        k: {
            "mean": float(point[i]),
            "se": float(se[i]),
            "lower": None if lo is None else float(lo[i]),
        }
        for i, k in enumerate(labels)
    }
    doc = {
        "run": run,
        "registration": registration,
        "vsPrevious": improved,
        "swaps": {
            "counts": counts.tolist(),
            "averages": averages.tolist(),
            "gaps": exchange,
            "pass": swap_pass,
        },
        "crossFit": training.LOCK,
        "directionTable": TABLE_LOCK,
        "source": LOCK,
        "weights": hashes,
        "seeds": seeds,
        "draws": 20000,
        "trials": trials,
        "names": names,
        "wins": wins,
        "vsDirect": hold,
        "critical": critical,
        "positive": None if lo is None else int((lo > 0).sum()),
        "contrasts": contrasts,
        "maxError": float(max(audit)),
        "pass": swap_pass
        and improved >= 8
        and wins >= 8
        and hold >= 8
        and all(r["pass"] for r in trials.values()),
    }
    if extra is not None:
        vs_centered = sum(v["wins"][14] for v in trials.values())
        positive = [
            int((lo[j :: len(ids)] > 0).sum()) if lo is not None else 0 for j in (0, 1)
        ]
        assert ids[:2] == [1, 5]
        doc.update(
            centered=digest, vsCentered=vs_centered, positiveVsDirectAndOff=positive
        )
        doc["pass"] = doc["pass"] and vs_centered >= 8 and min(positive) > 0
    for idx, (result, _, lock) in enumerate(additional, 15):
        count = sum(v["wins"][idx] for v in trials.values())
        doc[f"vsR{result['run']}"] = count
        doc[f"sourceR{result['run']}"] = lock
        doc["pass"] = doc["pass"] and count >= 8
    if annotate is not None:
        annotate(doc, data, raw, table)
    print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    report(p.parse_args().check)
