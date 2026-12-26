"""R789. Isotonic decision weights conditioned on disagreement and inferred applicability."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_cause_credit as credit
import rtm_monotone_limit as limit
import torch

from rtm_model.revision_evidence import digest

hold = limit.symmetric.hold
probe, profile, b = hold.probe, hold.profile, hold.b
trial, ret, ROOT = profile.trial, profile.ret, probe.ROOT
RUNS = (747, 756, 786)


def factor(model, obs, base, point, reply):
    stable = (model.fixed + model.waiting) @ obs
    change = model.active[0].sum((0, 1)) @ obs
    model.observe(obs, base)
    split = torch.stack([stable, change, model.fault])
    if reply is not None:
        split *= 0.01 + 0.98 * (((torch.arange(16) >> point) & 1) == reply).double()
    actual = profile.finish(model, obs, point, reply)
    split /= model.normalizer
    assert (split.sum(0) - actual).abs().max() < 1e-10
    return split.reshape(3, 8, 2).sum(1)


def trace(first, prior, rows, ledger):
    pair = [profile.noise.causes.Filter(start, prior) for start in (first, prior)]
    w = prior.new_tensor([0.5, 0.5])
    out = []
    for i, (obs, base, point, _) in enumerate(rows):
        point, reply = ledger.get(i, (point, None))
        joint = torch.stack([factor(m, obs, base, point, reply) for m in pair])
        w *= torch.stack([m.normalizer for m in pair])
        w /= w.sum()
        out.append(w[:, None, None] * joint)
    return torch.stack(out).numpy()


def build(run, weights, seal):
    records, ctx = [], []
    if run == 786:
        arc = probe.read()
        assert arc["seal"] == seal
        extra = b.fresh.read(ROOT / "rtm-autoresearch-782-extra.json.gz")
        for j, (args, replies, _, _) in enumerate(probe.panels(arc, extra)):
            groups = arc["sealed"]["data"]["groups"][str(profile.RUNS[j // 16])]
            g = j % 8
            offset = (j // 8 % 2) * 8
            pair = [ret.histories(weights, groups[offset + k], None)[n] for n, k in enumerate([g, (g + 3) % 8])]
            _, actions = hold.action.stream(args, 0, lambda i, p, replies=replies: replies[i, p])
            ledger = {
                i: (1 + [a for a in range(4) if a != args[4][i][2]].index(p), replies[i, p])
                for i, p in actions.items()
            }
            records.append([trace(start, weights.prior, args[2], ledger) for start in pair])
            ctx.append([2 * r + t % 2 for _, r, t, _ in args[4]])
    else:
        kind, shift = ("budget", 3) if run == 747 else ("regime", 5)
        arc = b.fresh.read(ROOT / f"rtm-autoresearch-{run}-{kind}-evidence.json.gz")
        assert digest(arc["sealed"]) == arc["seal"] == seal
        for number in (run, run + 1):
            trial.select_fixture(number)
            groups = arc["sealed"]["data"]["groups"][str(number)]
            priors = {(s["split"], s["group"]): ret.histories(weights, s, None) for s in groups}
            for s in groups:
                split, g = s["split"], s["group"]
                pair = (priors[split, g][0], priors[split, (g + shift) % 8][1])
                source, inputs, _ = ret.rel.checks.causes.primary(weights, s, blind=True)
                ledger = {i: ret.rel.checks.read(source, i, "degraded") for i in ret.rel.schedule(inputs)}
                records.append([credit.trace(start, weights.prior, inputs[2], ledger) for start in pair])
                ctx.append([2 * r + t % 2 for _, r, t, _ in source.surveys])
    return np.asarray(records), np.asarray(ctx)


def prepare(path):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    source = json.loads((ROOT / "rtm-autoresearch-788-monotone-limit.json").read_bytes())["cohorts"]
    cache = {}
    for run in RUNS:
        m, ctx = build(run, weights, source[str(run)]["source"])
        assert m.shape == (32, 2, 64, 2, 3, 2) and ctx.shape == (32, 64)
        cache[str(run)] = {"mass": m.tolist(), "ctx": ctx.tolist(), "source": source[str(run)]["source"]}
    b.fresh.write(path, cache)


def regions(a, c, p):
    return 2 * (np.abs(a - c) >= 0.1).astype(int) + (p >= 0.8).astype(int)


def data(cache):
    groups = {}
    for run, x, y, novel, seal in limit.symmetric.cohorts():
        rec = cache[str(run)]
        assert rec["source"] == seal
        m = np.asarray(rec["mass"])
        credit.validate(m.reshape(-1, 2, 3, 2), x.reshape(-1, 4))
        a, c, _, r = np.moveaxis(x, -1, 0)
        applies = m.sum((3, 5))[..., [0, 2]].sum(-1)
        region = regions(a, c, applies)
        rows = np.stack([a, c, r, np.broadcast_to(y[:, None, :], a.shape), region], axis=-1).reshape(-1, 5)
        groups[run] = (rows, novel, seal)
    return groups


def decision(training, public):
    result = public[:, 2].copy()
    for k in range(4):
        mask = (training[:, 4] == k) & (training[:, 0] != training[:, 1])
        if not mask.any():
            continue
        a, c, r, y, _ = training[mask].T
        w, _ = limit.solve(r, a - c, y - c)
        knots, idx = np.unique(r, return_index=True)
        test = public[:, 3] == k
        result[test] = np.interp(public[test, 2], knots, w[idx])
    return result


def evaluate(groups):
    results = {}
    ref = json.loads((ROOT / "rtm-autoresearch-788-monotone-limit.json").read_bytes())["cohorts"]
    for run, (rows, novel, seal) in groups.items():
        train = np.concatenate([x[0] for n, x in groups.items() if n != run])
        weights = decision(train, rows[:, [0, 1, 2, 4]])
        a, c, r, y, region = rows.T
        scores = []
        for k in range(4):
            part = rows[region == k, :4]
            scores.append({"paths": len(part), "gainUpper": limit.assess(part)["gainUpper"] if len(part) else 0.0})
        upper = sum(s["paths"] * s["gainUpper"] for s in scores) / len(rows)
        base = (c + r * (a - c) - y) ** 2
        loss = (c + weights * (a - c) - y) ** 2
        assert abs(base.mean() - ref[str(run)]["direct"]) < 1e-10
        assert upper + 1e-10 >= max(ref[str(run)]["gainUpper"], float((base - loss).mean()))
        delta = (base - loss).reshape(32, 2, 64)
        improvement = hold.summarize(delta.mean(1), novel)
        passed = improvement["gain"] >= 0.0005 and improvement["interval"][0] > 0 and improvement["novel"] >= 0
        results[str(run)] = {
            "seal": seal,
            "regions": scores,
            "gainUpper": upper,
            "below002": upper < 0.002,
            "heldOut": float(loss.mean()),
            "direct": float(base.mean()),
            "improvement": improvement,
            "originalSwapped": delta.mean((0, 2)).tolist(),
            "pass": passed,
        }
    return {"run": 789, "newTargets": 0, "cohorts": results, "advance": all(row["pass"] for row in results.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "audit"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        prepare(args.path)
    else:
        b.decoder.print_report(evaluate(data(b.fresh.read(args.path))) | {"sha256": b.decoder.sha256_file(args.path)})
