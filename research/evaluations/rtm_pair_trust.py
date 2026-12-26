"""R814. Anonymous pairs of signed experiences with dynamic subset probabilities."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import rtm_notice_direction as direction
import torch

b, trial, ROOT = direction.b, direction.trial, direction.ROOT
VERSIONS = (803, 806)
LANES = list(product((-1, 0, 1), repeat=2))
PAIRS = list(product((0, 1), repeat=2))
INDEX = np.array([[LANES.index(x) for x in ((-1, -1), (i, -1), (-1, j), (i, j))] for i, j in PAIRS])
TRUTH = [3, 1, 2, 0]


def mix(p, logw):
    w = np.exp(logw - logw.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    return (p * w).sum(-1), w


def lane(ret, start, prior, rows, ledger):
    m = ret.rel.learn.FIXED(start, prior)
    trace = []
    for i, (obs, base, point, witness) in enumerate(rows):
        m.observe(obs, base)
        mass = m.finish(point, witness, ledger.get(i))[0]
        trace.append([float(mass[1::2].sum()), float(m.normalizer)])
    p, z = np.array(trace).T
    assert np.all(z > 0)
    return np.array([p, np.log(z).cumsum()])


def group(ret, weights, s, records):
    source, inputs, _ = ret.rel.checks.causes.primary(weights, s, blind=True)
    ledger = {i: ret.rel.checks.read(source, i, "degraded") for i in ret.rel.schedule(inputs)}
    assert len(source.visible) == 32 and len(ledger) == 8
    assert set(ledger) == {i for i, row in enumerate(s["rows"]) if "degraded" in row}
    split, g = s["split"], s["group"]
    a = [records[split, t][0] for t in (g, (g + 3) % 8)]
    c = [records[split, t][1] for t in (g, (g + 5) % 8)]
    priors = []
    for i, j in LANES:
        evidence = ([a[i]] if i >= 0 else []) + ([c[j]] if j >= 0 else [])
        first = weights.posterior(evidence)[0] if evidence else weights.prior
        if len(evidence) == 2:
            torch.testing.assert_close(first, weights.posterior(evidence[::-1])[0], rtol=0, atol=1e-12)
        priors.append(first)
    trace = np.stack([lane(ret, start, weights.prior, inputs[2], ledger) for start in priors])
    compatibility = []
    for ids in INDEX:
        _, pa, pb, pab = [priors[k] for k in ids]
        shared = pa * pb / weights.prior
        torch.testing.assert_close(shared / shared.sum(), pab, rtol=0, atol=1e-12)
        compatibility.append(float(shared.sum()))
    return trace, compatibility


def panel(data):
    p, z = np.array(data["trace"])[:, INDEX].transpose(3, 0, 1, 4, 2)
    return p, z, np.asarray(data["labels"])[:, None, :], np.asarray(data["novel"], bool)


def collect(version):
    run, x, y, novel, seal = direction.data(version)
    archive = b.fresh.read(ROOT / f"rtm-autoresearch-{version}-notice-evidence.json.gz")
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    traces, compatibility = [], []
    with run.fresh_domains():
        for v in run.study.RUNS:
            trial.select_fixture(v)
            scopes = archive["sealed"]["data"]["groups"][str(v)]
            records = {
                (s["split"], s["group"]): trial.calibration_masks(
                    s["meta"], s["events"] + [s["donor"]], s["split"], s["group"]
                )
                for s in scopes
            }
            for s in scopes:
                trace, c = group(run.study.regime.ret, weights, s, records)
                traces.append(trace)
                compatibility.append(c)
    data = {
        "seal": seal,
        "trace": np.stack(traces).tolist(),
        "compatibility": compatibility,
        "labels": y.tolist(),
        "novel": novel.tolist(),
    }
    p, z, _, _ = panel(data)
    assert p.shape == (32, 4, 64, 4)
    for idx, cols in enumerate(([0, 1], [1, 3])):
        q, w = mix(p[..., [0, idx + 1]], z[..., [0, idx + 1]])
        replay = np.stack([p[..., idx + 1], p[..., 0], q, w[..., 1]], -1)
        for col in cols:
            np.testing.assert_allclose(replay[:, col], x[:, idx], rtol=0, atol=1e-10)
    return data


def losses(p, z, y):
    pred, w = mix(p, z)
    one = [mix(p[..., [0, i]], z[..., [0, i]])[0] for i in (1, 2)]
    perm = [0, 2, 1, 3]
    np.testing.assert_allclose(pred, mix(p[..., perm], z[..., perm])[0], atol=1e-12, rtol=0)
    withdrawn = w.copy()
    withdrawn[..., 2:] = 0
    np.testing.assert_allclose(one[0], (withdrawn * p).sum(-1) / withdrawn.sum(-1), atol=1e-12, rtol=0)
    withdrawn[..., 2:] = w[..., 2:]
    np.testing.assert_array_equal(pred, (withdrawn * p).sum(-1))
    estimates = {
        "dynamic": pred,
        "ignore": p[..., 0],
        "both": p[..., 3],
        "fixed": p.mean(-1),
        "exactlyOne": mix(p[..., 1:3], z[..., 1:3])[0],
        "reference": np.stack([p[:, i, :, k] for i, k in enumerate(TRUTH)], 1),
    }
    errors = {k: (v - y) ** 2 for k, v in estimates.items()}
    errors["single"] = sum((v - y) ** 2 for v in one) / 2
    return errors, w


def score(data):
    p, z, y, novel = panel(data)
    errors, w = losses(p, z, y)
    table = {
        k: {
            "early": float(v[:, :, :8].mean()),
            "all": float(v.mean()),
            "novelEarly": float(v[novel, :, :8].mean()),
            "byPair": v[:, :, :8].mean((0, 2)).tolist(),
        }
        for k, v in errors.items()
    }
    margins = {
        k: table[k]["early"] - table["dynamic"]["early"] for k in ("single", "ignore", "both", "fixed", "exactlyOne")
    }
    advantage = [float((w[:, i, :8, i] - w[:, i, :8, 3 - i]).mean()) for i in (1, 2)]
    ok = (
        min(margins.values()) >= 0.001
        and min(advantage) > 0
        and all(table["single"][k] >= table["dynamic"][k] for k in ("all", "novelEarly"))
    )
    return {"brier": table, "gain": margins, "correctMinusIncorrect": advantage, "advance": ok}


def read():
    path = ROOT / "rtm-autoresearch-814-paths.json.gz"
    ref = json.loads((ROOT / "rtm-autoresearch-814-pair.json").read_bytes())
    assert b.decoder.sha256_file(path) == ref["sha256"]
    return b.fresh.read(path)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sets = {str(v): collect(v) for v in VERSIONS}
    reports = {k: score(data) for k, data in sets.items()}
    b.fresh.write(args.output, sets)
    b.decoder.print_report(
        {
            "run": 814,
            "newTargets": 0,
            "sets": reports,
            "sha256": b.decoder.sha256_file(args.output),
            "advance": all(r["advance"] for r in reports.values()),
        }
    )
