"""R795–796. Freeze policy forecasts before a fresh signed tool trial."""

import argparse
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import rtm_notice_tempered as method
import rtm_regime_trial as regime
import torch

from rtm_model.revision_evidence import digest

b, trial = regime.b, regime.trial
RUNS = (795, 796)


def collect(weights, groups, execute=False):
    traces, novel, ids = [], [], []
    for run in RUNS:
        trial.select_fixture(run)
        if execute:
            groups[str(run)] = b.one.collect_scopes(weights, survey_only=True)
        scopes = groups[str(run)]
        if execute:
            with trial.witnesses() as calls:
                logs = list(regime.streams(weights, scopes, calls))
        else:
            logs = list(regime.streams(weights, scopes, None))
        for (pair, _, ledger, unseen), s in zip(logs, scopes, strict=True):
            assert len(ledger) == 8 and len(s["rows"]) == 64
            traces.append([a[0].tolist() for a in pair])
            novel.append(unseen)
            ids.extend(row["query"]["attempt"] for row in s["rows"])
    assert len(ids) == len(set(ids)) == 2048
    return {"groups": groups, "traces": traces, "novel": novel, "attempts": digest(ids)}


def schedules():
    rng = np.random.default_rng(79501)
    order = np.stack([rng.permutation(32) for _ in range(512)])
    swap = rng.random(order.shape) < 0.5
    u = rng.random(order.shape)
    change = rng.integers(8, 25, (512, 1))
    order, swap, u, change = (np.vstack(p) for p in ((order, order), (swap, ~swap), (u, u), (change, change)))
    relative = np.arange(32) - change
    rates = {
        "high": 0.85,
        "random": 0.5,
        "low": 0.15,
        "drop": np.where(relative < 0, 0.85, 0.15),
        "recovery": np.where(relative < 0, 0.15, 0.85),
    }
    return order, swap, u, relative, rates


def forecasts(traces):
    order, swap, u, relative, rates = schedules()
    panel = np.asarray(traces)[order, swap.astype(int)]
    a, c, d, r = np.moveaxis(panel[:, :, :8], -1, 0)
    np.testing.assert_allclose(c + r * (a - c), d, atol=1e-10, rtol=0)
    final = panel[:, :, -1, 3]
    for name, rate in rates.items():
        match = (u < rate) ^ swap
        h = method.learn(np.where(match, final, 1 - final))
        predictions = {"ignore": d}
        for key, trust in {"fixed": 0.9, **h, "known": rate}.items():
            prior = np.where(match, trust, 1 - trust)
            predictions[key] = c + method.trial.cue.update(r, prior[..., None]) * (a - c)
        assert all(x.shape == (1024, 32, 8) and np.all((x >= 0) & (x <= 1)) for x in predictions.values())
        yield name, predictions, order, relative


def commitment(traces):
    # Commit every prediction in time order. Rounding only affects the portable digest.
    return {
        name: {k: sha256(np.rint(v * 1e9).astype("<i8").tobytes()).hexdigest() for k, v in preds.items()}
        for name, preds, *_ in forecasts(traces)
    }


def sources():
    return {
        Path(m.__file__).name: b.decoder.sha256_file(Path(m.__file__))
        for m in (
            sys.modules[__name__],
            trial,
            regime,
            method,
            method.switch,
            method.trial,
            method.trial.pop,
            method.trial.cue,
        )
    }


def verify(arc, weights):
    sealed = arc["sealed"]
    assert digest(sealed) == arc["seal"] and sealed["weights"] == weights.digest and sealed["sources"] == sources()
    data = sealed["data"]
    rebuilt = collect(weights, data["groups"])
    assert rebuilt["attempts"] == data["attempts"] and rebuilt["novel"] == data["novel"]
    np.testing.assert_allclose(rebuilt["traces"], data["traces"], atol=1e-10, rtol=0)
    assert sealed["predictions"] == commitment(data["traces"])


def measure(loss, mask, novel):
    brier = {k: float(v[mask].mean()) for k, v in loss.items()}
    delta = loss["ignore"] - loss["adaptive"]
    return {
        "brier": brier,
        "vsIgnore": float(delta[mask].mean()),
        "novel": float(delta[mask & novel].mean()),
        "vsCumulative": brier["stationary"] - brier["adaptive"],
        "vsSwitch": brier["switching"] - brier["adaptive"],
        "orderQuantiles": np.quantile(delta[mask].reshape(len(mask), -1).mean(1), [0.025, 0.5, 0.975]).tolist(),
    }


def audit(arc):
    data, seal = arc["sealed"]["data"], arc["seal"]
    labels = []
    ids = []
    assert len(arc["outcomes"]) == 32
    for run in RUNS:
        trial.select_fixture(run)
        for s in data["groups"][str(run)]:
            meta = s["meta"]
            packets = arc["outcomes"][meta["name"]]
            ids.extend(p["receipt"]["attempt"] for p in packets)
            labels.append(
                [
                    trial.verified_outcome(meta, row, p, seal, s["split"])
                    for row, p in zip(s["rows"], packets, strict=True)
                ]
            )
    assert len(set(ids)) == 2048 and digest(ids) == data["attempts"]
    results = {}
    for name, predictions, order, relative in forecasts(data["traces"]):
        target = np.asarray(labels)[order, :8]
        novel = np.asarray(data["novel"])[order]
        loss = {k: ((v - target) ** 2).mean(-1) for k, v in predictions.items()}
        row = measure(loss, np.ones_like(novel, dtype=bool), novel)
        if name in ("high", "low"):
            row["pass"] = row["vsIgnore"] >= 0.001 and row["novel"] >= 0
        elif name == "random":
            row["pass"] = row["vsIgnore"] >= -0.0005
        else:
            row["first"] = measure(loss, relative == 0, novel)
            after = measure(loss, (relative >= 0) & (relative < 8), novel)
            row["after"] = after
            row["pass"] = after["vsIgnore"] >= -0.001 and after["vsCumulative"] >= 0.002
        results[name] = row
    return {
        "runs": list(RUNS),
        "seal": seal,
        "targets": len(ids),
        "earlyTargets": 256,
        "scopes": 32,
        "inspections": 1024,
        "rechecks": 256,
        "simulatedNotices": True,
        "orders": 1024,
        "seed": 79501,
        "scenarios": results,
        "policyPass": all(r["pass"] for r in results.values()),
        "releaseEligible": False,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("seal", "outcomes", "audit"))
    p.add_argument("--data", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--published")
    args = p.parse_args()
    torch.set_num_threads(1)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    if args.mode == "seal":
        data = collect(weights, {}, True)
        sealed = {
            "weights": weights.digest,
            "sources": sources(),
            "data": data,
            "predictions": commitment(data["traces"]),
        }
        arc = {"seal": digest(sealed), "sealed": sealed}
        verify(arc, weights)
        b.fresh.write(args.output, arc)
        b.decoder.print_report(
            {
                "runs": list(RUNS),
                "commitment": arc["seal"],
                "predictions": sealed["predictions"],
                "archive": b.decoder.sha256_file(args.output),
                "attempts": data["attempts"],
            }
        )
        return
    arc = b.fresh.read(args.data)
    verify(arc, weights)
    if args.mode == "outcomes":
        assert arc["seal"] == args.published and "outcomes" not in arc
        outcomes = b.decoder.excursion.outcomes(arc["sealed"], arc["seal"], RUNS)
        b.fresh.write(args.output, arc | {"outcomes": outcomes})
    else:
        b.decoder.print_report(audit(arc))


if __name__ == "__main__":
    main()
