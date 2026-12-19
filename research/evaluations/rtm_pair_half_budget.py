"""R831. Triage eight simultaneous scopes with a four-receipt budget."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_replication_audit as audit
import torch

study = audit.study
fit, b, ROOT = study.fit, study.b, audit.ROOT


def schedules():
    rng = np.random.default_rng(83101)
    assignments = {}
    for v in audit.rep.families:
        start = np.stack([rng.permutation(np.arange(8) % 4) for _ in range(4)])
        assignments[v] = (start[:, None, :] + np.arange(4)[None, :, None]) % 4
    return assignments


def allocate(scores, assignment):
    assert scores.shape == (32, 4) and np.isfinite(scores).all()
    groups = np.arange(32).reshape(4, 1, 8)
    x = scores[groups, assignment]
    threshold = np.sort(x, axis=-1)[..., 4, None]
    tie = np.isclose(x, threshold, rtol=0, atol=1e-12)
    above = (x > threshold) & ~tie
    weights = above + tie * (4 - above.sum(-1, keepdims=True)) / tie.sum(-1, keepdims=True)
    np.testing.assert_allclose(weights.sum(-1), 4)
    assert weights.min() >= 0 and weights.max() <= 1
    result = np.full_like(scores, np.nan, dtype=float)
    result[groups, assignment] = weights
    assert np.isfinite(result).all()
    return result


def features(raw, hidden):
    result = {"linear": raw, "quadratic": fit.lm.quadratic(raw)}
    for name, states in hidden.items():
        for k, v in states.items():
            result[f"{name}/{k}"] = fit.lm.quadratic(v)
    return result


def prepare():
    data = study.check.tasks()
    targets = np.concatenate([(t["losses"]["none"] - t["losses"]["value"]).mean(-1) for t in data.values()])
    parts = [features(t["raw"], t["hidden"]) for t in data.values()]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, targets[..., None]


def policy(training, rows, models, assignment):
    train, targets = training
    x = np.asarray([row[1] for row in rows]).reshape(2, 32, 4, 16)
    states = {name: fit.states(proof, x.shape) for name, proof in models.items()}
    assert all(proof["input"] == study.digest(rows) for proof in models.values())
    held = features(x, states)
    scores = {k: fit.utility.internal.ridge(train[k], targets, v)[..., 0].mean(0) for k, v in held.items()}
    base, off, on, actions = study.veto.candidates(x[0, :, :, None, :])
    _, _, w = fit.utility.internal.decode(x[0])
    q = np.stack([w[..., 0] + w[..., 2], w[..., 0] + w[..., 1]], -1)
    r = np.stack([w[..., 1] + w[..., 3], w[..., 2] + w[..., 3]], -1)
    selected = actions["value"]
    gain = q * r * (off[:, :, 0] - on[:, :, 0]) ** 2
    np.testing.assert_allclose((gain * selected).sum(-1), gain.max(-1), atol=1e-13, rtol=0)
    scores["value"] = (gain * selected).sum(-1)
    scores["uncertainty"] = (q * r * selected).sum(-1)
    scores["uniform"] = np.zeros_like(scores["value"])
    decisions = {k: allocate(v, assignment) for k, v in scores.items()}
    return decisions, selected, base[:, :, 0]


def decide(training, version, sealed):
    weights, selected, base = policy(training, sealed["rows"], sealed["models"], schedules()[version])
    for actions in sealed["actions"].values():
        np.testing.assert_array_equal(selected, actions["value"])
    np.testing.assert_allclose(base, np.asarray(sealed["predictions"]["none"])[:, :, 0], rtol=0, atol=1e-12)
    return weights, selected


def losses(v, arc, weights, selected):
    with audit.rep.activate(v):
        y = study.run.outcomes(arc)[:, None, :8]
    sealed = arc["sealed"]
    p = sealed["predictions"]
    none = (np.asarray(p["none"]) - y) ** 2
    full = study.check.mix((np.asarray(p["checked"]) - y[..., None]) ** 2, selected)
    scores = {k: none + w[..., None] * (full - none) for k, w in weights.items()}
    np.testing.assert_allclose(scores["uniform"], (full + none) / 2)
    return scores | {"none": none, "all": full}, np.array(sealed["data"]["novel"], bool)


def summarize(results):
    stats = {
        k: {
            "early": float(np.mean([s[k].mean() for s, n in results])),
            "novel": float(np.mean([s[k][n].mean() for s, n in results])),
        }
        for k in results[0][0]
    }
    comparisons = {}
    for arm in ("value", *(f"{name}/aligned" for name in fit.lm.infer.MODELS)):
        direct = arm == "value"
        comparison = "uniform" if direct else "value"
        controls = ["uniform", "uncertainty"]
        if not direct:
            controls += ["value", "linear", "quadratic", arm.replace("aligned", "random")]
        blocks = np.stack([(s[comparison] - s[arm]).reshape(4, 8, 4, 8).mean((1, 2, 3)) for s, n in results])
        bounds = audit.bootstrap(blocks)
        gain = {k: stats[k]["early"] - stats[arm]["early"] for k in controls}
        assert abs(blocks.mean() - gain[comparison]) < 1e-12
        novel = stats[comparison]["novel"] - stats[arm]["novel"]
        comparisons[arm] = {
            "gain": gain,
            "reference": comparison,
            "bounds": bounds,
            "byFamily": blocks.mean(1).tolist(),
            "novel": novel,
            "pass": min(gain.values()) >= 0.0005 and bounds[0] > 0 and novel >= 0,
        }
    return {"brier": stats, "comparisons": comparisons}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blind", type=Path)
    p.add_argument("--commit", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    training = prepare()
    if args.commit:
        digests = {}
        for v in audit.rep.families:
            rows = b.fresh.read(args.commit / f"r{v}.json.gz")["rows"]
            proofs = {name: b.fresh.read(args.commit / f"r{v}-{name}.json.gz") for name in fit.lm.infer.MODELS}
            assert all(p["model"] == name for name, p in proofs.items())
            w, selected, _ = policy(training, rows, proofs, schedules()[v])
            digests[str(v)] = {
                "inputs": study.digest(rows),
                "selection": study.digest(selected.tolist()),
                "priority": study.digest({k: a.tolist() for k, a in w.items()}),
            }
        b.decoder.print_report({"run": 831, "code": b.decoder.sha256_file(Path(__file__)), "digests": digests})
        return
    results = []
    decisions = {}
    for v in audit.rep.families:
        if args.blind:
            path = args.blind / f"{v}-sealed.json.gz"
            if not path.exists():
                continue
        else:
            path = ROOT / f"rtm-autoresearch-{v}-probe-evidence.json.gz"
        arc = b.fresh.read(path)
        assert arc["seal"] == study.digest(arc["sealed"]) and arc["sealed"]["runs"] == [v]
        w, selected = decide(training, v, arc["sealed"])
        decisions[str(v)] = {"source": arc["seal"], "weights": {k: val.tolist() for k, val in w.items()}}
        if args.blind:
            assert "outcomes" not in arc
            print(v, study.digest(decisions[str(v)]))
        else:
            ref = json.loads((ROOT / f"rtm-autoresearch-{v}-forecast-commitment.json").read_bytes())
            assert arc["seal"] == ref["commitment"]
            early = json.loads((ROOT / "rtm-autoresearch-831-priority-commitment.json").read_bytes())
            assert early["code"] == b.decoder.sha256_file(Path(__file__))
            lock = early["digests"][str(v)]
            assert lock["inputs"] == ref["inputs"] and lock["selection"] == study.digest(selected.tolist())
            assert lock["priority"] == study.digest(decisions[str(v)]["weights"])
            results.append(losses(v, arc, w, selected))
    if not args.blind:
        b.decoder.print_report(
            {"run": 831, "newTargets": 0, "assignments": 83101, "decisions": decisions} | summarize(results)
        )


if __name__ == "__main__":
    main()
