"""R825–826. Precommit which historical receipt to consult and both potential forecasts."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import rtm_pair_probe as probe
import rtm_pair_receipt as check
import torch

fit, run, veto, b = check.fit, check.run, check.veto, check.b
study, digest = probe.study, probe.digest


def sources():
    paths = [Path(__file__), Path(probe.__file__), Path(check.__file__), Path(veto.__file__)]
    return run.sources() | {p.name: b.decoder.sha256_file(p) for p in paths}


def signed_choice(train, y, x):
    delta = fit.utility.internal.ridge(train, y[..., None], x)[..., 0]
    diff = (delta[0] - delta[1]) / 2
    return veto.choose(np.stack([diff, np.zeros_like(diff)], -1))


def allocate(training, raw, models, rows):
    examples = list(training.values())
    diff = np.concatenate([(d["errors"][..., 1] - d["errors"][..., 0]).mean(-1) for d in examples])
    x = raw[:, :, :, 0, :]
    assert rows == probe.rows(raw) and sorted(models) == sorted(fit.lm.infer.MODELS)
    common = {}
    result = {}
    for name, proof in models.items():
        assert proof["input"] == digest(rows) and name == proof["model"]
        ref = b.fresh.read(fit.ROOT / f"rtm-autoresearch-816-{name}.json.gz")
        assert all(proof[k] == ref[k] for k in ("bridge", "report", "public", "geometry", "calibration"))
        assert sum(v["cases"] for v in proof["ordinary"].values()) == 612
        held = fit.states(proof, x.shape)

        def features(data, hidden):
            return {
                "linear": data,
                "quadratic": fit.lm.quadratic(data),
                "internalLinear": hidden["aligned"],
                "internal": fit.lm.quadratic(hidden["aligned"]),
                "random": fit.lm.quadratic(hidden["random"]),
            }

        train = [features(d["raw"], d["hidden"][name]) for d in examples]
        arms = {}
        for k, v in features(x, held).items():
            design = np.concatenate([d[k] for d in train])
            arms[k] = signed_choice(design, diff, v)
            if k == "internal":
                arms["off"] = signed_choice(design, diff, np.zeros_like(v))
                np.testing.assert_array_equal(arms["off"], np.full_like(arms["off"], 0.5))
        for k in ("linear", "quadratic"):
            if k in common:
                np.testing.assert_array_equal(common[k], arms[k])
            common[k] = arms[k]
        result[name] = arms
    return result


def forecasts(weights, data, rows, models):
    calculated = probe.pilot.build(weights, data["groups"])
    np.testing.assert_allclose([r[1] for r in rows], [r[1] for r in probe.rows(calculated)], atol=1e-10, rtol=0)
    calculated[:, :, :, 0, :] = np.array([r[1] for r in rows]).reshape(2, 32, 4, 16)
    base, off, on, direct = veto.candidates(calculated[0, :, :, :8])
    training = check.tasks()
    actions = allocate(training, calculated, models, rows)
    for arms in actions.values():
        arms.update(direct)
    # Only now enumerate the two signed potential observations for offline evaluation.
    flags = check.receipts(probe, {"data": data})
    truth = flags[..., 0].astype(int) + 2 * flags[..., 1]
    np.testing.assert_array_equal(truth, np.broadcast_to(fit.pair.TRUTH, truth.shape))
    pred = np.where(flags[:, :, None, :], on, off)
    p, _, _ = fit.utility.internal.decode(calculated[0, :, :, :8])
    both = np.take_along_axis(p, truth[:, :, None, None], axis=-1)[..., 0]
    return {
        "training": {k: d["seal"] for k, d in training.items()},
        "actions": {k: {a: w.tolist() for a, w in arms.items()} for k, arms in actions.items()},
        "flags": flags.tolist(),
        "predictions": {"none": base.tolist(), "both": both.tolist(), "checked": pred.tolist()},
    }


def verify(arc, weights):
    s = arc["sealed"]
    assert s["weights"] == weights.digest and digest(s) == arc["seal"] and s["runs"] == list(probe.RUNS)
    assert sources() == s["sources"]
    data = s["data"]
    rep = study.collect(weights, data["groups"])
    assert rep["attempts"] == data["attempts"] and rep["novel"] == data["novel"]
    np.testing.assert_allclose(rep["traces"], data["traces"], rtol=0, atol=1e-10)
    replay = forecasts(weights, data, s["rows"], s["models"])
    for k in ("actions", "training", "flags"):
        assert replay[k] == s[k]
    for k, v in replay["predictions"].items():
        np.testing.assert_allclose(s["predictions"][k], v, rtol=0, atol=1e-10)


def summary(t, losses, k, control):
    result = check.compare(t, losses, k)
    blocks = (losses[control] - losses[k]).reshape(4, 8, 4, 8).mean((1, 2, 3))
    assert abs(blocks.mean() - result["gains"][control]) < 1e-12
    samples = blocks[np.array(list(product(range(4), repeat=4)))].mean(-1)
    bounds = np.quantile(samples, [0.025, 0.975]).tolist()
    return result | {"blocks": blocks.tolist(), "bounds": bounds, "advance": result["pass"] and bounds[0] > 0}


def evaluate(arc):
    s = arc["sealed"]
    y = run.outcomes(arc)[:, None, :8]
    t = {"novel": np.array(s["data"]["novel"], bool)}
    p = s["predictions"]
    errors = (np.asarray(p["checked"]) - y[..., None]) ** 2
    direct = None
    models = {}
    for name, actions in s["actions"].items():
        losses = {k: check.mix(errors, np.asarray(w)) for k, w in actions.items()}
        losses.update({k: (np.asarray(p[k]) - y) ** 2 for k in ("none", "both")})
        row = summary(
            t,
            {k: losses[k] for k in ("uniform", "wrong", "uncertainty", "veto", "value", "none", "both")},
            "value",
            "uniform",
        )
        assert direct is None or row == direct
        direct = row
        clean = all(v["maxLogitDelta"] == 0 for v in s["models"][name]["ordinary"].values())
        report = summary(t, losses, "internal", "value")
        models[name] = report | {"ordinaryPreserved": clean, "advance": report["advance"] and clean}
    return {
        "runs": s["runs"],
        "seal": arc["seal"],
        "targets": 2048,
        "primaryTargets": 256,
        "direct": direct,
        "models": models,
        "internalPass": all(v["advance"] for v in models.values()),
        "releaseEligible": False,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("seal", "outcomes", "audit"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--models", type=Path, nargs=2)
    p.add_argument("--published")
    args = p.parse_args()
    torch.set_num_threads(1)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    if args.mode == "seal":
        data = b.fresh.read(args.data)
        models = {r["model"]: r for r in map(b.fresh.read, args.models)}
        rows = b.fresh.read(args.inputs)["rows"]
        sealed = {
            "runs": list(probe.RUNS),
            "weights": weights.digest,
            "sources": sources(),
            "data": data,
            "models": models,
            "rows": rows,
            **forecasts(weights, data, rows, models),
        }
        arc = {"seal": digest(sealed), "sealed": sealed}
        verify(arc, weights)
        b.fresh.write(args.output, arc)
        b.decoder.print_report(
            {
                "runs": list(probe.RUNS),
                "commitment": arc["seal"],
                "attempts": data["attempts"],
                "predictions": digest(sealed["predictions"]),
                "actions": digest(sealed["actions"]),
                "inputs": digest(rows),
                "sources": sealed["sources"],
                "archive": b.decoder.sha256_file(args.output),
            }
        )
        return
    arc = b.fresh.read(args.data)
    verify(arc, weights)
    if args.mode == "outcomes":
        assert args.published == arc["seal"] and "outcomes" not in arc
        packets = b.decoder.excursion.outcomes(arc["sealed"], arc["seal"], study.RUNS)
        b.fresh.write(args.output, arc | {"outcomes": packets})
    else:
        b.decoder.print_report(evaluate(arc))


if __name__ == "__main__":
    with probe.fresh_domains():
        main()
