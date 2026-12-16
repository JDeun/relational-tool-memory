"""R820–821. Seal all order-averaged forecasts before issuing signed targets."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import rtm_pair_capacity as fit
import rtm_pair_prospective as pilot
import torch

study, b, trial, digest = pilot.study, pilot.b, pilot.trial, pilot.digest
ROOT = fit.ROOT


def sources():
    files = [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                pilot,
                pilot.task,
                pilot.pair,
                fit,
                fit.utility,
                fit.utility.internal,
                fit.lm,
                fit.lm.infer.projection,
            )
        ),
    ]
    return study.sources() | {f.name: b.decoder.sha256_file(f) for f in files}


def forecasts(rows, models):
    _, train, hidden, y = fit.training()
    raw = np.array([r[1] for r in rows]).reshape(2, 32, 4, 16, 16)
    assert sorted(models) == sorted(hidden)
    results = {}
    for name, proof in models.items():
        assert proof["model"] == name and proof["input"] == digest(rows)
        ref = b.fresh.read(ROOT / f"rtm-autoresearch-816-{name}.json.gz")
        assert all(proof[k] == ref[k] for k in ("bridge", "report", "public", "geometry", "calibration"))
        assert sum(v["cases"] for v in proof["ordinary"].values()) == 612
        states = fit.states(proof, raw.shape)
        predictions = fit.predict(train, raw, y, hidden[name], states)
        for k, v in predictions.items():
            assert v.shape == (2, 32, 4, 16) and np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
            if k in ("ignore", "compatibility", "dynamic"):
                np.testing.assert_allclose(v[0], v[1], rtol=0, atol=1e-12)
        results[name] = {k: v.tolist() for k, v in predictions.items()}
    a, c = results.values()
    for k in ("ignore", "compatibility", "dynamic", "constant", "linear", "quadratic"):
        np.testing.assert_array_equal(a[k], c[k])
    return results


def verify(arc, weights):
    sealed = arc["sealed"]
    assert arc["seal"] == digest(sealed) and sealed["runs"] == list(pilot.RUNS)
    assert sources() == sealed["sources"] and weights.digest == sealed["weights"]
    data = sealed["data"]
    again = study.collect(weights, data["groups"])
    assert again["attempts"] == data["attempts"] and again["novel"] == data["novel"]
    np.testing.assert_allclose(again["traces"], data["traces"], rtol=0, atol=1e-10)
    raw = pilot.build(weights, data["groups"])
    rows = sealed["rows"]
    assert all(ctx == 0 and value == 0.5 for ctx, _, value in rows)
    np.testing.assert_allclose(raw.reshape(-1, 16), [r[1] for r in rows], atol=1e-10, rtol=0)
    predictions = forecasts(rows, sealed["models"])
    assert predictions.keys() == sealed["predictions"].keys()
    for name, arms in predictions.items():
        old = sealed["predictions"][name]
        assert arms.keys() == old.keys()
        for key, val in arms.items():
            np.testing.assert_allclose(val, old[key], rtol=0, atol=1e-8)


def outcomes(arc):
    data = arc["sealed"]["data"]
    labels, ids = [], []
    assert len(arc["outcomes"]) == 32
    for v in study.RUNS:
        trial.select_fixture(v)
        for s in data["groups"][str(v)]:
            meta = s["meta"]
            packets = arc["outcomes"][meta["name"]]
            ids.extend(p["receipt"]["attempt"] for p in packets)
            labels.append(
                [
                    trial.verified_outcome(meta, row, p, arc["seal"], s["split"])
                    for row, p in zip(s["rows"], packets, strict=True)
                ]
            )
    assert len(ids) == len(set(ids)) == 2048 and digest(ids) == data["attempts"]
    return np.asarray(labels)


def interval(pred, y, control, arm):
    def loss(k):
        return (pred[k][:, :, :8] - y[:, :, :8]) ** 2

    blocks = (loss(control) - loss(arm)).reshape(4, 8, 4, 8).mean((1, 2, 3))
    samples = blocks[np.asarray(list(product(range(4), repeat=4)))].mean(-1)
    return {
        "blocks": blocks.tolist(),
        "gain": float(blocks.mean()),
        "bounds": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def evaluate(arc):
    labels = outcomes(arc)
    y = labels[:, None, :16]
    novel = np.array(arc["sealed"]["data"]["novel"], bool)
    reports = {}
    direct = None
    for name, arms in arc["sealed"]["predictions"].items():
        pred = {k: np.asarray(v).mean(0) for k, v in arms.items()}
        delta = {k: float(np.abs(np.asarray(v[0]) - v[1]).mean()) for k, v in arms.items()}
        report = fit.score(pred, y, novel)
        clean = all(v["maxLogitDelta"] == 0 for v in arc["sealed"]["models"][name]["ordinary"].values())
        ci = interval(pred, y, "quadratic", "aligned")
        assert abs(ci["gain"] - report["gain"]["quadratic"]) < 1e-12
        reports[name] = report | {
            "orderMAE": delta,
            "ordinaryPreserved": clean,
            "interval": ci,
            "advance": clean and report["advance"] and ci["bounds"][0] > 0,
        }
        scores = report["scores"]
        gain = {
            k: scores[k]["early"] - scores["quadratic"]["early"]
            for k in ("compatibility", "ignore", "constant", "linear")
        }
        guards = {k: scores["compatibility"][k] - scores["quadratic"][k] for k in ("novel", "wrong", "sixteen")}
        ci = interval(pred, y, "compatibility", "quadratic")
        assert abs(ci["gain"] - gain["compatibility"]) < 1e-12
        current = {
            "gain": gain,
            "guards": guards,
            "interval": ci,
            "advance": min(gain.values()) >= 0.001 and min(guards.values()) >= 0 and ci["bounds"][0] > 0,
        }
        assert direct is None or direct == current
        direct = current
    return {
        "runs": list(pilot.RUNS),
        "seal": arc["seal"],
        "targets": int(labels.size),
        "early": 256,
        "scored": 512,
        "direct": direct,
        "models": reports,
        "internalPass": all(v["advance"] for v in reports.values()),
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
            "runs": list(pilot.RUNS),
            "weights": weights.digest,
            "sources": sources(),
            "data": data,
            "models": models,
            "rows": rows,
            "predictions": forecasts(rows, models),
        }
        arc = {"seal": digest(sealed), "sealed": sealed}
        verify(arc, weights)
        b.fresh.write(args.output, arc)
        b.decoder.print_report(
            {
                "runs": list(pilot.RUNS),
                "commitment": arc["seal"],
                "attempts": data["attempts"],
                "predictions": digest(sealed["predictions"]),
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
    with pilot.fresh_domains():
        main()
