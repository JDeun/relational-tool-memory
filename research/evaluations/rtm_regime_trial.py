"""R756–757. New chronological retrieval paths with response-blind internal memory inputs."""

import argparse
from pathlib import Path

import numpy as np
import rtm_delayed_confirmation as delayed
import rtm_population_mixture as population
import torch

from rtm_model.revision_evidence import digest

b, trial, ret = delayed.b, delayed.trial, delayed.ret
pop = population.switch.pop
RUNS = (756, 757)
MODELS = ("qwen-2b", "olmo-1b")


def assignments():
    order = np.random.default_rng(75601).permutation(32)
    changed = np.arange(32) >= 16
    u = np.random.default_rng(75602).random(32)
    masks = {
        "fall": changed,
        "rise": ~changed,
        "original": np.zeros(32, bool),
        "swapped": np.ones(32, bool),
        "partialFall": u < np.where(changed, 0.9, 0.1),
        "partialRise": u < np.where(changed, 0.1, 0.9),
        "mixed": u < 0.5,
    }
    return order, masks


def trace(first, prior, rows, ledger):
    states = [ret.rel.learn.FIXED(start, prior) for start in (first, prior)]
    chance = first.new_tensor([0.5, 0.5])
    result = []
    before = {}
    for i, (obs, base, point, witness) in enumerate(rows):
        observed = torch.stack([m.observe(obs, base) for m in states])
        if i in ledger:
            likelihood = torch.stack([m.shared.sum() + m.fault.sum() for m in states])
            w = chance * likelihood
            before[i] = (
                float(w[0] / w.sum()),
                delayed.normalize(observed[0], point),
                delayed.normalize(observed[1], point),
            )
        values = [float(m.finish(point, witness, ledger.get(i))[0][1::2].sum()) for m in states]
        chance *= torch.stack([m.normalizer for m in states])
        chance /= chance.sum()
        result.append([*values, float(chance[0] * values[0] + chance[1] * values[1]), float(chance[0])])
    return np.array(result), before


def streams(weights, scopes, calls):
    priors = {}
    for (split, g), scope in zip(((s, g) for s in trial.SPLITS for g in range(8)), scopes, strict=True):
        assert (scope["split"], scope["group"]) == (split, g)
        assert scope["meta"] == b.one.active.manifest(weights, split, g)
        priors[split, g] = ret.histories(weights, scope, calls)
    for scope in scopes:
        meta, split, g = scope["meta"], scope["split"], scope["group"]
        source, inputs, _ = ret.rel.checks.causes.primary(
            weights, scope, calls[meta["source"]] if calls else None, blind=True
        )
        assert set(source.visible) == {i for i, row in enumerate(scope["rows"]) if "current" in row["query"]}
        ledger = {i: ret.rel.checks.read(source, i, "degraded") for i in ret.rel.schedule(inputs)}
        assert set(ledger) == {i for i, row in enumerate(scope["rows"]) if "degraded" in row}
        assert len(source.visible) == 32 and len(ledger) == 8
        panel = [
            trace(first, weights.prior, inputs[2], ledger)
            for first in (priors[split, g][0], priors[split, (g + 5) % 8][1])
        ]
        context = [2 * route + target % 2 for _, route, target, _ in source.surveys]
        yield panel, context, ledger, trial.experiment.PANELS[g].startswith("novel/")


def derive(weights, groups, collect=False):
    logs = []
    for run in RUNS:
        trial.select_fixture(run)
        if collect:
            scopes = b.one.collect_scopes(weights, survey_only=True)
            with trial.witnesses() as calls:
                logs.extend(streams(weights, scopes, calls))
            groups[str(run)] = scopes
        else:
            logs.extend(streams(weights, groups[str(run)], None))
    assert len(logs) == 32
    order, masks = assignments()
    records = np.asarray([[a[0] for a in log[0]] for log in logs])
    forecasts = {}
    test = []
    for name, swapped in masks.items():
        panel = records[order, swapped.astype(int)]
        last = panel[:, -1, 3][None]
        starts = {
            "candidate": population.mixture(last)[0],
            "constant": pop.starting_trust(last)[0],
            "half": 0.5,
            "reset": population.switch.shift.reset(last)[0],
        }
        forecasts[name] = {key: pop.estimate(panel, init).tolist() for key, init in starts.items()}
        if name != "fall":
            continue
        for j, block in enumerate(order):
            pair, context, ledger, novel = logs[block]
            before = pair[int(swapped[j])][1]
            start = starts["candidate"][j]
            for i, reply in ledger.items():
                chance, a, c = before[i]
                w = start * chance / (start * chance + (1 - start) * (1 - chance))
                memory = torch.lerp(c, a, float(w))
                y = float(delayed.conditional(memory)[reply])
                assert abs(y - forecasts[name]["candidate"][j][i]) < 1e-10
                test.append(
                    {
                        "row": [context[i], memory.tolist(), 0.5],
                        "reply": reply,
                        "novel": novel,
                        "index": [int(block), i],
                        "direct": y,
                    }
                )
    assert len(test) == 256 and len({tuple(t["index"]) for t in test}) == 256
    test.sort(key=lambda x: x["index"])
    return {"groups": groups, "tests": test, "forecasts": forecasts}


def prepare(weights, output, queries):
    data = derive(weights, {}, True)
    b.fresh.write(output, data)
    b.fresh.write(queries, {"rows": [item["row"] for item in data["tests"]]})


def readout(training, proofs, test):
    train_rows = [s["row"] for s in training]
    rows = [s["row"] for s in test]
    target = torch.tensor([s["targets"] for s in training], dtype=torch.float64)
    assert target.shape == (512, 2) and len(rows) == 256
    ctx = torch.tensor([row[0] for row in train_rows + rows])
    reply = torch.tensor([s["reply"] for s in test])

    def fit(x, off=False):
        result = torch.full((256,), torch.nan, dtype=torch.float64)
        for k in range(4):
            a = ctx[:512] == k
            for y in range(2):
                c = (ctx[512:] == k) & (reply == y)
                center, scale, weights, bias = delayed.probe.fit(x[:512][a], target[a, y], "linear", 0.01)
                features = x[512:][c]
                if off:
                    features = torch.zeros_like(features)
                result[c] = (bias + ((features - center) / scale) @ weights).clamp(0, 1)
        assert torch.isfinite(result).all()
        return result.tolist()

    raw = torch.tensor([m for _, m, _ in train_rows + rows], dtype=torch.float64)
    predictions = {"direct": [s["direct"] for s in test], "raw": fit(raw), "before": raw[512:, 1::2].sum(1).tolist()}
    for name in MODELS:
        ref = b.fresh.read(Path(f"research/results/rtm-autoresearch-751-{name}.json.gz"))
        proof = proofs[name]
        assert ref["model"] == proof["model"] == name
        assert proof["bridge"] == ref["bridge"] == b.fresh.BRIDGES[674][name][1]
        assert ref["input"] == digest(train_rows) and proof["input"] == digest(rows)
        assert proof["calibration"] == ref["calibration"]
        for key in ("report", "public", "geometry"):
            assert proof[key] == ref[key]
        for j, arm in enumerate(("random", "aligned")):
            features = []
            for p, context in ((ref, ctx[:512]), (proof, ctx[512:])):
                base = torch.tensor(p["anchors"], dtype=torch.float64)[context, 16 * j : 16 * j + 16]
                features.append(torch.tensor(p[arm], dtype=torch.float64) - base)
            x = torch.cat(features)
            predictions[name + "/" + arm] = fit(x)
            if j:
                predictions[name + "/off"] = fit(x, True)
    return predictions


def verify(sealed, weights):
    assert sealed["weights"] == weights.digest
    data = sealed["data"]
    again = derive(weights, data["groups"])
    for key, arms in again["forecasts"].items():
        for arm, value in arms.items():
            np.testing.assert_allclose(value, data["forecasts"][key][arm], rtol=0, atol=1e-10)
    for a, c in zip(again["tests"], data["tests"], strict=True):
        assert a["index"] == c["index"] and a["reply"] == c["reply"] and a["novel"] == c["novel"]
        assert a["row"][0] == c["row"][0] and a["row"][2] == c["row"][2]
        np.testing.assert_allclose(a["row"][1], c["row"][1], rtol=0, atol=1e-10)
        assert abs(a["direct"] - c["direct"]) < 1e-10
    training = delayed.examples()
    for expected, stored in zip(training, sealed["training"], strict=True):
        assert expected["row"][0] == stored["row"][0]
        np.testing.assert_allclose(expected["row"][1], stored["row"][1], rtol=0, atol=1e-10)
        np.testing.assert_allclose(expected["targets"], stored["targets"], rtol=0, atol=1e-10)
    predictions = readout(sealed["training"], sealed["proofs"], data["tests"])
    assert predictions.keys() == sealed["predictions"].keys()
    for key, v in predictions.items():
        np.testing.assert_allclose(v, sealed["predictions"][key], atol=1e-10, rtol=0)


def policy(forecasts, labels):
    table = {}
    for key, values in forecasts.items():
        loss = {k: (np.asarray(v) - labels[assignments()[0]]) ** 2 for k, v in values.items()}
        full = {k: float(v.mean()) for k, v in loss.items()}
        item = {"brier": full}
        if key in ("original", "swapped", "mixed"):
            control = "half" if key == "mixed" else "constant"
            item["pass"] = full["candidate"] <= full[control] + 0.0005
        else:
            first = {k: float(v[16:24].mean()) for k, v in loss.items()}
            gain = first["constant"] - first["candidate"]
            item.update(firstEight=first, earlyGain=gain)
            item["pass"] = (
                gain > 0 if key.startswith("partial") else gain >= 0.002 and full["candidate"] <= full["half"]
            )
        table[key] = item
    assert set(table) == set(assignments()[1])
    return table


def audit(archive):
    sealed, seal = archive["sealed"], archive["seal"]
    data = sealed["data"]
    labels = []
    for run in RUNS:
        trial.select_fixture(run)
        for scope in data["groups"][str(run)]:
            meta = scope["meta"]
            packets = archive["outcomes"][meta["name"]]
            labels.append(
                [
                    trial.verified_outcome(meta, row, packet, seal, scope["split"])
                    for row, packet in zip(scope["rows"], packets, strict=True)
                ]
            )
    assert np.shape(labels) == (32, 64)
    test = data["tests"]
    observed = np.array([labels[j][i] for j, i in (s["index"] for s in test)])
    novel = np.array([s["novel"] for s in test])
    losses = {k: (np.asarray(v) - observed) ** 2 for k, v in sealed["predictions"].items()}
    models = {}
    for name in MODELS:
        ordinary = sealed["proofs"][name]["ordinary"].values()
        clean = sum(s["cases"] for s in ordinary) == 612 and all(s["maxLogitDelta"] == 0 for s in ordinary)
        refs = ("direct", "raw", name + "/off")
        comparisons = {
            k: delayed.compare(losses[k] - losses[name + "/aligned"], novel)
            for k in (*refs, "before", name + "/random")
        }
        models[name] = {
            "ordinaryPreserved": clean,
            "comparisons": comparisons,
            "internalPass": clean and all(comparisons[k]["pass"] for k in refs),
        }
    results = policy(data["forecasts"], np.asarray(labels))
    return {
        "runs": list(RUNS),
        "seal": seal,
        "cases": 2048,
        "internalCases": 256,
        "regimes": results,
        "policyPass": all(v["pass"] for v in results.values()),
        "internal": models,
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "releaseEligible": False,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("prepare", "seal", "outcomes", "audit"))
    for key in ("data", "output", "queries"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--proof", type=Path, nargs=2)
    p.add_argument("--published")
    args = p.parse_args()
    torch.set_num_threads(1)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    if args.phase == "prepare":
        prepare(weights, args.output, args.queries)
        return
    data = b.fresh.read(args.data)
    if args.phase == "seal":
        proofs = {f["model"]: f for f in map(b.fresh.read, args.proof)}
        training = [{k: s[k] for k in ("row", "targets")} for s in delayed.examples()]
        predictions = readout(training, proofs, data["tests"])
        sealed = {
            "data": data,
            "weights": weights.digest,
            "training": training,
            "proofs": proofs,
            "predictions": predictions,
            "source": b.decoder.sha256_file(Path(__file__)),
            "fixture": b.decoder.sha256_file(Path(trial.__file__)),
        }
        verify(sealed, weights)
        seal = digest(sealed)
        b.fresh.write(args.output, {"sealed": sealed, "seal": seal})
        b.decoder.print_report(
            {
                "runs": list(RUNS),
                "commitment": seal,
                "forecasts": digest([data["forecasts"], predictions]),
                "archive": b.decoder.sha256_file(args.output),
                "cases": 2048,
                "internalCases": 256,
            }
        )
    else:
        assert digest(data["sealed"]) == data["seal"]
        verify(data["sealed"], weights)
        if args.phase == "outcomes":
            assert data["seal"] == args.published
            outcomes = b.decoder.excursion.outcomes(data["sealed"], data["seal"], RUNS)
            b.fresh.write(args.output, data | {"outcomes": outcomes})
        else:
            b.decoder.print_report(audit(data))


if __name__ == "__main__":
    main()
