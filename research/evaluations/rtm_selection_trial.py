"""Independent precommitted Qwen test of marginalizing irrelevant profiles."""

import argparse
from pathlib import Path

import numpy as np
import rtm_selected_relation as selected
import torch

from rtm_model.revision_evidence import digest

regime, b, joint = selected.regime, selected.b, selected.joint
trial = regime.trial
RUNS = (772, 773)
NAME = "qwen-2b"


def derive(groups, weights, capture=False):
    tests = []
    for run in RUNS:
        trial.select_fixture(run)
        if capture:
            scopes = b.one.collect_scopes(weights, survey_only=True)
            with trial.witnesses() as calls:
                logs = list(regime.streams(weights, scopes, calls))
            groups[str(run)] = scopes
        else:
            logs = list(regime.streams(weights, groups[str(run)], None))
        for j, (pair, context, ledger, novel) in enumerate(logs):
            swap = int(digest([run, j % 8, "swap"]), 16) % 2 == j // 8
            forecasts, before = pair[int(swap)]
            for i, reply in ledger.items():
                p, a, c = before[i]
                mass = torch.lerp(c, a, p)
                direct = float(joint.delayed.conditional(mass)[reply])
                assert abs(direct - forecasts[i, 2]) < 1e-10
                tests.append(
                    {
                        "row": [context[i], mass.tolist(), 0.5],
                        "index": [run, j, i],
                        "reply": reply,
                        "direct": direct,
                        "novel": novel,
                        "swapped": swap,
                    }
                )
    assert len(tests) == 256 and sum(s["swapped"] for s in tests) == 128
    return tests


def queries(tests):
    rows = [t["row"] for t in tests]
    raw = torch.tensor([row[1] for row in rows], dtype=torch.float64)
    masked = joint.cells(raw).repeat(1, 4) / 4
    assert torch.equal(joint.cells(masked), joint.cells(raw))
    return rows + [[ctx, m, 0.5] for (ctx, _, _), m in zip(rows, masked.tolist(), strict=True)]


def prepare(weights, data, inputs):
    groups = {}
    tests = derive(groups, weights, True)
    b.fresh.write(data, {"groups": groups, "tests": tests})
    b.fresh.write(inputs, {"rows": queries(tests)})


def forecasts(tests, proof):
    past, past_queries = selected.data()
    sealed = past["sealed"]
    train = sealed["training"] + sealed["data"]["tests"]
    rows = [s["row"] for s in train + tests]
    ctx = torch.tensor([row[0] for row in rows])
    raw = torch.tensor([row[1] for row in rows], dtype=torch.float64)
    targets = torch.stack([joint.delayed.conditional(m) for m in raw[:768]])
    reply = torch.tensor([t["reply"] for t in tests])
    results = {
        "direct": [t["direct"] for t in tests],
        "four": selected.predict(joint.cells(raw), ctx, targets, reply, 768).tolist(),
    }
    sources = [
        b.fresh.read(joint.ROOT / f"rtm-autoresearch-751-{NAME}.json.gz"),
        sealed["proofs"][NAME],
        b.fresh.read(joint.ROOT / f"rtm-autoresearch-768-{NAME}.json.gz"),
        proof,
    ]
    expected = [rows[:512], rows[512:768], past_queries, queries(tests)]
    features = []
    for p, inputs in zip(sources, expected, strict=True):
        assert p["model"] == NAME and p["bridge"] == b.fresh.BRIDGES[674][NAME][1]
        assert all(p[k] == proof[k] for k in ("calibration", "geometry", "public", "report"))
        assert p["input"] == digest(inputs)
        contexts = torch.tensor([row[0] for row in inputs])
        base = torch.tensor(p["anchors"], dtype=torch.float64)[contexts, 16:]
        features.append(torch.tensor(p["aligned"], dtype=torch.float64) - base)
    old, new, masked, future = features
    combined = torch.cat([masked, future[256:]])
    results["full"] = selected.predict(torch.cat([old, new, future[:256]]), ctx, targets, reply, 768).tolist()
    results["selected"] = selected.predict(combined, ctx, targets, reply, 768).tolist()
    combined[768:] = 0
    results["off"] = selected.predict(combined, ctx, targets, reply, 768).tolist()
    return results


def verify(weights, sealed):
    assert sealed["weights"] == weights.digest
    data = sealed["data"]
    reconstructed = derive(data["groups"], weights)
    for old, new in zip(data["tests"], reconstructed, strict=True):
        assert old | {"row": new["row"], "direct": new["direct"]} == new
        assert old["row"][0] == new["row"][0] and old["row"][2] == 0.5
        assert abs(old["direct"] - new["direct"]) < 1e-10
        np.testing.assert_allclose(old["row"][1], new["row"][1], rtol=0, atol=1e-10)
    values = forecasts(data["tests"], sealed["proof"])
    assert set(values) == set(sealed["forecasts"])
    for name, p in values.items():
        np.testing.assert_allclose(p, sealed["forecasts"][name], rtol=0, atol=1e-10)


def outcomes(sealed, seal):
    data = sealed["data"]
    packets = []
    for run in RUNS:
        trial.select_fixture(run)
        with trial.witnesses(seal) as calls:
            for s in data["tests"]:
                r, j, i = s["index"]
                if r == run:
                    scope = data["groups"][str(run)][j]
                    meta = scope["meta"]
                    packets.append(trial.signed_outcome(calls[meta["source"]], meta, scope["rows"][i]))
    assert len(packets) == 256
    return packets


def score(archive):
    sealed, seal = archive["sealed"], archive["seal"]
    data = sealed["data"]
    y = []
    for s, packet in zip(data["tests"], archive["outcomes"], strict=True):
        r, j, i = s["index"]
        trial.select_fixture(r)
        scope = data["groups"][str(r)][j]
        y.append(trial.verified_outcome(scope["meta"], scope["rows"][i], packet, seal, scope["split"]))
    assert len({p["receipt"]["attempt"] for p in archive["outcomes"]}) == 256
    forecasts = {key: np.array(v) for key, v in sealed["forecasts"].items()}
    novel = np.array([s["novel"] for s in data["tests"]])
    losses = {k: (v - y) ** 2 for k, v in forecasts.items()}
    mse = {k: float(((v - forecasts["direct"]) ** 2).mean()) for k, v in forecasts.items()}
    scores = {
        k: joint.delayed.compare(loss - losses["selected"], novel) for k, loss in losses.items() if k != "selected"
    }
    ordinary = sealed["proof"]["ordinary"].values()
    clean = sum(v["cases"] for v in ordinary) == 612 and all(v["maxLogitDelta"] == 0 for v in ordinary)
    return {
        "runs": list(RUNS),
        "seal": seal,
        "scopes": 32,
        "cases": 256,
        "model": NAME,
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "mse": mse,
        "comparisons": scores,
        "ordinaryPreserved": clean,
        "selectionPass": clean and mse["selected"] <= 0.9 * mse["full"] and scores["full"]["pass"],
        "internalPass": clean and all(scores[k]["pass"] for k in ("four", "off", "direct")),
        "releaseEligible": False,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prepare", "seal", "outcomes", "audit"))
    for key in ("data", "queries", "proof", "output"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--published")
    args = p.parse_args()
    torch.set_num_threads(1)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    if args.mode == "prepare":
        prepare(weights, args.output, args.queries)
        return
    content = b.fresh.read(args.data)
    if args.mode == "seal":
        proof = b.fresh.read(args.proof)
        values = forecasts(content["tests"], proof)
        sealed = {
            "weights": weights.digest,
            "data": content,
            "proof": proof,
            "forecasts": values,
            "source": b.decoder.sha256_file(Path(__file__)),
            "fixture": b.decoder.sha256_file(Path(trial.__file__)),
        }
        verify(weights, sealed)
        seal = digest(sealed)
        b.fresh.write(args.output, {"sealed": sealed, "seal": seal})
        b.decoder.print_report(
            {
                "commitment": seal,
                "forecasts": digest(values),
                "archive": b.decoder.sha256_file(args.output),
                "runs": list(RUNS),
                "cases": 256,
            }
        )
    else:
        assert digest(content["sealed"]) == content["seal"]
        verify(weights, content["sealed"])
        if args.mode == "outcomes":
            assert content["seal"] == args.published
            packets = outcomes(content["sealed"], content["seal"])
            b.fresh.write(args.output, content | {"outcomes": packets})
        else:
            b.decoder.print_report(score(content))


if __name__ == "__main__":
    main()
