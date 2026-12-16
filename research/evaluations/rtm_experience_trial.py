"""Prequential trust comparison with signed non-target observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_active_internal_memory as plan
import rtm_cross_backbone_evaluation as cross
import rtm_early_revision_transfer as early
import rtm_experience_trust as trust
import rtm_fresh_backbone_trial as fresh
import rtm_one_pair_trial as one
import rtm_product_revision_prospective as trial
import rtm_revision_prior_shift as shift
import torch
from rtm_internal_readout import (
    load_runtime,
    model_arguments,
    print_report,
    sha256_file,
)

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import RevisionWeights

RUN = 693
KNOWN = ("retained", "inverted")


def derive(scopes, weights):
    sources = [
        weights.posterior(history)
        for run in early.FILES
        for index, (history, _) in enumerate(early.histories(run))
        if shift.change(index) in KNOWN
    ]
    assert len(sources) == 24
    counts = torch.stack(sources).sum(0)
    trial.select_fixture(RUN)
    entries = list(one.verified_inputs(scopes, weights))
    cases = []
    for batch in cross.chunks(entries, 64):
        first = weights.posterior(batch[0][2])
        inputs = [row[-1] for row in batch]
        modes, ratio, _ = trust.scope_predictions(weights, first, inputs, counts)
        for i, (meta, group, _, query, (_, route, target, _)) in enumerate(batch):
            cases.append(
                {
                    "attempt": query["attempt"],
                    "scope": meta["name"],
                    "ctx": 2 * route + target % 2,
                    "novel": trial.experiment.PANELS[group].startswith("novel/"),
                    "missing": shift.change(group) not in KNOWN,
                    "trust": bool(ratio[i] >= 2),
                    "ratio": float(ratio[i]),
                    "memory": modes["onlineHard"][i].tolist(),
                    "direct": {name: float(values[i, 1::2].sum()) for name, values in modes.items()},
                }
            )
    assert len(cases) == len({case["attempt"] for case in cases}) == 1024
    return cases


def inputs(cases):
    return [(c["ctx"], c["memory"], 0.5) for c in cases]


@torch.inference_mode()
def infer(args):
    cases = fresh.read(args.data)["cases"]
    runtime, bridge = load_runtime(args)
    public = json.loads(args.public.read_bytes())["public"]
    before = list(cross.ordinary_logits(runtime, public, 16, add_special_tokens=True))
    rows = inputs(cases)
    coeff = json.loads(args.report.read_bytes())["tool"]["calibration"]["RTM"]
    on, _ = cross.scores(runtime, rows, 16, bridge)
    off, _ = cross.scores(runtime, rows, 16)
    after = cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
    ordinary = cross.ordinary_metrics(runtime, zip(before, after, strict=True))
    proof = {
        "model": args.model,
        "bridge": sha256_file(args.bridge),
        "inputs": digest(rows),
        "calibration": coeff,
        "ordinary": ordinary,
        "public": sha256_file(args.public),
        "report": sha256_file(args.report),
        "on": on,
        "off": off,
        "predictions": {arm: cross.probabilities(rows, vector, coeff) for arm, vector in (("on", on), ("off", off))},
    }
    fresh.write(args.output, proof)
    print_report({"model": args.model, "predictions": len(on), "off": len(off)})


def verify(sealed, weights):
    data = sealed["data"]
    cases = data["cases"]
    for row, computed in zip(cases, derive(data["scopes"], weights), strict=True):
        for key in ("memory", "ratio"):
            np.testing.assert_allclose(row[key], computed[key], atol=1e-12, rtol=1e-12)
        assert row["direct"].keys() == computed["direct"].keys()
        for arm, value in row["direct"].items():
            assert abs(value - computed["direct"][arm]) < 1e-12
        assert row | {k: computed[k] for k in ("memory", "ratio", "direct")} == computed
    rows = inputs(cases)
    forecasts = {name: [c["direct"][name] for c in cases] for name in cases[0]["direct"]}
    assert sorted(p["model"] for p in sealed["proofs"]) == list(plan.MODELS)
    for proof in sealed["proofs"]:
        model = proof["model"]
        assert digest(rows) == proof["inputs"] and proof["bridge"] == fresh.BRIDGES[674][model][1]
        for arm in ("on", "off"):
            probabilities = proof["predictions"][arm]
            assert len(probabilities) == len(proof[arm]) == len(cases) == 1024
            assert all(0 <= v <= 1 for v in probabilities)
            expected = cross.probabilities(rows, proof[arm], proof["calibration"])
            np.testing.assert_allclose(expected, probabilities, rtol=0, atol=1e-12)
            forecasts[f"{model}/{arm}"] = probabilities
    return forecasts


def compare(losses, candidate, control, novel, missing):
    delta = losses[control] - losses[candidate]
    report = one.comparison(delta, novel)
    report["missing"] = float(delta[missing].mean())
    report["present"] = float(delta[~missing].mean())
    report["pass"] = report["pass"] and report["missing"] >= 0
    return report


def audit(archive, weights):
    sealed, seal = archive["sealed"], archive["seal"]
    assert seal == digest(sealed)
    forecasts = verify(sealed, weights)
    data = sealed["data"]
    assert set(archive["outcomes"]) == {s["meta"]["name"] for s in data["scopes"]}
    labels = []
    for scope in data["scopes"]:
        meta = scope["meta"]
        packets = archive["outcomes"][meta["name"]]
        labels.extend(
            trial.verified_outcome(meta, row, packet, seal, scope["split"])
            for row, packet in zip(scope["rows"], packets, strict=True)
        )
    assert len(labels) == 1024
    losses = {arm: (np.array(values) - labels) ** 2 for arm, values in forecasts.items()}
    masks = {name: np.array([case[name] for case in data["cases"]]) for name in ("novel", "missing", "trust")}
    missing, novel = masks["missing"], masks["novel"]
    assert sum(missing) == sum(novel) == 512
    comparisons = {"online": ["static"], "onlineHard": ["online", "onlineTransfer"], "mix16": ["online"]}
    comparisons.update({f"{model}/on": ["onlineHard", f"{model}/off"] for model in plan.MODELS})
    scores = {
        arm: {c: compare(losses, arm, c, novel, missing) for c in controls} for arm, controls in comparisons.items()
    }
    ordinary = {p["model"]: p["ordinary"] for p in sealed["proofs"]}
    preserved = all(
        sum(v["cases"] for v in group.values()) == 612 and all(v["maxLogitDelta"] == 0 for v in group.values())
        for group in ordinary.values()
    )
    passed = {
        arm: all(v["pass"] for v in report.values()) and ("/" not in arm or preserved)
        for arm, report in scores.items()
    }
    return {
        "run": RUN,
        "seal": seal,
        "cases": len(labels),
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "comparisons": scores,
        "ordinary": ordinary,
        "ordinaryPreserved": preserved,
        "passes": passed,
        "trustedPresent": int(masks["trust"][~missing].sum()),
        "trustedMissing": int(masks["trust"][missing].sum()),
        "releaseEligible": False,
        "pairsPerScope": 1,
    }


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="action", required=True)
    p = modes.add_parser("infer")
    model_arguments(p)
    p.add_argument("--public", type=Path, required=True)
    for name in ("prepare", "seal", "outcomes", "audit"):
        cmd = modes.add_parser(name)
        if name != "prepare":
            cmd.add_argument("--data", required=True, type=Path)
        if name != "audit":
            cmd.add_argument("--output", required=True, type=Path)
        if name == "seal":
            cmd.add_argument("--proofs", required=True, type=Path, nargs=2)
        if name == "outcomes":
            cmd.add_argument("--published", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    trial.select_fixture(RUN)
    weights = RevisionWeights.load(plan.WEIGHTS)
    if args.action == "infer":
        infer(args)
    elif args.action == "prepare":
        scopes = one.collect_scopes(weights)
        fresh.write(args.output, {"scopes": scopes, "cases": derive(scopes, weights)})
    elif args.action == "seal":
        sealed = {
            "data": fresh.read(args.data),
            "proofs": list(map(fresh.read, args.proofs)),
            "source": sha256_file(Path(__file__)),
            "weights": weights.digest,
        }
        forecasts = verify(sealed, weights)
        seal = digest(sealed)
        fresh.write(args.output, {"sealed": sealed, "seal": seal})
        print_report(
            {
                "run": RUN,
                "commitment": seal,
                "forecasts": digest(forecasts),
                "archive": sha256_file(args.output),
                "cases": len(sealed["data"]["cases"]),
            }
        )
    elif args.action == "outcomes":
        data = fresh.read(args.data)
        assert digest(data["sealed"]) == data["seal"] == args.published
        verify(data["sealed"], weights)
        scopes = data["sealed"]["data"]["scopes"]
        fresh.write(args.output, data | {"outcomes": trial.outcomes_for(scopes, data["seal"])})
    else:
        print_report(audit(fresh.read(args.data), weights))


if __name__ == "__main__":
    main()
