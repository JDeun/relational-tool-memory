"""Prospective early revision comparison. Never bypass service abstention."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_active_internal_memory as plan
import rtm_active_internal_trial as active
import rtm_early_revision_transfer as transfer
import rtm_fresh_backbone_trial as fresh
import rtm_product_revision_prospective as trial
import torch
from rtm_cross_backbone_evaluation import (
    ordinary_logits,
    ordinary_metrics,
    probabilities,
    scores,
)
from rtm_internal_readout import (
    load_runtime,
    model_arguments,
    print_report,
    sha256_file,
)

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import RevisionWeights

RUN = 689


def source_counts(weights):
    values = [weights.posterior(history) for run in transfer.FILES for history, _ in transfer.histories(run)]
    trial.select_fixture(RUN)
    assert len(values) == 48
    return torch.stack(values).sum(0)


def pick(states, route, target, instance):
    return min(
        (i for i in range(4) if i != target), key=lambda i: (bool(states[route][0] & (1 << i)), digest([instance, i]))
    )


def identities(split, name, episode):
    return (
        digest([trial.domain(split), name, episode]),
        digest([trial.domain(split), name, "survey", episode]),
        digest([trial.domain(split), name, "held", episode]),
    )


def collect_scopes(weights, *, survey_only=False):
    scopes = []
    with trial.witnesses() as calls:
        for split in trial.SPLITS:
            for group in range(len(trial.experiment.PANELS)):
                meta = active.manifest(weights, split, group)
                name, call = meta["name"], calls[meta["source"]]
                episode = group * trial.paired.PER_SCOPE
                instance, _, _ = identities(split, name, episode)
                phases = {
                    epoch: trial.request_packets(
                        call, name, meta["plan"], episode, "pair-0", epoch, (range(4), range(4)), None
                    )
                    for epoch in ("before", "after")
                }
                events = [{"event_id": "pair-0", "expected_revision": 2, "instance": instance, **phases}]
                rows = []
                first = trial.experiment.CALIBRATION_CASES + group * trial.experiment.HELD_PER_SCOPE
                for episode in range(first, first + trial.experiment.HELD_PER_SCOPE):
                    target = trial.experiment.world(episode, namespace=trial.domain(split)).query
                    instance, nonce, attempt = identities(split, name, episode)
                    survey = trial.request_packets(
                        call, name, meta["plan"], episode, nonce, "survey", ((), ()), target
                    )
                    _, route, states = trial.verified_pair(survey, meta, instance, nonce, trial.fixture.after, target)
                    if survey_only:
                        rows.append(
                            {"episode": episode, "target": target, "survey": survey, "query": {"attempt": attempt}}
                        )
                        continue
                    probe = pick(states, route, target, instance)
                    profiles = [[probe] if lane == route else [] for lane in range(2)]
                    packets = trial.request_packets(
                        call, name, meta["plan"], episode, attempt, "current", profiles, target
                    )
                    rows.append(
                        {
                            "episode": episode,
                            "target": target,
                            "survey": survey,
                            "query": {"attempt": attempt, "current": packets},
                        }
                    )
                scopes.append({"split": split, "group": group, "meta": meta, "events": events, "rows": rows})
    return scopes


def prepare(weights):
    scopes = collect_scopes(weights)
    return {"scopes": scopes, "cases": make_cases(scopes, weights)}


def make_cases(scopes, weights):
    counts = source_counts(weights)
    cases = []
    for index, (meta, group, history, query, inputs) in enumerate(verified_inputs(scopes, weights)):
        gate, route, target, merged = inputs
        if index % 64 == 0:
            post = dict(transfer.posteriors(weights, history, counts))
        values = {
            name: weights.relations(post[name], gate, route, target, merged)[0].tolist()
            for name in ("original", "transfer1")
        }
        cases.append(
            {
                "attempt": query["attempt"],
                "scope": meta["name"],
                "ctx": 2 * route + target % 2,
                "novel": trial.experiment.PANELS[group].startswith("novel/"),
                **values,
            }
        )
    return cases


def verified_inputs(scopes, weights):
    domains = [(split, group) for split in trial.SPLITS for group in range(8)]
    for (split, group), scope in zip(domains, scopes, strict=True):
        meta = scope["meta"]
        assert scope["split"] == split and scope["group"] == group and meta == active.manifest(weights, split, group)
        history = trial.calibration_masks(meta, scope["events"], split, group)
        assert len(history) == 1 and len(scope["rows"]) == 64
        first = trial.experiment.CALIBRATION_CASES + group * trial.experiment.HELD_PER_SCOPE
        for episode, row in enumerate(scope["rows"], first):
            instance, nonce, attempt = identities(split, meta["name"], episode)
            query, target = row["query"], row["target"]
            assert query["attempt"] == attempt and episode == row["episode"]
            gate, route, states = trial.verified_pair(
                row["survey"], meta, instance, nonce, trial.fixture.after, target
            )
            assert gate & (1 << target)
            probe = pick(states, route, target, instance)
            g, r, current = trial.verified_pair(query["current"], meta, instance, attempt, trial.fixture.after, target)
            assert (g, r) == (gate, route) and current[1 - route] == (0, 0) and current[route][0] == 1 << probe
            if states[route][0] & (1 << probe):
                assert current[route][1] == (states[route][1] & (1 << probe))
            merged = [(k | a, v | b) for (k, v), (a, b) in zip(states, current, strict=True)]
            yield meta, group, history, query, (gate, route, target, merged)


@torch.inference_mode()
def infer(args):
    cases = fresh.read(args.data)["cases"]
    runtime, bridge = load_runtime(args)
    public = json.loads(args.public.read_bytes())["public"]
    before = list(ordinary_logits(runtime, public, 16, add_special_tokens=True))
    inputs = [(case["ctx"], case["transfer1"], 0.5) for case in cases]
    coeff = json.loads(args.report.read_bytes())["tool"]["calibration"]["RTM"]
    logits, _ = scores(runtime, inputs, 16, bridge)
    forecasts = probabilities(inputs, logits, coeff)
    after = ordinary_logits(runtime, public, 16, add_special_tokens=True)
    ordinary = ordinary_metrics(runtime, zip(before, after, strict=True))
    fresh.write(
        args.output,
        {
            "model": args.model,
            "bridge": sha256_file(args.bridge),
            "inputs": digest(cases),
            "raw": logits,
            "coeff": coeff,
            "forecasts": forecasts,
            "ordinary": ordinary,
            "public": sha256_file(args.public),
            "report": sha256_file(args.report),
        },
    )
    print_report({"model": args.model, "predictions": len(forecasts)})


def verified(sealed, weights):
    data = sealed["data"]
    cases = data["cases"]
    for row, original in zip(cases, make_cases(data["scopes"], weights), strict=True):
        for key in ("original", "transfer1"):
            np.testing.assert_allclose(row[key], original[key], rtol=0, atol=1e-12)
        assert row | {"original": original["original"], "transfer1": original["transfer1"]} == original
    forecasts = {key: [plan.marginal(c[key]) for c in cases] for key in ("original", "transfer1")}
    assert sorted(p["model"] for p in sealed["proofs"]) == list(plan.MODELS)
    for proof in sealed["proofs"]:
        model = proof["model"]
        assert digest(cases) == proof["inputs"] and proof["bridge"] == fresh.BRIDGES[674][model][1]
        assert len(proof["forecasts"]) == len(proof["raw"]) == len(cases) == 1024
        assert all(0 <= v <= 1 for v in proof["forecasts"])
        expected = probabilities([(c["ctx"], c["transfer1"], 0.5) for c in cases], proof["raw"], proof["coeff"])
        np.testing.assert_allclose(expected, proof["forecasts"], rtol=0, atol=1e-12)
        forecasts[model] = proof["forecasts"]
    return forecasts


def comparison(delta, novel):
    blocks = delta.reshape(2, 8, 64).mean(-1)
    draw = np.random.default_rng(68901).integers(0, 2, (10000, 2, 8))
    samples = blocks[draw, np.arange(8)].mean((1, 2))
    low, high = np.quantile(samples, [0.025, 0.975]).tolist()
    return {
        "gain": float(delta.mean()),
        "novel": float(delta[novel].mean()),
        "interval": [low, high],
        "pass": bool(delta.mean() >= 0.002 and low > 0 and delta[novel].mean() >= 0),
    }


def audit(archive, weights):
    sealed, seal = archive["sealed"], archive["seal"]
    assert seal == digest(sealed)
    forecasts = verified(sealed, weights)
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
    novel = np.array([case["novel"] for case in data["cases"]])
    comparisons = {
        f"{model}VsTransfer": comparison(losses["transfer1"] - losses[model], novel) for model in plan.MODELS
    }
    comparisons["transferVsOriginal"] = comparison(losses["original"] - losses["transfer1"], novel)
    ordinary = {p["model"]: p["ordinary"] for p in sealed["proofs"]}
    preserved = all(
        sum(v["cases"] for v in group.values()) == 612 and all(v["maxLogitDelta"] == 0 for v in group.values())
        for group in ordinary.values()
    )
    return {
        "run": RUN,
        "seal": seal,
        "cases": len(labels),
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "comparisons": comparisons,
        "ordinary": ordinary,
        "ordinaryPreserved": preserved,
        "transferPass": comparisons["transferVsOriginal"]["pass"],
        "internalPass": comparisons["qwen-2bVsTransfer"]["pass"] and preserved,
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
        fresh.write(args.output, prepare(weights))
    elif args.action == "seal":
        sealed = {
            "data": fresh.read(args.data),
            "proofs": list(map(fresh.read, args.proofs)),
            "source": sha256_file(Path(__file__)),
            "weights": weights.digest,
        }
        forecasts = verified(sealed, weights)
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
        verified(data["sealed"], weights)
        scopes = data["sealed"]["data"]["scopes"]
        fresh.write(args.output, data | {"outcomes": trial.outcomes_for(scopes, data["seal"])})
    else:
        print_report(audit(fresh.read(args.data), weights))


if __name__ == "__main__":
    main()
