"""Separate signed context, decision, one-probe observation and held execution."""

import argparse
from pathlib import Path

import numpy as np
import rtm_active_internal_memory as plan
import rtm_fresh_backbone_trial as fresh
import rtm_product_revision_prospective as trial
import torch
from rtm_internal_readout import print_report, sha256_file

from rtm_model.revision_evidence import RevisionEvidence, digest
from rtm_model.revision_memory import RevisionWeights

RUN = 685


def manifest(weights, split, group):
    source = trial.source_for(split, group)
    meta = trial.scope_manifest(split, group, weights.digest, reuse_prefix=True)
    schema = trial.ToolSchema(meta["schema"])
    profiles = [trial.request_identity(**point) for point in meta["points"]]
    memory = RevisionEvidence(meta["name"], schema.digest, profiles, meta["paired_revision"], weights)
    return meta | {"plan": memory.plan, "source": source}


def prepare(weights):
    scopes = []
    with trial.witnesses() as calls:
        for split in trial.SPLITS:
            for group in range(len(trial.experiment.PANELS)):
                meta = manifest(weights, split, group)
                name, call = meta["name"], calls[meta["source"]]
                events, rows = [], []
                for ordinal in range(trial.paired.PER_SCOPE):
                    episode = group * trial.paired.PER_SCOPE + ordinal
                    nonce = f"pair-{ordinal}"
                    instance = digest([trial.domain(split), name, episode])
                    packets = {
                        epoch: trial.request_packets(
                            call, name, meta["plan"], episode, nonce, epoch, (range(4), range(4)), None
                        )
                        for epoch in ("before", "after")
                    }
                    events.append(dict(event_id=nonce, expected_revision=ordinal + 2, instance=instance, **packets))
                first = trial.experiment.CALIBRATION_CASES + group * trial.experiment.HELD_PER_SCOPE
                for episode in range(first, first + trial.experiment.HELD_PER_SCOPE):
                    # The fixture exposes the requested profile. No hidden parser, gate or sibling goes to the planner.
                    target = trial.experiment.world(episode, namespace=trial.domain(split)).query
                    nonce = digest([trial.domain(split), name, "survey", episode])
                    survey = trial.request_packets(
                        call, name, meta["plan"], episode, nonce, "context", ((), ()), target
                    )
                    attempt = digest([trial.domain(split), name, "held", episode])
                    rows.append(
                        {"episode": episode, "target": target, "survey": survey, "query": {"attempt": attempt}}
                    )
                scopes.append({"meta": meta, "split": split, "group": group, "events": events, "rows": rows})
    return {"scopes": scopes, "cases": plan.make_cases(scopes, weights)}


def checked(data, weights):
    for entry in data["scopes"]:
        assert entry["meta"] == manifest(weights, entry["split"], entry["group"])
        for row in entry["rows"]:
            assert row["query"] == {
                "attempt": digest([trial.domain(entry["split"]), entry["meta"]["name"], "held", row["episode"]])
            }
            for packet in row["survey"]:
                assert len(packet["executed_steps"]) == 5
    cases = plan.make_cases(data["scopes"], weights)
    for case, recorded in zip(cases, data["cases"], strict=True):
        assert case | {"masses": recorded["masses"]} == recorded
        np.testing.assert_allclose(case["masses"], recorded["masses"], atol=1e-12, rtol=0)
    return data["cases"]


def decision(data, weights, dev, proofs):
    cases = checked(data, weights)
    selection = plan.screen(plan.development(weights), dev)
    trial.select_fixture(RUN)
    internal = selection["internal"]
    arms = {
        "internal": internal,
        "matched": internal.replace("/internal/", "/external/"),
        "external": selection["external"],
        "direct": "direct",
        "rule": "rule",
    }
    picks = plan.choices(cases, proofs, reference=True)
    decisions = [{arm: scores[name] for arm, name in arms.items()} for scores in picks]
    return {
        "data": data,
        "selection": selection,
        "arms": arms,
        "decisions": decisions,
        "proofs": proofs,
        "planner": sha256_file(Path(plan.__file__)),
        "evaluator": sha256_file(Path(__file__)),
    }


def packet_info(case, meta, option, policy_seal):
    point = case["options"][option]["point"]
    assert point != case["target"]
    profiles = [[point] if lane == case["route"] else [] for lane in (0, 1)]
    nonce = digest([policy_seal, meta["name"], case["episode"], point])
    return point, profiles, nonce


def forecast(case, meta, option, policy_seal, packets):
    point, _, nonce = packet_info(case, meta, option, policy_seal)
    instance = digest([trial.domain(case["split"]), meta["name"], case["episode"]])
    gate, route, states = trial.verified_pair(packets, meta, instance, nonce, trial.fixture.after, case["target"])
    assert (gate, route) == (case["gate"], case["route"]) and states[1 - route] == (0, 0)
    known, seen = states[route]
    assert known == (1 << point if plan.permitted(case, point) else 0)
    masses = case["masses"]
    if known:
        masses = plan.distribution(masses, 1 + option, int(bool(seen)))
    return plan.marginal(masses)


def probe(policies, seal):
    data = policies["data"]
    metas = {s["meta"]["name"]: s["meta"] for s in data["scopes"]}
    records = []
    with trial.witnesses() as calls:
        for case, picks in zip(data["cases"], policies["decisions"], strict=True):
            meta = metas[case["scope"]]
            receipts = {}
            for option in sorted(set(picks.values())):
                _, profiles, nonce = packet_info(case, meta, option, seal)
                receipts[str(option)] = trial.request_packets(
                    calls[meta["source"]],
                    meta["name"],
                    meta["plan"],
                    case["episode"],
                    nonce,
                    "probe",
                    profiles,
                    case["target"],
                )
            probabilities = {
                name: forecast(case, meta, option, seal, receipts[str(option)]) for name, option in picks.items()
            }
            records.append(
                {"receipts": receipts, "forecasts": probabilities | {"none": plan.marginal(case["masses"])}}
            )
    return {"policies": policies, "policySeal": seal, "records": records}


def verify(sealed, weights):
    policies = sealed["policies"]
    assert digest(policies) == sealed["policySeal"]
    data = policies["data"]
    cases = checked(data, weights)
    all_choices = plan.choices(cases, policies["proofs"], reference=True)
    metas = {s["meta"]["name"]: s["meta"] for s in data["scopes"]}
    for case, picks, record, values in zip(cases, policies["decisions"], sealed["records"], all_choices, strict=True):
        assert picks == {arm: values[name] for arm, name in policies["arms"].items()}
        assert set(record["receipts"]) == set(map(str, picks.values()))
        for name, index in picks.items():
            expected = forecast(
                case, metas[case["scope"]], index, sealed["policySeal"], record["receipts"][str(index)]
            )
            assert record["forecasts"][name] == expected
        assert record["forecasts"]["none"] == plan.marginal(case["masses"])
    return data


def summarize(cases, decisions, records, truth):
    assert len(cases) == len(decisions) == len(records) == len(truth) == 1024
    losses = {arm: (np.array([r["forecasts"][arm] for r in records]) - truth) ** 2 for arm in records[0]["forecasts"]}
    # Keep each scope/tool cluster intact and resample within structural panel and tool.
    rng = np.random.default_rng(68501)
    draws = rng.integers(0, 2, (10000, 2, 8, 4))
    for index, case in enumerate(cases):
        assert case["tool"] == trial.fixture.tools[index // 2 % 4]
    novel = np.array([c["novel"] for c in cases])
    comparisons = {}
    for arm, loss in losses.items():
        delta = loss - losses["internal"]
        blocks = delta.reshape(2, 8, 8, 4, 2).mean((2, 4))
        samples = blocks[draws, np.arange(8)[:, None], np.arange(4)].mean((1, 2, 3))
        comparisons[arm] = {
            "improvement": float(delta.mean()),
            "novel": float(delta[novel].mean()),
            "interval": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
    diagnostics = {}
    for arm in decisions[0]:
        hits, expected, different = [], [], []
        for case, pick in zip(cases, decisions, strict=True):
            item, p, pair = list(plan.options(case))[pick[arm]]
            allowed = plan.permitted(case, item["point"])
            hits.append(allowed)
            expected.append(plan.gain(p, *map(plan.marginal, pair)) * allowed)
            different.append(pick[arm] != pick["internal"])
        diagnostics[arm] = {
            "admitted": sum(hits),
            "expectedReduction": float(np.mean(expected)),
            "differingFromInternal": sum(different),
        }
    passed = all(
        comparisons[name]["improvement"] >= 0.002
        and comparisons[name]["interval"][0] > 0
        and comparisons[name]["novel"] >= 0
        for name in ("matched", "direct", "external", "rule")
    )
    return {
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "comparisons": comparisons,
        "selection": diagnostics,
        "predictivePass": passed,
    }


def audit(archive, weights):
    sealed, seal = archive["sealed"], archive["seal"]
    assert digest(sealed) == seal
    data = verify(sealed, weights)
    truth = []
    assert set(archive["outcomes"]) == {s["meta"]["name"] for s in data["scopes"]}
    for scope in data["scopes"]:
        meta = scope["meta"]
        packets = archive["outcomes"][meta["name"]]
        truth.extend(
            trial.verified_outcome(meta, r, packet, seal, scope["split"])
            for r, packet in zip(scope["rows"], packets, strict=True)
        )
    policies = sealed["policies"]
    result = summarize(data["cases"], policies["decisions"], sealed["records"], np.asarray(truth))
    ordinary = {proof["model"]: proof["ordinary"] for proof in policies["proofs"]}
    preserved = all(
        sum(v["cases"] for v in group.values()) == 612 and all(v["maxLogitDelta"] == 0 for v in group.values())
        for group in ordinary.values()
    )
    eligible = sum(c["eligible"] for c in data["cases"])
    return dict(
        run=RUN,
        cases=len(truth),
        policySeal=sealed["policySeal"],
        seal=seal,
        arms=policies["arms"],
        ordinary=ordinary,
        ordinaryPreserved=preserved,
        confidenceEligible=eligible,
        accepted=result["predictivePass"] and eligible == 1024 and preserved,
        **result,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "select", "probe", "outcomes", "audit"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--published")
    parser.add_argument("--development", type=Path, nargs=2)
    parser.add_argument("--proofs", type=Path, nargs=2)
    args = parser.parse_args()
    torch.set_num_threads(4)
    trial.select_fixture(RUN)
    weights = RevisionWeights.load(plan.WEIGHTS)
    if args.action == "prepare":
        fresh.write(args.output, prepare(weights))
        return
    data = fresh.read(args.data)
    if args.action == "select":
        selected = decision(data, weights, list(map(fresh.read, args.development)), list(map(fresh.read, args.proofs)))
        result = {"policies": selected, "policySeal": digest(selected)}
    elif args.action == "probe":
        assert digest(data["policies"]) == data["policySeal"] == args.published
        checked(data["policies"]["data"], weights)
        sealed = probe(data["policies"], data["policySeal"])
        verify(sealed, weights)
        result = {"sealed": sealed, "seal": digest(sealed)}
    elif args.action == "outcomes":
        assert digest(data["sealed"]) == data["seal"] == args.published
        inputs = verify(data["sealed"], weights)
        result = data | {"outcomes": trial.outcomes_for(inputs["scopes"], data["seal"])}
    else:
        print_report(audit(data, weights))
        return
    fresh.write(args.output, result)
    print_report(
        {
            "run": RUN,
            "stage": args.action,
            "sha256": sha256_file(args.output),
            "commitment": result.get("seal", result.get("policySeal")),
        }
    )


if __name__ == "__main__":
    main()
