"""Compare internal and exact RTM reads with matched instrument observations."""

import argparse
import json
from functools import cache
from pathlib import Path

import rtm_fresh_backbone_trial as fresh
import rtm_product_revision_prospective as trial
import torch
from rtm_cross_backbone_evaluation import ordinary_logits, ordinary_metrics, probabilities, scores, tool_metrics
from rtm_internal_readout import load_runtime, model_arguments, print_report, sha256_file

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import (
    CONTAMINATION,
    DIFFUSE,
    INDEPENDENT,
    MASKS,
    MINIMUM_CONFIDENCE,
    PARENT,
    TRANSFORMED,
    RevisionWeights,
)

RUN = 683


@cache
def instrument_outputs(run, tool, episode):
    parser = trial.FIXTURES[run].parser
    return tuple(tuple(parser(tool, mode, True, episode * 256 + point) for mode in (False, True)) for point in range(4))


def identified_modes(state, responses):
    known, seen = state
    informative = modes = 0
    for point, (lenient, strict) in enumerate(responses):
        bit = 1 << point
        if not known & bit:
            continue
        observed = int(bool(seen & bit))
        assert observed in (lenient, strict)
        if lenient != strict:
            informative |= bit
            if observed == strict:
                modes |= bit
    return informative, modes


@torch.inference_mode()
def masked_posterior(weights, evidence):
    log_weights = weights.prior.log().repeat(len(weights.models), 1)
    for gate, before, after in evidence:
        for route, ((known_before, old), (known_after, new)) in enumerate(zip(before, after, strict=True)):
            before_match = (MASKS & known_before) == old
            after_match = (MASKS & known_after) == new
            mass = weights.models[:, route, :, gate]
            diffuse = mass[:, DIFFUSE][:, :, after_match].sum(-1)
            matches = torch.cat((after_match[TRANSFORMED.T], torch.zeros((1, len(MASKS)), dtype=torch.bool)))
            compatible = torch.cat((matches, matches, torch.zeros((1, len(MASKS)), dtype=torch.bool)))
            conditional = (1 - CONTAMINATION) * compatible.double() + CONTAMINATION * diffuse[..., None]
            conditional = torch.where(INDEPENDENT[None, :, None], diffuse[..., None], conditional)
            log_weights += (mass[:, PARENT] * before_match * conditional).sum(-1).log()
    return log_weights.softmax(-1)


def derived_cases(prepared, weights):
    fresh.check_evidence(prepared, weights)
    cases = {case["attempt"]: case for case in prepared["cases"]}
    derived = []
    for entry in prepared["evidence"]["scopes"]:
        meta, split, group = (entry[key] for key in ("meta", "split", "group"))
        original = trial.calibration_masks(meta, entry["events"], split, group)
        instrumented = []
        for ordinal, (gate, before, after) in enumerate(original):
            episode = group * trial.paired.PER_SCOPE + ordinal
            tool = 3 + episode // 2 % len(trial.paired.retest.TOOLS)
            responses = instrument_outputs(trial.fixture.run, tool, episode)
            modes = [[identified_modes((15, row), responses) for row in phase] for phase in (before, after)]
            instrumented.append((gate, *modes))
        posterior = masked_posterior(weights, instrumented)
        identified = bool((posterior.amax(-1) >= MINIMUM_CONFIDENCE).all())
        if all(known == 15 for _, before, after in instrumented for known, _ in (*before, *after)):
            torch.testing.assert_close(posterior, weights.posterior(original), atol=1e-12, rtol=0)
        for row in entry["rows"]:
            query, target, episode = (row[k] for k in ("query", "target", "episode"))
            attempt = query["attempt"]
            gate, route, states = trial.verified_pair(query["current"], meta, query["instance"], attempt,
                                                      trial.fixture.after, target)
            tool = trial.experiment.coordinates(episode)[3]
            responses = instrument_outputs(trial.fixture.run, tool, episode)
            states = tuple(identified_modes(state, responses) for state in states)
            masses = weights.relations(posterior, gate, route, target, states)[0].tolist()
            target_modes = list(responses[target])
            available = identified or target_modes[0] == target_modes[1]
            derived.append(cases[attempt] | {"learnedModes": masses, "responseMap": target_modes, "available": available})
    assert len(derived) == len(cases) == 1024
    return derived


def outcome_probability(strict_probability, response_map):
    left, right = response_map
    return left + (right - left) * strict_probability


def controls(cases):
    exact = [sum(case["masses"][1::2]) for case in cases]
    return {"originalExact": exact,
            "mappedTargetOnly": [outcome_probability(p, case["responseMap"]) for p, case in zip(exact, cases, strict=True)],
            "correctedExact": [outcome_probability(sum(case["learnedModes"][1::2]), case["responseMap"]) for case in cases],
            "structural": [case["controls"]["inferredDirect"] for case in cases],
            "empirical": [case["controls"]["sameHistoryDirect"] for case in cases]}


def scored(archive, prepared, weights, internal=None, direct=None):
    cases = derived_cases(prepared, weights)
    truth = {}
    for entry in prepared["evidence"]["scopes"]:
        meta = entry["meta"]
        for row, packet in zip(entry["rows"], archive["outcomes"][meta["name"]], strict=True):
            truth[row["query"]["attempt"]] = trial.verified_outcome(meta, row, packet, archive["seal"], entry["split"])
    cases = [case | {"observed": truth[case["attempt"]]} for case in cases]
    if direct is None:
        direct = controls(cases)
    correction = tool_metrics(cases, direct | {"RTM": direct["correctedExact"]})
    difference = correction["compared"]["originalExact"]
    report = {"seal": archive["seal"], "cases": len(cases),
              "constantTargets": sum(a == b for a, b in (case["responseMap"] for case in cases)),
              "correction": correction, "correctionPass": difference["overall"] >= .002 and difference["interval"][0] > 0}
    if internal is not None:
        assert internal.keys() == truth.keys() and all(0 <= p <= 1 for p in internal.values())
        metrics = tool_metrics(cases, direct | {"RTM": [internal[case["attempt"]] for case in cases]})
        exact = metrics["compared"]["correctedExact"]
        report.update(internal=metrics, coverage={"original": sum(case["predicted"] for case in cases),
                                                   "corrected": sum(case["available"] for case in cases)})
        report["internalPass"] = (exact["overall"] >= .002 and exact["interval"][0] > 0 and exact["novel"] >= 0
                                  and report["coverage"]["corrected"] == len(cases))
    return report


def replay(args, weights):
    archive = fresh.read(args.data)
    assert digest(archive["sealed"]) == archive["seal"]
    prepared = archive["sealed"]["prepared"]
    trial.select_fixture(prepared["evidence"]["run"])
    print_report({"run": 682, "replayRun": trial.fixture.run} | scored(archive, prepared, weights))


def seal(args, weights):
    assert args.model == "olmo-1b"
    prepared = fresh.read(args.data)
    cases = derived_cases(prepared, weights)
    runtime, bridge = load_runtime(args)
    public = json.loads(args.public.read_bytes())["public"]
    before = list(ordinary_logits(runtime, public, 16, add_special_tokens=True))
    inputs = [(case["ctx"], case["learnedModes"], .5) for case in cases]
    prior = json.loads(args.report.read_bytes())
    logits, _ = scores(runtime, inputs, 16, bridge)
    estimates = probabilities(inputs, logits, prior["tool"]["calibration"]["RTM"])
    predicted = {c["attempt"]: outcome_probability(p, c["responseMap"]) for c, p in zip(cases, estimates, strict=True)}
    after = ordinary_logits(runtime, public, 16, add_special_tokens=True)
    ordinary = ordinary_metrics(runtime, zip(before, after, strict=True))
    sealed = {"prepared": prepared, "forecast": predicted, "controls": controls(cases), "ordinary": ordinary,
              "eligibleAttempts": [case["attempt"] for case in cases if case["available"]],
              "model": args.model, "bridgeSha256": sha256_file(args.bridge), "reportSha256": sha256_file(args.report),
              "predictorSha256": sha256_file(Path(__file__)), "publicSha256": sha256_file(args.public)}
    commitment = digest(sealed)
    fresh.write(args.output, {"sealed": sealed, "seal": commitment})
    print(commitment, flush=True)


def verify(archive, weights):
    sealed = archive["sealed"]
    assert digest(sealed) == archive["seal"] and sealed["model"] == "olmo-1b"
    assert sealed["bridgeSha256"] == fresh.BRIDGES[674]["olmo-1b"][1]
    cases = derived_cases(sealed["prepared"], weights)
    assert sealed["forecast"].keys() == {case["attempt"] for case in cases}
    assert sealed["eligibleAttempts"] == [case["attempt"] for case in cases if case["available"]]
    assert all(0 <= probability <= 1 for probability in sealed["forecast"].values())
    for name, vector in controls(cases).items():
        assert all(abs(old - new) <= 1e-12 for old, new in zip(sealed["controls"][name], vector, strict=True))
    return sealed


def outcome(args, weights):
    archive = fresh.read(args.data)
    assert archive["seal"] == args.published_seal
    sealed = verify(archive, weights)
    scopes = sealed["prepared"]["evidence"]["scopes"]
    fresh.write(args.output, archive | {"outcomes": trial.outcomes_for(scopes, archive["seal"])})


def audit(args, weights):
    archive = fresh.read(args.data)
    sealed = verify(archive, weights)
    result = scored(archive, sealed["prepared"], weights, sealed["forecast"], sealed["controls"])
    ordinary = sealed["ordinary"]
    exact = sum(row["cases"] for row in ordinary.values()) == 612 and all(row["maxLogitDelta"] == 0 for row in ordinary.values())
    print_report({"run": RUN, "ordinary": ordinary, "ordinaryLogitsEqual": exact} | result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-weights", type=Path, required=True)
    modes = parser.add_subparsers(dest="phase", required=True)
    for name, execute in (("replay", replay), ("audit", audit)):
        phase = modes.add_parser(name)
        phase.add_argument("--data", type=Path, required=True)
        phase.set_defaults(run=execute)
    phase = modes.add_parser("outcome")
    phase.add_argument("--data", type=Path, required=True)
    phase.add_argument("--output", type=Path, required=True)
    phase.add_argument("--published-seal", required=True)
    phase.set_defaults(run=outcome)
    forecast = modes.add_parser("seal")
    model_arguments(forecast)
    forecast.add_argument("--public", type=Path, required=True)
    forecast.set_defaults(run=seal)
    args = parser.parse_args()
    torch.set_num_threads(4)
    trial.select_fixture(RUN)
    args.run(args, RevisionWeights.load(args.revision_weights))
