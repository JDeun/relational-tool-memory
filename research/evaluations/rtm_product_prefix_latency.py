"""Compare full and reused Qwen prompt reads for one product forecast at a time."""

import argparse
import json
from math import ceil
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import rtm_active_approval_structure as experiment
import rtm_effective_route_memory as routes
import rtm_joint_parser_qwen as qwen
import rtm_learned_staged_policy as stage
import rtm_parser_paired_revision as paired
import torch

from rtm_model.memory import CAPABILITIES, FEATURES
from rtm_model.revision_memory import RevisionWeights
from rtm_service.ledger import Ledger


RUN = 667
ARMS = ("full", "reused")


def samples(tape, weights):
    evidence, audit = paired.verified_pairs(tape["pairedEvidence"], tape["namespace"])
    assert audit == tape["pairedAudit"]
    posterior = {}
    for scope, records in evidence.items():
        pairs = []
        for first, second in zip(records[::2], records[1::2], strict=True):
            assert (first[0], second[0]) == (0, 1) and first[1] == second[1]
            pairs.append((first[1], (first[2], second[2]), (first[3], second[3])))
        posterior[scope] = weights.posterior(pairs)
    selected = {}
    for row in tape["rows"]:
        route = row["effective"]["values"]["dispatch"]
        target = row["query"]
        key = row["panel"], route
        if key in selected:
            continue
        scope = row["effective"]["request"]["scope_id"]
        states, _ = routes.states(row["initial"], (row["preview"],), include_pool=False)
        assert states[0][0] == states[1][0]
        relation = weights.relations(posterior[scope], states[0][0], route, target, tuple(s[1:] for s in states))[0]
        descriptor = [0.] * FEATURES
        descriptor[CAPABILITIES:CAPABILITIES + 2] = route, target % 2
        selected[key] = row["episode"], tuple(descriptor), tuple(relation.tolist())
    assert set(selected) == {(panel, route) for panel in experiment.PANELS for route in (0, 1)}
    return list(selected.values())


@torch.inference_mode()
def measure(reader, cases):
    device = torch.device("cpu")
    before = qwen.general_logits(reader, device)
    started = perf_counter()
    cached = qwen.ReusedPrompts(reader, device)
    warm_prefix = perf_counter() - started

    def reuse(descriptor, relation):
        pair = tuple(int(value) for value in descriptor[CAPABILITIES:CAPABILITIES + 2])
        queries = torch.tensor((pair,), dtype=torch.long)
        weights = torch.tensor((relation,), dtype=torch.float32)
        with reader._lock, reader._inference():
            odds = cached(reader, reader.joint_bridge, qwen.vectors(weights, queries[:, 1]), queries, 1)
            calibrated = ((odds - reader.centers[pair]) * reader.slopes[pair]).sigmoid()
            return reader._calibrate_hypothesis(pair, float(calibrated[0]))

    reads = {"full": reader.decode_joint_hypothesis_forecast, "reused": reuse}
    for operation in reads.values():
        operation(*cases[0][1:])
    results = []
    for index, (episode, descriptor, relation) in enumerate(cases):
        times, probabilities = {}, {}
        for arm in ARMS if index % 2 == 0 else reversed(ARMS):
            started = perf_counter()
            probabilities[arm] = reads[arm](descriptor, relation)
            times[arm] = perf_counter() - started
        results.append({"episode": episode, "probability": probabilities, "seconds": times})
    starts = {arm: sorted(result["seconds"][arm] for result in results) for arm in ARMS}
    timing = {arm: {"mean": mean(values), "p95": values[ceil(.95 * len(values)) - 1]} for arm, values in starts.items()}
    gain = 1 - timing["reused"]["p95"] / timing["full"]["p95"]
    delta = max(abs(case["probability"]["full"] - case["probability"]["reused"]) for case in results)
    gates = {"sameProbability": delta <= .0002, "p95Improvement": gain >= .25,
             "generalLogitsUnchanged": torch.equal(before, qwen.general_logits(reader, device)), "prefixUnchanged": cached.unchanged()}
    return {"timingSeconds": timing, "prefixPreparationSeconds": warm_prefix, "p95RelativeReduction": gain,
            "maximumForecastDifference": delta, "gates": gates, "passed": all(gates.values()), "requests": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--revision-weights", type=Path, required=True)
    parser.add_argument("--tape", type=Path, required=True)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    tape = stage.load_archive(args.tape)
    assert tape["run"] == 665 and tape["split"] == "a"
    weights = RevisionWeights.load(args.revision_weights)
    cases = samples(tape, weights)
    reader = qwen.PersistentRTM.load(args.checkpoint, args.weights, scope="prefix-latency", warmup=False, joint_hypotheses=True)
    with TemporaryDirectory(prefix="rtm-prefix-latency-") as temp:
        reader.prepare_hypothesis_outcomes(Ledger(Path(temp) / "calibration.sqlite"))
        result = measure(reader, cases)
    result.update(run=RUN, release=args.release, tapeSeal=tape["forecastSeal"], bundleSha256=weights.digest)
    print(json.dumps(result, sort_keys=True, indent=2))
