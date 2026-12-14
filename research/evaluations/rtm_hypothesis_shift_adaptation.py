"""Estimate policy frequency from observations and calibrate a frozen Qwen readout."""

import argparse
from bisect import bisect_left
from contextlib import closing
import json
from pathlib import Path
from random import Random
import sqlite3
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import torch

from rtm_hypothesis_transport_shift import PRIOR, mcp_result, openapi_result, payload, point_of
from rtm_model.qwen import PersistentRTM
from rtm_relation_hypothesis_slots import MASKS, HypothesisMemory, evidence_masks
from rtm_relation_role_training import FAMILIES, FEATURES, episode, truth
from rtm_schema_relation_projection import http_tool, mcp_tool, serve_mcp


SIZE = torch.tensor(list(map(len, FAMILIES.values())), dtype=torch.float64)
PRIOR_MASS = (torch.tensor(PRIOR, dtype=torch.float64) + SIZE.log()).softmax(-1)


def fit_frequency(likelihood):
    matrix = torch.tensor(likelihood, dtype=torch.float64)
    assert (matrix.sum(-1) > 0).all()
    # Disallow an update when the collected evidence cannot distinguish the three families.
    if int(torch.linalg.matrix_rank(matrix)) < len(FAMILIES):
        return PRIOR_MASS, False
    prior = PRIOR_MASS
    for _ in range(300):
        weights = matrix * prior
        responsibilities = weights / weights.sum(-1, keepdim=True)
        updated = (responsibilities.sum(0) + 12 * PRIOR_MASS) / (len(matrix) + 12)
        converged = torch.max((updated - prior).abs()) < 1e-10
        prior = updated
        if converged:
            break
    return prior, True


def likelihood(evidence):
    return [mean(all(truth(mask, point) == outcome for point, outcome in evidence) for mask in family)
            for family in FAMILIES.values()]


def worlds(run=346):
    output = []
    for protocol in ("openapi", "mcp"):
        for cohort in ("balanced", "shifted"):
            for stage, size in (("adapt", 48), ("test", 24)):
                rng = Random(f"rtm/{run}/independent/{protocol}/{cohort}/{stage}")
                for i in range(size):
                    family = (tuple(FAMILIES)[i % 3] if cohort == "balanced" else "conjunction"
                              if i < 3 * size // 4 else ("one-context", "exclusive")[i % 2])
                    mask, seen, held, _ = episode(rng, FAMILIES[family])
                    output.append((protocol, cohort, stage, mask, seen, held))
    return output


def read_qwen(reader, descriptors, probs):
    features, values = torch.tensor(descriptors, dtype=torch.float32), torch.tensor(probs, dtype=torch.float32)
    return torch.cat([reader.read_qwen(batch, p) for batch, p in zip(features.split(24), values.split(24), strict=True)]).tolist()


def decoder_table(reader):
    knots = tuple(i / 20 for i in range(21))
    table = {}
    for index in (1, 3, 5, 7):
        descriptor = FEATURES[index]
        outputs = read_qwen(reader, [descriptor] * len(knots), knots)
        assert all(left < right for left, right in zip(outputs, outputs[1:]))
        table[descriptor[4:6]] = outputs
    return knots, table


def invert(calibration, descriptor, score):
    knots, table = calibration
    values = table[descriptor[4:6]]
    pos = bisect_left(values, score)
    # Near an endpoint the probability of the nearest calibrated anchor is used.
    if pos == 0 or pos == len(values):
        assert abs(score - values[0 if pos == 0 else -1]) < 1e-4
        return knots[0 if pos == 0 else -1]
    fraction = (score - values[pos - 1]) / (values[pos] - values[pos - 1])
    return knots[pos - 1] + fraction * (knots[pos] - knots[pos - 1])


@torch.no_grad()
def active_probe(evidence):
    compatible = [mask for mask in MASKS if all(truth(mask, point) == value for point, value in evidence)]
    assert compatible
    used = {point // 2 for point, _ in evidence}
    return next((2 * candidate + 1 for candidate in range(4) if candidate not in used
                 and len({truth(mask, 2 * candidate + 1) for mask in compatible}) > 1
                 and any(candidate ^ anchor in (1, 2) for anchor in used)), None)


@torch.no_grad()
def trial(reader, run=346):
    cases = worlds(run)
    active = run == 347
    calibration = decoder_table(reader)
    with TemporaryDirectory(prefix="rtm-hypothesis-346-") as folder:
        path = Path(folder) / "policy.sqlite3"
        with closing(sqlite3.connect(path)) as database, database:
            database.execute("CREATE TABLE profile(name TEXT PRIMARY KEY, strict INTEGER, theme INTEGER)")
            database.executemany("INSERT INTO profile VALUES (?, ?, ?)", [("view", 0, 7), ("edit", 1, 7)])
            database.execute("CREATE TABLE policy(world INTEGER, route INTEGER, modifier INTEGER, capacity INTEGER)")
            database.executemany("INSERT INTO policy VALUES (?, ?, ?, ?)", [
                (world, a, b, 1 if truth(data[3], 4 * a + 2 * b + 1) else 3)
                for world, data in enumerate(cases) for a in (0, 1) for b in (0, 1)])
        with http_tool(path, preview=openapi_result) as http, mcp_tool(path, entrypoint=__file__) as mcp:
            tools = {"openapi": http, "mcp": mcp}
            workloads = {(protocol, cohort): [] for protocol in tools for cohort in ("balanced", "shifted")}
            active_workloads = {key: [] for key in workloads}
            tests = []
            reads = 0
            selected_probes = 0
            for world, (protocol, cohort, stage, _, seen, held) in enumerate(cases):
                _, execute, acquire, nested = tools[protocol]
                measurements = acquire("policy")
                reads += 1
                batch = 17 if active else None
                approved = [payload(world, index, nested, batch=batch) for index in seen]
                evidence = [(point_of(request, measurements), execute(request)) for request in approved]
                key = (protocol, cohort)
                if stage == "adapt":
                    workloads[key].append(likelihood(evidence))
                    if active:
                        controlled = [(point, result) for point, result in evidence if point % 2]
                        point = active_probe(controlled)
                        if point is not None:
                            result = execute(payload(world, point, nested, batch=batch))
                            controlled.append((point, result))
                            selected_probes += 1
                        assert len(controlled) <= len(evidence)
                        active_workloads[key].append(likelihood(controlled))
                else:
                    unseen = payload(world, held, nested, batch=batch)
                    assert point_of(unseen, None) is None
                    tests.append((world, key, evidence, held, unseen))
            priors = {key: fit_frequency(table) for key, table in workloads.items()}
            active_priors = {key: fit_frequency(table) for key, table in active_workloads.items()} if active else {}
            fixed = HypothesisMemory().eval().requires_grad_(False)
            fixed.prior.copy_(torch.tensor(PRIOR))
            uniform = HypothesisMemory().eval().requires_grad_(False)
            fitted = {}
            for arm, training in (("adapted", priors), ("active", active_priors)):
                for key, (prior, _) in training.items():
                    model = HypothesisMemory().eval().requires_grad_(False)
                    model.prior.copy_((prior / SIZE).log().float())
                    fitted[(arm, key)] = model
            rows = []
            for world, key, evidence, held, _ in tests:
                good, bad = evidence_masks(evidence)
                output = {}
                models = [("adapted", fitted["adapted", key]), ("fixed", fixed), ("uniform", uniform)]
                if active:
                    models.append(("active", fitted["active", key]))
                for name, model in models:
                    weights, valid = model.write(good, bad)
                    assert valid.any()
                    output[name] = model.read(weights, [held]).item()
                outcomes = fixed.expected[valid[0], held]
                agreed = int(outcomes[0]) if (outcomes == outcomes[0]).all() else None
                rows.append({"world": world, "cohort": "-".join(key), "consensus": agreed, "scores": output})
            descriptors = [FEATURES[trial[3]] for trial in tests]
            for arm in (("fixed", "adapted", "active") if active else ("fixed", "adapted")):
                scores = read_qwen(reader, descriptors, [row["scores"][arm] for row in rows])
                for row, descriptor, score in zip(rows, descriptors, scores, strict=True):
                    row["scores"][arm + "Qwen"] = score
                    row["scores"][arm + "Calibrated"] = invert(calibration, descriptor, score)
            for row, (_, (protocol, _), _, _, request) in zip(rows, tests, strict=True):
                row["actual"] = tools[protocol][1](request)
    return rows, priors, reads, active_priors, selected_probes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--active", action="store_true")
    args = parser.parse_args()
    started = monotonic()
    reader = PersistentRTM.load(args.checkpoint, args.weights, scope="hypothesis-adaptation-346", warmup=False)
    run = 347 if args.active else 346
    rows, priors, reads, active_priors, probes = trial(reader, run)
    summary = {}
    for key, (frequency, identifiable) in priors.items():
        name = "-".join(key)
        selection = [row for row in rows if row["cohort"] == name]
        summary[name] = {"prior": frequency.tolist(), "likelihoodFullRank": identifiable,
                         "brier": {arm: mean((row["scores"][arm] - row["actual"])**2 for row in selection)
                                   for arm in selection[0]["scores"]},
                         "consensus": sum(row["consensus"] is not None for row in selection),
                         "consensusWrong": sum(row["consensus"] is not None
                                               and int(row["scores"]["activeCalibrated" if args.active else
                                                                      "adaptedCalibrated"] >= .5) != row["actual"]
                                               for row in selection)}
        if args.active:
            frequency, identified = active_priors[key]
            summary[name].update(activePrior=frequency.tolist(), activeLikelihoodFullRank=identified)
    passed = True
    for label, result in summary.items():
        brier = result["brier"]
        candidate = brier["activeCalibrated" if args.active else "adaptedCalibrated"]
        differs = candidate - brier["adaptedCalibrated" if args.active else "fixedQwen"]
        passed = passed and result["consensusWrong"] == 0
        if label.endswith("-shifted"):
            passed = passed and differs <= (-.02 if args.active else -.03) and candidate - brier["uniform"] <= .02
        else:
            passed = passed and differs <= .02
    print(json.dumps({"run": run, "decision": "keep" if passed else "discard", "groups": summary,
                      "counts": {"adaptationWorlds": reads - len(rows), "holdoutWorlds": len(rows),
                                 "executions": reads * 4 + len(rows) + probes, "instrumentReads": reads,
                                 "extraDiscriminatingProbes": probes,
                                 "activeAdaptationBudget": 3 * (reads - len(rows)) + probes if args.active else None},
                      "rows": rows, "approvedCustomerCases": 0, "seconds": monotonic() - started}, indent=2))


if __name__ == "__main__":
    if "--stdio" in sys.argv:
        serve_mcp(Path(sys.argv[2]), execute=mcp_result)
    else:
        main()
