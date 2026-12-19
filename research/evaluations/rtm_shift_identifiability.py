"""Post-hoc upper-information diagnostic, never supplied to the deployed trial."""

import argparse
from collections import defaultdict
from itertools import product
from math import isclose, log2
from pathlib import Path
from statistics import fmean

import rtm_active_internal_memory as plan
import rtm_fresh_backbone_trial as fresh
import rtm_one_pair_trial as one
import rtm_product_revision_prospective as trial
import rtm_route_local_forecast as local
import torch
from rtm_current_relation import state_probabilities
from rtm_internal_readout import print_report

from rtm_model.revision_memory import RevisionWeights


def distribution(gate, path, known, group):
    family, change = divmod(group, 4)
    result = defaultdict(float)
    for mask in local.catalog()[gate][family]:
        mass = local.weight(gate, mask, path) if change != 3 else 1
        if change == 1:
            mask ^= 15
        elif change == 2:
            mask = trial.experiment.revision.transform(mask, (1, 0, 2, 3), 0)
        result[mask & known] += mass
    return {pattern: value / sum(result.values()) for pattern, value in result.items()}


def joint(gate, known, group):
    parts = [distribution(gate, path, k, group) for path, k in enumerate(known)]
    masses = {(a, b): p * q for (a, p), (b, q) in product(*[x.items() for x in parts])}
    assert isclose(sum(masses.values()), 1.0, abs_tol=1e-12)
    return masses


def divergence(a, b):
    total = 0.0
    for k in a.keys() | b.keys():
        left, right = a.get(k, 0.0), b.get(k, 0.0)
        for p in (left, right):
            if p > 0:
                total += 0.5 * p * log2(2 * p / (left + right))
    return total


def diagnose(archive, weights):
    status = state_probabilities(archive, weights)
    trial.select_fixture(705)
    scopes = archive["sealed"]["data"]["groups"]["705"]
    rows = list(one.verified_inputs(scopes, weights))
    table = []
    for i, scope in enumerate(scopes):
        group = scope["group"]
        start, stop, alternate = trial.excursion(trial.domain(scope["split"]), group)
        sections, probability = status[i]
        assert all(sections[start:stop] == 1)
        hits = probability[start:stop] >= 0.5
        evidence = []
        for pos in range(start, stop):
            gate, _, _, states = rows[i * 64 + pos][-1]
            known, actual = zip(*states, strict=True)
            old, new = [joint(gate, known, panel) for panel in (group, alternate)]
            assert new[actual] > 0
            evidence.append((divergence(old, new), old.get(actual, 0.0), new[actual]))
        impossible = [j for j, (_, p, _) in enumerate(evidence) if p == 0]
        log_ratio = None if impossible else sum(log2(q / p) for _, p, q in evidence)
        table.append(
            {
                "scope": scope["meta"]["name"],
                "detected": bool(hits.any()),
                "from": trial.experiment.PANELS[group],
                "to": trial.experiment.PANELS[alternate],
                "steps": len(evidence),
                "meanJsBits": fmean(v[0] for v in evidence),
                "nonDiscriminating": sum(v[0] < 1e-12 for v in evidence),
                "contradictions": len(impossible),
                "firstContradiction": impossible[0] if impossible else None,
                "finiteLog2LikelihoodRatio": log_ratio,
                "peakChange": float(max(probability[start:stop])),
            }
        )
    result = {}
    for label, detected in (("missed", False), ("detected", True)):
        subset = [v for v in table if v["detected"] == detected]
        if not subset:
            continue
        result[label] = {
            "scopes": len(subset),
            "meanJsBits": fmean(v["meanJsBits"] for v in subset),
            "hasContradiction": sum(v["contradictions"] > 0 for v in subset),
            "favorsChanged": sum(v["contradictions"] > 0 or v["finiteLog2LikelihoodRatio"] > 0 for v in subset),
            "identicalDistributions": sum(v["nonDiscriminating"] == v["steps"] for v in subset),
        }
    return {"run": 708, "seal": archive["seal"], "summary": result, "scopes": table}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print_report(diagnose(fresh.read(args.data), RevisionWeights.load(plan.WEIGHTS)))
