import argparse
import json
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from track_b_query_completion import fit_readout
from track_b_role_readout import RESEARCH, read_roles, serialize_slots, slot_fixture
from two_mode_factorized import brier, initial, probabilities, verify_or_print
from two_mode_query_completion import complete_query, exact_distribution, training_counts


ARMS = ("hash", "moment")
OLD_WORLDS = ((1, (1, 2, 1)), (3, (2, 1, 2)), (2, (1, 3, 1)), (0, (3, 1, 2)))
NEW_WORLDS = ((3, (2, 3, 1)), (1, (2, 2, 3)), (0, (3, 1, 2)), (2, (1, 2, 3)))


def moment_initial(start, signs, counts, seen):
    mass = counts.sum(dim=(0, 2))
    assert (mass > 0).all()
    contrast = counts[..., 1] - counts[..., 0]
    moments = torch.einsum("ni,nj,nq->qij", signs[:, 0], signs[:, 1], contrast) / mass[:, None, None]
    index = moments.square().sum(dim=(1, 2)).argmax().item()
    left, singular, right = torch.linalg.svd(moments[index], full_matrices=False)
    axes = torch.stack((left[:, 0], right[0]))
    original = start[:4].reshape(2, 2)
    orientation = (axes * original).sum(dim=1)
    canonical = axes.gather(1, axes.abs().argmax(dim=1, keepdim=True)).squeeze(1)
    axes = axes * torch.where(orientation == 0, canonical, orientation).sign()[:, None]
    candidate = start.clone()
    if singular[0] > 0:
        candidate[:4] = (axes * original.norm(dim=1, keepdim=True)).flatten()
    assert torch.allclose(candidate[:4].reshape(2, 2).norm(dim=1), original.norm(dim=1), atol=1e-12, rtol=0)
    return candidate, {"query": seen[index], "singularValues": singular.tolist()}


def score_completed(start, signals, counts, seen, held, laws, *, anchor_interaction=False):
    fit = fit_readout(start, signals["clean"], counts, seen, "queryTable", anchor_interaction=anchor_interaction)
    table = torch.tensor(fit["params"], dtype=torch.float64)
    if anchor_interaction:
        assert table[7] == 1
    completed, denominator, gain = complete_query(table, held)
    clean = probabilities(completed, signals["clean"], "queryTable")
    assert torch.equal(clean[:, seen], probabilities(table, signals["clean"], "queryTable")[:, seen])
    predictions = {state: probabilities(completed, signal, "queryTable")[:, held] for state, signal in signals.items()}
    errors = {state: (predictions["clean"] - predictions[state]).abs().max().item() for state in ("restored", "retry")}
    scores = [{state: brier(p, law) for state, p in predictions.items()} for law in laws]
    return {"training": fit["training"], "scores": scores, "correction": errors, "denominator": denominator, "gain": gain}


def evaluate(seed, signals, counts, held, laws):
    seen = [q for q in range(4) if q != held]
    counts = counts[:, seen]
    assert counts.shape == (16, 3, 2) and counts.sum() == 3072
    baseline = initial(seed)
    informed, moment = moment_initial(baseline, signals["clean"], counts, seen)
    results = {arm: score_completed(start, signals, counts, seen, held, laws)
               for arm, start in zip(ARMS, (baseline, informed), strict=True)}
    return {"seed": seed, "initializer": moment, **results}


def cohort(fixture, name, configurations, domain, evaluate_world=evaluate):
    worlds = []
    patterns = [[n >> i & 1 for i in range(4)] for n in range(16)]
    for held, (mask, rates) in enumerate(configurations):
        counts, digest = training_counts(held, mask, rates, domain)
        conditions = [list(rates), [rate + 1 for rate in rates]]
        laws = [exact_distribution(held, mask, noise, patterns)[0] for noise in conditions]
        runs = [evaluate_world(seed, signal, counts, held, laws) for seed, signal in fixture.items()]
        worlds.append({"cohort": name, "held": held, "mask": mask, "trainDigest": digest,
                       "noiseSixteenths": conditions, "runs": runs})
    return worlds


def summary(worlds, arms=ARMS):
    result = {}
    for arm in arms:
        series = [[run[arm]["scores"][i]["clean"] for world in worlds for run in world["runs"]] for i in range(2)]
        scores = series[0] + series[1]
        result[arm] = {"aboveHalf": sum(score > 0.5 for score in scores), "max": max(scores),
                       "medians": [median(values) for values in series]}
    return result


def role_signals(fixture):
    signals = {}
    for case in fixture["cases"]:
        published = json.loads(serialize_slots(case, fixture["shapes"], fixture["constants"]))
        signals[case["seed"]] = {state: read_roles(slots, "roleAware") for state, slots in published.items()}
    return signals


def experiment():
    started = monotonic()
    signals = role_signals(slot_fixture())
    archive = json.loads((RESEARCH / "results/rtm-autoresearch-100.json").read_text())

    previous = cohort(signals, "100", OLD_WORLDS, "rtm/two-mode/100/data")
    fresh = cohort(signals, "101", NEW_WORLDS, "rtm/two-mode/101/data")
    previous_deltas = []
    for world, expected_world in zip(previous, archive["freshWorlds"], strict=True):
        assert world["trainDigest"] == expected_world["digest"]
        for run, expected in zip(world["runs"], expected_world["runs"], strict=True):
            assert run["seed"] == expected["seed"]
            for before, after, row in zip(run["hash"]["scores"], run["moment"]["scores"], expected["scores"], strict=True):
                assert abs(before["clean"] - row["completion"]["clean"]) <= 1e-8
                previous_deltas.append((before["clean"], after["clean"]))
    assert sum(before > 0.5 for before, _ in previous_deltas) == 6
    old_gate = all(after - before <= (-0.015 if before > 0.5 else 0.02) for before, after in previous_deltas)
    old_summary, fresh_summary = summary(previous), summary(fresh)
    candidate, baseline = fresh_summary["moment"], fresh_summary["hash"]
    fresh_gate = (candidate["max"] <= 0.5 and
                  all(a - b <= 0.02 for a, b in zip(candidate["medians"], baseline["medians"], strict=True)))
    repaired = all(max(run[arm]["correction"].values()) <= 1e-6 for world in previous + fresh for run in world["runs"] for arm in ARMS)
    assert monotonic() - started <= 120
    return {"run": "101", "keepMoment": old_gate and fresh_gate and repaired, "passesPrevious": old_gate,
            "passesFresh": fresh_gate, "passesCorrection": repaired, "previousSummary": old_summary,
            "freshSummary": fresh_summary, "previousWorlds": previous, "freshWorlds": fresh}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    verify_or_print(experiment(), parser.parse_args().verify)
