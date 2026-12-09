import argparse
import json
from pathlib import Path
from statistics import median
from time import monotonic

import torch
from torch.nn.functional import pad

from m4_fit_torch import projected_fit
from track_b_role_readout import RESEARCH, read_roles, serialize_slots, slot_fixture
from two_mode_factorized import brier, initial, probabilities, verify_or_print
from two_mode_query_completion import complete_query, exact_distribution, training_counts


ARMS = ("bilinear", "queryTable", "completion")


def fit_readout(start, signal, counts, seen, arm, *, anchor_interaction=False):
    def constrain(params):
        return torch.cat((params[:7], params.new_ones(1), params[8:])) if anchor_interaction else params

    def loss(params):
        params = constrain(params)
        p = probabilities(params, signal, arm)[:, seen]
        return -(counts * p.log()).sum() / 3072 + 0.00005 * params.square().mean()

    return projected_fit(constrain(start), {"forward": 1, "gradient": 2}, 5504, loss)


def fit_and_score(seed, signal, counts, held, laws):
    seen = [q for q in range(4) if q != held]
    counts = counts[:, seen]
    assert counts.shape == (16, 3, 2) and counts.sum() == 3072
    fits = {arm: fit_readout(initial(seed), signal["clean"], counts, seen, arm) for arm in ARMS[:2]}

    joint, table = (torch.tensor(fits[arm]["params"], dtype=torch.float64) for arm in ARMS[:2])
    completed, denominator, gain = complete_query(table, held)
    models = {"bilinear": joint, "queryTable": table, "completion": completed}
    forecasts = {arm: {state: probabilities(params, vector, "bilinear" if arm == "bilinear" else "queryTable")
                       for state, vector in signal.items()} for arm, params in models.items()}
    correction = {}
    for arm, states in forecasts.items():
        if arm == "completion":
            assert torch.equal(states["clean"][:, seen], forecasts["queryTable"]["clean"][:, seen])
        correction[arm] = {state: (states["clean"][:, held] - states[state][:, held]).abs().max().item()
                           for state in ("restored", "retry")}
    scores = [{arm: {state: brier(p[:, held], law) for state, p in by_state.items()}
               for arm, by_state in forecasts.items()} for law in laws]
    return {"seed": seed, "denominator": denominator, "gain": gain, "scores": scores, "correction": correction,
            "training": {arm: fit["training"] for arm, fit in fits.items()}}


def experiment():
    started = monotonic()
    fixture = slot_fixture()
    archive = json.loads((RESEARCH / "results/rtm-autoresearch-099.json").read_text())
    assert fixture["trainingDigest"] == archive["trainingDigest"]
    old_count = pad(torch.tensor(fixture["counts"], dtype=torch.float64)[..., [0, 4]], (0, 0, 0, 1))
    old_laws = [torch.tensor(row["weights"], dtype=torch.float64) for row in fixture["distributions"]]
    cases = [{"held": 3, "digest": fixture["trainingDigest"], "counts": old_count, "laws": old_laws}]
    patterns = [[n >> i & 1 for i in range(4)] for n in range(16)]
    for held, (mask, rates) in enumerate(((1, (1, 2, 1)), (3, (2, 1, 2)), (2, (1, 3, 1)), (0, (3, 1, 2)))):
        counts, digest = training_counts(held, mask, rates, "rtm/two-mode/100/data")
        conditions = [list(rates), [rate + 1 for rate in rates]]
        laws = [exact_distribution(held, mask, noise, patterns)[0] for noise in conditions]
        cases.append({"held": held, "digest": digest, "counts": counts, "laws": laws, "noiseSixteenths": conditions})
    worlds = [{key: value for key, value in case.items() if key not in ("counts", "laws")} | {"runs": []} for case in cases]

    for slot_case in fixture["cases"]:
        published = json.loads(serialize_slots(slot_case, fixture["shapes"], fixture["constants"]))
        signal = {state: read_roles(slots, "roleAware") for state, slots in published.items()}
        seed = slot_case["seed"]
        for world, case in zip(worlds, cases, strict=True):
            world["runs"].append(fit_and_score(seed, signal, case["counts"], case["held"], case["laws"]))

    def clean(run, i, arm):
        return run["scores"][i][arm]["clean"]

    for i, split in enumerate(archive["splits"]):
        expected = {row["seed"]: row["clean"] for row in split["runs"] if row["arm"] == "roleAware"}
        for row in worlds[0]["runs"]:
            assert abs(clean(row, i, "bilinear") - expected[row["seed"]]) <= 1e-8

    original = all(clean(run, i, "completion") - clean(run, i, "bilinear") <= (-0.05 if run["seed"] == 11 else 0.02)
                   for run in worlds[0]["runs"] for i in range(2))
    summary = {}
    for arm in ARMS:
        ordered = [[clean(run, i, arm) for world in worlds[1:] for run in world["runs"]] for i in range(2)]
        scores = ordered[0] + ordered[1]
        summary[arm] = {"aboveHalf": sum(value > 0.5 for value in scores), "max": max(scores),
                        "medians": [median(values) for values in ordered]}
    candidate, baseline = summary["completion"], summary["bilinear"]
    fresh = (candidate["aboveHalf"] <= baseline["aboveHalf"] and candidate["max"] - baseline["max"] <= 0.02
             and all(a - b <= 0.02 for a, b in zip(candidate["medians"], baseline["medians"], strict=True)))
    repaired = all(max(errors.values()) <= 1e-6 for world in worlds for run in world["runs"] for errors in run["correction"].values())
    assert monotonic() - started <= 120
    return {"run": "100", "keepCompletion": original and fresh and repaired, "passesOriginal": original,
            "passesFresh": fresh, "passesCorrection": repaired, "freshSummary": summary,
            "original099": worlds[0], "freshWorlds": worlds[1:]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    verify_or_print(experiment(), parser.parse_args().verify)
