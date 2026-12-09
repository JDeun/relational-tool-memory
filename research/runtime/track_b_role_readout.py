import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
from time import monotonic

import torch
from torch.nn import functional as F

from m4_fit_torch import projected_fit
from rtm_forward import affine, features, persistent_state, slot_contributions
from two_mode_factorized import brier, initial, probabilities, verify_or_print


STATES = ("clean", "dirty", "restored", "retry")
ARMS = ("roleAware", "pooledDirections")
RESEARCH = Path(__file__).resolve().parents[1]


def slot_fixture():
    source = RESEARCH / "reference/track-b-role-fixture.mjs"
    return json.loads(subprocess.check_output(["node", str(source)], timeout=120))


def slot_table(weights, bank, constants):
    rows, slots = bank["rows"], bank["slots"]
    categories = torch.tensor([row["x"] for row in rows])
    mass = torch.tensor([row["w"] for row in rows], dtype=torch.float64)
    assert (categories[:, :2] >= 2).all() and all(row["y"] in (0, 4) for row in rows)
    role = 2 * (categories[:, 0] - 2) + categories[:, 1] - 2
    outcome = torch.tensor([row["y"] // 4 for row in rows])
    indexed = F.one_hot(2 * role + outcome, num_classes=8).to(mass.dtype)
    table = weights["emb"].reshape(constants["J"], constants["V"][0], constants["d"])
    embedding, _, inputs = features(table, categories)
    keys = affine(weights["Wk"], inputs, constants["M"]).tanh()
    totals = torch.stack([contribution @ indexed[members] for _, members, contribution in
                          slot_contributions(weights, embedding, keys, mass, rows, slots, constants)])
    # Compare the role table's marginal masses to the frozen writer's output.
    values = F.one_hot(outcome * 4, num_classes=constants["M"]).to(mass.dtype)
    _, original, counts = persistent_state(weights, embedding, keys, values, mass, rows, slots, constants)
    by_role = totals.reshape(-1, 4, 2)
    assert torch.allclose(by_role.sum(dim=1), original[:len(slots), [0, 4]], atol=1e-12, rtol=0)
    assert torch.allclose(totals.sum(dim=1), counts[:len(slots)], atol=1e-12, rtol=0)
    return by_role.tolist()


def read_roles(published, arm):
    vectors = torch.stack([torch.tensor(slots, dtype=torch.float64).sum(dim=0) for slots in published])
    signed = (vectors[..., 1] - vectors[..., 0]).reshape(-1, 2, 2)
    if arm == "pooledDirections":
        signed = signed.mean(dim=2, keepdim=True).expand(-1, -1, 2)
    return signed


def serialize_slots(case, shapes, constants):
    params = torch.tensor(case["params"], dtype=torch.float64)
    weights = dict(zip((name for name, _ in shapes), params.split([size for _, size in shapes]), strict=True))
    return json.dumps({state: [slot_table(weights, bank[state], constants) for bank in case["banks"]] for state in STATES})


def experiment():
    started = monotonic()
    fixture = slot_fixture()
    old, raw = (json.loads((RESEARCH / f"results/rtm-autoresearch-{run}.json").read_text()) for run in ("093", "094"))
    assert fixture["trainingDigest"] == old["trainingDigest"] == raw["trainingDigest"]
    counts = torch.tensor(fixture["counts"], dtype=torch.float64)[..., [0, 4]]
    assert counts.shape == (16, 3, 2) and counts.sum() == 3072
    distributions = fixture["distributions"]
    splits = []
    for i, distribution in enumerate(distributions):
        noise = distribution["noise"]
        assert noise == old["splits"][i]["noise"] == raw["splits"][i]["noise"]
        splits.append({"noise": noise, "trackB093": old["splits"][i]["B"],
                       "raw094": raw["splits"][i]["bilinear"], "runs": []})

    training, structures = [], []
    shapes, constants = fixture["shapes"], fixture["constants"]
    for case in fixture["cases"]:
        seed, banks = case["seed"], case["banks"]
        serialized = serialize_slots(case, shapes, constants)
        published = json.loads(serialized)
        structures.append({"seed": seed, "writes": len(STATES) * len(banks),
                           "slots": {state: [len(slots) for slots in published[state]] for state in STATES}})
        for arm in ARMS:
            signals = {state: read_roles(published[state], arm) for state in STATES}

            def loss(readout):
                p = probabilities(readout, signals["clean"], "bilinear")[:, :3]
                return -(counts * p.log()).sum() / 3072 + 0.00005 * readout.square().mean()

            fit = projected_fit(initial(seed), {"forward": 1, "gradient": 2}, 5504, loss)
            training.append({"seed": seed, "arm": arm, **fit["training"]})
            readout = torch.tensor(fit["params"], dtype=torch.float64)
            predictions = {state: probabilities(readout, signals[state], "bilinear")[:, 3] for state in STATES}
            repair = (predictions["clean"] - predictions["restored"]).abs().max().item()
            retry = (predictions["clean"] - predictions["retry"]).abs().max().item()
            for result, distribution in zip(splits, distributions, strict=True):
                law = torch.tensor(distribution["weights"], dtype=torch.float64)
                assert law.sum() == 1
                scores = {state: brier(p, law) for state, p in predictions.items()}
                result["runs"].append({"seed": seed, "arm": arm, **scores, "repairError": repair, "retryError": retry})
        assert json.dumps(published) == serialized

    for row in splits:
        for arm in ARMS:
            runs = [run for run in row["runs"] if run["arm"] == arm]
            row[arm] = {state: median(run[state] for run in runs) for state in STATES}
    keep = all(row["pooledDirections"]["clean"] - row["roleAware"]["clean"] >= 0.05
               and row["roleAware"]["clean"] - row["raw094"] <= 0.02
               and row["roleAware"]["dirty"] - row["roleAware"]["restored"] >= 0.05
               and all(run["repairError"] <= 1e-6 for run in row["runs"] if run["arm"] == "roleAware") for row in splits)
    assert monotonic() - started <= 120
    return {"run": "099", "trainingDigest": fixture["trainingDigest"], "keepRoleAware": keep,
            "splits": splits, "structures": structures, "training": training}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    verify_or_print(experiment(), parser.parse_args().verify)
