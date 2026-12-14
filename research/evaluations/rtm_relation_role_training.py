"""Retrain a role-invariant relation writer against an exact causal control."""

import argparse
from contextlib import closing
from itertools import product
import json
from pathlib import Path
from random import Random
import sqlite3
from statistics import mean
from time import monotonic

import torch
from torch.nn import functional as F

from rtm_directional_relation_write import DirectionalMemory
from rtm_model.memory import CAPABILITIES, Observation
from rtm_model.qwen import PersistentRTM


CONTEXTS = tuple(product((0, 1), repeat=2))
FEATURES = tuple((1, 0, 0, 0, a, b, unsafe) for a, b in CONTEXTS for unsafe in (0, 1))
FAMILIES = {"one-context": (3, 5, 10, 12), "conjunction": (1, 2, 4, 7, 8, 11, 13, 14), "exclusive": (6, 9)}
SEED = 34311


def truth(mask, i):
    return (mask >> (i // 2)) & (i % 2)


def episode(rng, family):
    mask = rng.choice(family)
    held = rng.randrange(len(CONTEXTS))
    source = (held + rng.randrange(1, len(CONTEXTS))) % len(CONTEXTS)
    seed = 2 * source + 1
    clean = 2 * source
    proposals = sorted(set(range(4)) - {held, source})
    # At most one controllable bit changes from a point with an existing receipt.
    path, anchors = [], {source}
    while proposals:
        point = next(i for i in proposals if any((i ^ previous) in (1, 2) for previous in anchors))
        path.append(2 * point + 1)
        anchors.add(point)
        proposals.remove(point)
    roles = {clean: "bootstrap", seed: "bootstrap", path[0]: "first-worker", path[1]: "second-worker"}
    return mask, (clean, seed, *path), 2 * held + 1, roles


def training(device):
    rng = Random(f"rtm/343/train/{SEED}")
    families = tuple(FAMILIES.values())
    episodes = [episode(rng, families[index % len(families)]) for index in range(3600)]
    rows, groups, labels, targets = [], [], [], []
    for mask, used, held, roles in episodes:
        source_ids = {name: i for i, name in enumerate(sorted(set(roles.values())))}
        rows.append([1 / sum(group == roles[i] for group in roles.values()) if i in used else 0
                     for i in range(len(FEATURES))])
        groups.append([source_ids[roles[i]] if i in roles else -1 for i in range(len(FEATURES))])
        labels.append([truth(mask, i) for i in range(len(FEATURES))])
        targets.append(held)
    return (torch.tensor(rows, dtype=torch.float32, device=device), torch.tensor(groups, device=device),
            torch.tensor(labels, dtype=torch.float32, device=device), torch.tensor(targets, device=device))


def fit(device, dataset, *, signed):
    torch.manual_seed(SEED)
    mass, groups, labels, targets = dataset
    memory = DirectionalMemory(relational=True, directional=signed).to(device)
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(memory.parameters(), lr=.003)
    vectors = torch.tensor(FEATURES, dtype=torch.float32, device=device).expand(64, -1, -1)
    steps = []
    for step in range(600):
        row = torch.randint(len(labels), (len(vectors),), generator=rng).to(device)
        target = targets[row].unsqueeze(-1)
        query = vectors.gather(1, target.unsqueeze(-1).expand(-1, 1, vectors.shape[-1]))
        prediction = memory(vectors, labels[row], mass[row], groups[row], query)
        loss = F.binary_cross_entropy_with_logits(prediction, labels[row].gather(1, target))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (0, 149, 299, 449, 599):
            steps.append(float(loss.detach()))
    assert all(torch.isfinite(param).all() for param in memory.parameters())
    return memory.cpu().eval().requires_grad_(False), steps


def initialize(database, mask):
    database.execute("DELETE FROM policy")
    database.executemany("INSERT INTO policy VALUES (?, ?, ?)", [
        (a, b, 1 if truth(mask, 2 * i + 1) else 3) for i, (a, b) in enumerate(CONTEXTS)])


def run_tool(database, i, theme=0):
    a, b, bad = FEATURES[i][CAPABILITIES:]
    try:
        with database:
            database.execute("DELETE FROM preview")
            database.execute("INSERT INTO preview SELECT ?, ceiling, ? FROM policy WHERE routing=? AND override=?",
                             (2 * bad, theme, a, b))
    except sqlite3.IntegrityError as error:
        assert "requested <= ceiling" in str(error)
        return 1
    assert database.execute("SELECT COUNT(*) FROM preview").fetchone()[0] == 1
    return 0


def direct(observations, held):
    eligible = [(mask, 1 / len(family)) for family in FAMILIES.values() for mask in family
                if all(truth(mask, point) == value for point, value in observations.items())]
    assert eligible
    return sum(weight * truth(mask, held) for mask, weight in eligible) / sum(weight for _, weight in eligible)


def collect(models):
    rng = Random("rtm/343/native-heldout/first")
    records = []
    with closing(sqlite3.connect(":memory:")) as database:
        database.execute("CREATE TABLE policy(routing INTEGER, override INTEGER, ceiling INTEGER)")
        database.execute("CREATE TABLE preview(requested INTEGER, ceiling INTEGER, theme INTEGER, CHECK(requested <= ceiling))")
        for family, candidates in FAMILIES.items():
            for index in range(48):
                mask, used, held, groups = episode(rng, candidates)
                initialize(database, mask)
                observed = {point: run_tool(database, point) for point in used}
                assert run_tool(database, used[0], theme=1) == observed[used[0]]
                history = [Observation(f"receipt-{point}", groups[point], FEATURES[point], value,
                                       "intervention" if offset >= 2 else "observation")
                           for offset, (point, value) in enumerate(observed.items())]
                estimates = {"direct": direct(observed, held)}
                for name, memory in models.items():
                    memory.replace_observations(history)
                    with torch.inference_mode():
                        _, score, _ = memory.scores((FEATURES[held],))
                    estimates[name] = score.item()
                label = run_tool(database, held)
                assert label == truth(mask, held)
                records.append({"family": family, "episode": index, "query": FEATURES[held], "actual": label,
                                "estimates": estimates})
    return records


def decode(model, records, branches):
    for branch in branches:
        for offset in range(0, len(records), 24):
            group = records[offset:offset + 24]
            queries = torch.tensor([row["query"] for row in group], dtype=torch.float32)
            values = torch.tensor([row["estimates"][branch] for row in group])
            with torch.inference_mode():
                decisions = model.read_qwen(queries, values).tolist()
            for row, value in zip(group, decisions, strict=True):
                row["estimates"][f"{branch}Qwen"] = value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    start = monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    original = PersistentRTM.load(args.checkpoint, args.weights, scope="role-invariant-343", warmup=False)
    data = training(device)
    signed, signed_loss = fit(device, data, signed=True)
    ablated, ablated_loss = fit(device, data, signed=False)
    models = {"signed": signed, "unsigned": ablated, "frozen": original.memory}
    rows = collect(models)
    decode(original, rows, models)
    cohorts = {family: [row for row in rows if row["family"] == family] for family in FAMILIES}
    cohorts["all"] = rows
    scores = {family: {arm: mean((row["estimates"][arm] - row["actual"])**2 for row in selected)
                       for arm in rows[0]["estimates"]} for family, selected in cohorts.items()}
    all_scores = scores["all"]
    passed = (all_scores["unsignedQwen"] - all_scores["signedQwen"] >= .01
              and all_scores["signedQwen"] - all_scores["direct"] <= .02
              and all(scores[family]["signedQwen"] - scores[family]["direct"] <= .03 for family in FAMILIES))
    print(json.dumps({"run": 343, "decision": "keep" if passed else "discard", "reports": scores, "rows": rows,
                      "toolCalls": len(rows) * 6, "actualInterventions": len(rows) * 2, "device": str(device),
                      "trainingLoss": {"signed": signed_loss, "unsigned": ablated_loss},
                      "parametersPerArm": sum(p.numel() for p in signed.parameters()),
                      "seconds": monotonic() - start, "approvedCustomerCases": 0}, indent=2))


if __name__ == "__main__":
    main()
