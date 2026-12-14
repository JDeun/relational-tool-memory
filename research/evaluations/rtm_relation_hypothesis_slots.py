"""Learn a prior over revisable hypothesis slots and test with actual SQLite evidence."""

import argparse
from contextlib import closing
import json
from math import log
from pathlib import Path
from random import Random
import sqlite3
from statistics import mean
from time import monotonic

import torch
from torch import nn
from torch.nn import functional as F

from rtm_model.qwen import PersistentRTM
from rtm_relation_role_training import FAMILIES, FEATURES, episode, initialize, run_tool, truth


MASKS = tuple(mask for family in FAMILIES.values() for mask in family)


class HypothesisMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior = nn.Parameter(torch.zeros(len(FAMILIES)))
        self.register_buffer("family", torch.tensor([i for i, values in enumerate(FAMILIES.values()) for _ in values]))
        self.register_buffer("expected", torch.tensor([[truth(mask, i) for i in range(len(FEATURES))] for mask in MASKS],
                                                       dtype=torch.bool))

    def write(self, accepted, rejected):
        invalid = (accepted[:, None] & self.expected) | (rejected[:, None] & ~self.expected)
        support = ~invalid.any(-1)
        # Normalizing after shifting avoids underflow even when all supported slots have small prior mass.
        logits = self.prior[self.family].expand(len(accepted), -1)
        logits = logits.masked_fill(~support, -torch.inf)
        available = support.any(-1, keepdim=True)
        normalizer = torch.logsumexp(torch.where(available, logits, 0), dim=-1, keepdim=True)
        return (logits - normalizer).exp(), support

    def read(self, weights, indices):
        outcomes = self.expected.T[indices]
        probabilities = (weights * outcomes).sum(-1)
        return probabilities.clamp(0, 1)


def evidence_masks(records):
    accepted = torch.zeros(1, len(FEATURES), dtype=torch.bool)
    rejected = torch.zeros_like(accepted)
    for point, outcome in records:
        (rejected if outcome else accepted)[0, point] = True
    return accepted, rejected


def train():
    rng = Random("rtm/344/fresh-calibration/training")
    memory = HypothesisMemory()
    families = tuple(FAMILIES.values())
    accepted, rejected, queries, outcomes = [], [], [], []
    for i in range(4800):
        mask, seen, query, _ = episode(rng, families[i % len(families)])
        good, bad = evidence_masks((point, truth(mask, point)) for point in seen)
        accepted.append(good)
        rejected.append(bad)
        queries.append(query)
        outcomes.append(truth(mask, query))
    good, bad, queries, targets = torch.cat(accepted), torch.cat(rejected), torch.tensor(queries), torch.tensor(outcomes).float()
    optimizer = torch.optim.Adam(memory.parameters(), lr=.03)
    history = []
    for step in range(240):
        optimizer.zero_grad(set_to_none=True)
        weights, _ = memory.write(good, bad)
        probability = memory.read(weights, queries)
        loss = F.binary_cross_entropy(probability.clamp(1e-6, 1 - 1e-6), targets)
        loss.backward()
        optimizer.step()
        if step in (0, 79, 159, 239):
            history.append(loss.item())
    return memory.eval().requires_grad_(False), history


@torch.no_grad()
def replay(memory):
    point = 1
    clean, compatible = memory.write(*evidence_masks(((point, 0), (3, 1))))
    amended, remaining = memory.write(*evidence_masks(((point, 1), (3, 1))))
    restored, _ = memory.write(*evidence_masks(((3, 1), (point, 0))))
    absent, unsupported = memory.write(*evidence_masks(((point, 0), (point, 1))))
    assert not torch.equal(clean, amended) and not torch.equal(compatible, remaining)
    assert torch.equal(clean, restored) and not unsupported.any() and torch.count_nonzero(absent) == 0
    assert torch.count_nonzero(clean[:, ~compatible[0]]) == 0
    return {"exactCorrectionReplay": True, "unsupportedConflict": True, "disallowedWeightExactlyZero": True}


@torch.no_grad()
def physical(models, reader):
    rows, hidden = [], []
    rng = Random("rtm/344/native-holdout/new-episodes")
    with closing(sqlite3.connect(":memory:")) as database:
        database.execute("CREATE TABLE policy(routing INTEGER, override INTEGER, ceiling INTEGER)")
        database.execute("CREATE TABLE preview(requested INTEGER, ceiling INTEGER, theme INTEGER, CHECK(requested <= ceiling))")
        for family, masks in FAMILIES.items():
            for index in range(64):
                mask, seen, query, _ = episode(rng, masks)
                initialize(database, mask)
                evidence = [(point, run_tool(database, point)) for point in seen]
                good, bad = evidence_masks(evidence)
                estimates = {}
                for name, model in models.items():
                    weights, support = model.write(good, bad)
                    assert support.any()
                    assert not weights[~support].any()
                    estimates[name] = model.read(weights, [query]).item()
                a, b = FEATURES[query][4:6]
                support_outcomes = models["learned"].expected[support[0], query]
                consensus = int(support_outcomes[0]) if bool((support_outcomes == support_outcomes[0]).all()) else None
                rows.append({"family": family, "episode": index, "context": (a, b), "query": query,
                             "estimates": estimates, "consensus": consensus})
                hidden.append(mask)
    # Complete the frozen readout before accessing any held outcome.
    unique = tuple(dict.fromkeys((row["query"], row["estimates"]["learned"]) for row in rows))
    queries = torch.tensor([FEATURES[i] for i, _ in unique], dtype=torch.float32)
    values = torch.tensor([p for _, p in unique])
    qwen = dict(zip(unique, reader.read_qwen(queries, values).tolist(), strict=True))
    with closing(sqlite3.connect(":memory:")) as database:
        database.execute("CREATE TABLE policy(routing INTEGER, override INTEGER, ceiling INTEGER)")
        database.execute("CREATE TABLE preview(requested INTEGER, ceiling INTEGER, theme INTEGER, CHECK(requested <= ceiling))")
        for row, mask in zip(rows, hidden, strict=True):
            row["estimates"]["learnedQwen"] = qwen[row["query"], row["estimates"]["learned"]]
            initialize(database, mask)
            row["actual"] = run_tool(database, row["query"])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    torch.set_num_threads(4)
    learned, trace = train()
    oracle = HypothesisMemory().eval().requires_grad_(False)
    with torch.no_grad():
        oracle.prior.copy_(torch.tensor([-log(len(family)) for family in FAMILIES.values()]))
    decoder = PersistentRTM.load(args.checkpoint, args.weights, scope="hypothesis-slots-344", warmup=False)
    replayed = replay(learned)
    models = {"learned": learned, "uniform": HypothesisMemory().eval().requires_grad_(False), "oracle": oracle}
    rows = physical(models, decoder)
    cohorts = {family: [row for row in rows if row["family"] == family] for family in FAMILIES}
    reports = {family: {arm: mean((row["estimates"][arm] - row["actual"])**2 for row in cohort)
                       for arm in rows[0]["estimates"]} for family, cohort in {**cohorts, "all": rows}.items()}
    certified = [row for row in rows if row["consensus"] is not None]
    inversion = sum(int(row["estimates"]["learnedQwen"] >= .5) != row["consensus"] for row in certified)
    overall = reports["all"]
    passed = (overall["uniform"] - overall["learnedQwen"] >= .01
              and overall["learnedQwen"] - overall["oracle"] <= .01 and inversion == 0
              and all(reports[family]["learnedQwen"] - reports[family]["oracle"] <= .03 for family in FAMILIES))
    print(json.dumps({"run": 344, "decision": "keep" if passed else "discard", "reports": reports,
                      "logPrior": dict(zip(FAMILIES, learned.prior.tolist(), strict=True)), "loss": trace,
                      "consensus": len(certified), "inversions": inversion, "replay": replayed, "rows": rows,
                      "toolCalls": len(rows) * 5, "actualInterventions": len(rows) * 2,
                      "seconds": monotonic() - started, "approvedCustomerCases": 0}, indent=2))


if __name__ == "__main__":
    main()
