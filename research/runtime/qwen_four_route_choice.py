import argparse
import hashlib
from itertools import combinations, permutations, product
import json
from pathlib import Path

import torch

from qwen_route_policy import STATES, dataset, measure, route_estimates
from qwen_tie_anchors import DOMAIN as TRAIN_REFERENCE, anchor_table, inference_keys, offset, tie_inputs
from track_b_hidden_stage_revision import episode_data
from track_b_known_input_calibration import PRIMARY, control_params, control_stats
from track_b_moment_initialization import role_signals
from track_b_probe_provenance import EARLY, episodes
from track_b_role_readout import RESEARCH, slot_fixture
from two_mode_factorized import verify_or_print


DOMAIN = "rtm/hidden-stage-revision/118"
STYLE = "prospective"
PAIRS = tuple(combinations(range(4), 2))
ORDERS = tuple(permutations(range(4)))
METHODS = ("adapter", "text")


def fresh_cases(domain=DOMAIN, count=20):
    archive = json.loads((RESEARCH / "results/rtm-autoresearch-107.json").read_text())
    fit = next(row for row in archive["fits"] if row["seed"] == 23 and row["method"] == "perStage")
    kernel = -role_signals(slot_fixture())[23]["clean"][0]
    cases, results = {}, {}
    for split, hazard, late, separate, cross_shared in PRIMARY:
        support, support_meta, _ = episodes(f"{split}-cal", hazard, late, separate, cross_shared,
                                            support_only=True, domain=domain, control_rates=late)
        rows, eval_meta, same = [], {}, []
        distinct = count * separate // 1024
        for context, length in (("split", distinct), ("shared", count - distinct)):
            if length == 0:
                continue
            shared = context == "shared"
            batch, eval_meta[context] = episode_data(f"{split}-eval-{context}", length, EARLY, hazard, domain=domain, late_rates=late,
                                                     paired=True, shared_current_error=shared or cross_shared, all_routes=True)
            rows.extend(batch)
            same.extend([shared] * length)
        assert all(row["query"] == (0, 1, 2, 3) and sum(row["target"]) == 3 for row in rows)
        inputs = route_estimates(rows, STATES, torch.tensor(same), control_params(fit, control_stats(support))[0], kernel)
        assert torch.equal(inputs["clean"], inputs["restored"])
        costs = torch.zeros((len(rows), 4), dtype=torch.int64)
        for i in range(len(rows)):
            costs[i, list(PAIRS[i % len(PAIRS)])] = 250
        actual = (1 - torch.tensor([row["target"] for row in rows])) * 1000 - costs
        digest = hashlib.sha256(json.dumps({key: value.tolist() for key, value in inputs.items()},
                                           separators=(",", ":")).encode()).hexdigest()
        cases[split] = inputs, costs, actual
        results[split] = {"support": support_meta, "routes": eval_meta, "routeEvidence": digest}
    return cases, results


def pair_key(evidence, costs, x, y):
    difference = costs[x] - costs[y]
    assert difference in (-250, 0, 250)
    fee = 0 if difference == 0 else (1 if difference > 0 else 2)
    return STYLE, fee, evidence[x], evidence[y]


def oriented_keys(evidence, costs):
    return [pair_key(evidence, costs, x, y) for a, b in PAIRS for x, y in ((a, b), (b, a))]


def keys_for(cases):
    evidence = {key for inputs, costs, _ in cases.values() for values in inputs.values()
                for row, fees in zip(values.tolist(), costs.tolist(), strict=True) for key in oriented_keys(row, fees)}
    keys = [list(key) for key in sorted(evidence)]
    return {method: keys for method in METHODS}


def preferences(scores):
    assert scores.ndim == 2 and scores.shape[1] == 12
    wins = torch.zeros((len(scores), 4, 4), dtype=torch.bool)
    for edge, (a, b) in enumerate(PAIRS):
        b_wins = scores[:, 2 * edge] > scores[:, 2 * edge + 1]
        wins[:, a, b] = ~b_wins
        wins[:, b, a] = b_wins
    return wins


def order_diagnostics(wins):
    cycle = wins.new_zeros(len(wins))
    for a, b, c in combinations(range(4), 3):
        cycle |= ((wins[:, a, b] & wins[:, b, c] & wins[:, c, a]) |
                  (wins[:, a, c] & wins[:, c, b] & wins[:, b, a]))
    index = torch.arange(len(wins))
    winners = []
    for order in ORDERS:
        winner = torch.full((len(wins),), order[0])
        for entrant in order[1:]:
            winner = torch.where(wins[index, entrant, winner], entrant, winner)
        winners.append(winner)
    choices = torch.stack(winners)
    return cycle, (choices != choices[0]).any(dim=0)


def verify_tournament():
    # The complete orientations of the six edges include every possible four-route preference graph.
    orientations = torch.tensor(list(product((False, True), repeat=6)))
    directional = torch.stack((orientations, ~orientations), dim=2).flatten(1)
    wins = preferences(directional)
    cycles, unstable = order_diagnostics(wins)
    assert (cycles[unstable]).all() and torch.equal(~unstable, (wins.sum(dim=2) == 3).any(dim=1))
    assert (~cycles).sum().item() == len(ORDERS)


def model_tables(keys, anchors, records):
    tables, costs = {}, {}
    for name, record in records.items():
        assert record["inputs"] == keys[name]
        table = {tuple(key): value for key, value in zip(record["inputs"], record["outputs"], strict=True)}
        anchor_points = anchor_table(table, anchors)
        costs[name] = sum(cost for _, _, cost in anchor_points.values())
        entries = {}
        for (style, priority, a, b), (p, mass, tokens, _) in table.items():
            assert 0 <= p <= 1 and 0 <= mass <= 1 and tokens > 0
            x, logits, _ = anchor_points[style, priority]
            score = x.new_tensor(p).logit(eps=1e-12) - offset(x, logits, a + b)
            entries[style, priority, a, b] = (score.item(), score.sigmoid().item(), tokens)
        tables[name] = entries
    return tables, costs


def evaluate(cases, keys, anchors, records):
    verify_tournament()
    assert sum(record["inferenceForwards"] for record in records.values()) <= 400
    tables, anchor_tokens = model_tables(keys, anchors, records)
    conditions = {}
    for split, (inputs, costs, actual) in cases.items():
        scores = {}
        index = torch.arange(len(costs))
        correct = inputs["clean"] - costs
        direct = correct.argmax(dim=1)
        direct_value = actual[index, direct].double().mean().item() / 1000
        direct_ties = int(((correct == correct.max(dim=1, keepdim=True).values).sum(dim=1) > 1).sum())
        for method, table in tables.items():
            choices, probabilities, metrics = {}, {}, {}
            for state, values in inputs.items():
                rows = torch.tensor([[table[key] for key in oriented_keys(row, fees)]
                                     for row, fees in zip(values.tolist(), costs.tolist(), strict=True)], dtype=torch.float64)
                graph = preferences(rows[:, :, 0])
                p = rows[:, :, 1]
                choice = graph.sum(dim=2).argmax(dim=1)
                cycles, unstable = order_diagnostics(graph)
                net = values - costs
                choices[state], probabilities[state] = choice, p
                metrics[state] = {"regret": (net.max(dim=1).values - net[index, choice]).double().mean().item() / 1000,
                                  "actualUtility": actual[index, choice].double().mean().item() / 1000,
                                  "cycles": int(cycles.sum()), "orderSensitive": int(unstable.sum()),
                                  "inputTokens": (rows[:, :, 2].sum().item() + anchor_tokens[method]) / len(rows)}
            scores[method] = {**metrics, "repairError": (probabilities["clean"] - probabilities["restored"]).abs().max().item(),
                              "repairChoices": int((choices["clean"] != choices["restored"]).sum()),
                              "directMatches": int((choices["clean"] == direct).sum())}
        conditions[split] = {"directUtility": direct_value, "directTies": direct_ties, "arms": scores}

    entries = [(row["arms"]["adapter"]["clean"], row["arms"]["text"]["clean"], row["directUtility"]) for row in conditions.values()]
    gates = {
        "passesRegret": all(a["regret"] <= 0.03 and d - a["actualUtility"] <= 0.06 for a, _, d in entries),
        "passesText": all(a["regret"] - t["regret"] <= 0.015 for a, t, _ in entries),
        "passesTokens": all(1 - a["inputTokens"] / t["inputTokens"] >= 0.20 for a, t, _ in entries),
        "passesOrder": all(a["cycles"] <= 1 and a["orderSensitive"] <= 1 for a, _, _ in entries),
        "passesRepair": all(row["arms"]["adapter"]["repairError"] <= 1e-6 and row["arms"]["adapter"]["repairChoices"] == 0
                            for row in conditions.values()),
    }
    return {"keepFourRoute": all(gates.values()), **gates, "conditions": conditions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    training, _, old_data = dataset(TRAIN_REFERENCE)
    cases, data = fresh_cases()
    archived = json.loads((RESEARCH / "results/rtm-autoresearch-115.json").read_text())
    assert all(old_data[key] == archived["data"][key] for key in ("trainSupport", "trainRoutes"))
    anchors = {key: points for key, points in tie_inputs().items() if key[0] == STYLE}
    keys = inference_keys(keys_for(cases), anchors)
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert record["data"] == data
    else:
        record = {"run": "118", "data": data, **measure(training, keys)}
    fit = record["adapterFit"]
    expected = archived["adapterFit"]
    assert abs(fit["projectionNorm"] - expected["projectionNorm"]) <= 1e-7
    assert all(abs(a - b) <= 1e-7 for a, b in zip(fit["trainLoss"], expected["trainLoss"], strict=True))
    verify_or_print({**record, "scores": evaluate(cases, keys, anchors, record["readouts"])}, args.verify)
