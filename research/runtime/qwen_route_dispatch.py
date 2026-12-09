import argparse
import json
import math
from pathlib import Path
import platform
import random
import signal
from statistics import median
from time import monotonic, perf_counter_ns

import torch

from qwen_four_route_choice import STYLE, fresh_cases, keys_for, model_tables, oriented_keys, pair_key, preferences
from qwen_route_policy import STATES, dataset, memory, route_request, train_bridge
from qwen_tie_anchors import DOMAIN as TRAIN_REFERENCE, anchor_table, inference_keys, offset, tie_inputs
from track_b_role_readout import RESEARCH
from two_mode_factorized import verify_or_print


DOMAIN = "rtm/hidden-stage-revision/119"
METHODS = ("sequential", "fullBatch")
ASCENDING = (0, 1, 2, 3)
DESCENDING = ASCENDING[::-1]


def schedule(cases):
    rng = random.Random(11901)
    rows = [(split, i) for split, (_, costs, _) in cases.items() for i in range(len(costs))]
    rng.shuffle(rows)
    for split, i in rows:
        order = {}
        for state in STATES:
            names = list(METHODS)
            rng.shuffle(names)
            order[state] = names
        yield split, i, order


def choose_sequence(evidence, costs, order, request, key_for=pair_key):
    winner = order[0]
    for entrant in order[1:]:
        a, b = sorted((winner, entrant))
        result = request([key_for(evidence, costs, a, b)])
        winner = b if result[0]["odds"] > 0 else a
    return winner


def choose_batch(rows):
    scores = torch.tensor([[row["odds"] for row in rows]], dtype=torch.float64)
    return preferences(scores).sum(dim=2).argmax(dim=1).item()


def measure(training, cases, old_cases, anchors):
    from qwen_bridge import MODEL, REVISION, QwenBridge, load_checkpoint

    model, tokenizer = load_checkpoint()
    start = monotonic()
    signal.alarm(720)

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    answers = [tokens(label).item() for label in (" A", " B")]
    assert len(set(answers)) == 2
    bridge = QwenBridge()
    fit = train_bridge(bridge, model, tokens, answers, training)
    pad = tokenizer.pad_token_id
    assert pad is not None
    calls = 0

    def predict(keys):
        nonlocal calls
        assert calls < 1000
        sequences = [tokens(route_request(style, fee)).flatten() for style, fee, _, _ in keys]
        width = max(seq.numel() for seq in sequences)
        batch = torch.full((len(keys), width), pad, dtype=torch.long)
        mask = torch.zeros_like(batch)
        for i, seq in enumerate(sequences):
            batch[i, -seq.numel():] = seq
            mask[i, -seq.numel():] = 1
        positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
        with torch.no_grad():
            logits = bridge.logits(model, batch, memory([key[2:] for key in keys]),
                                   attention_mask=mask, position_ids=positions).double()[:, answers]
            ps = logits.softmax(dim=1)[:, 1].tolist()
        calls += 1
        return ps, [seq.numel() for seq in sequences], width * len(keys)

    before = perf_counter_ns()
    anchor_rows = {}
    for group in anchors.values():
        ps, lengths, _ = predict(group)
        anchor_rows.update({key: (p, 1, n) for key, p, n in zip(group, ps, lengths, strict=True)})
    limits = anchor_table(anchor_rows, anchors)
    anchor_ns = perf_counter_ns() - before

    def run(method, evidence, costs, order=ASCENDING):
        batches, rows = [], []

        def request(keys):
            ps, lengths, padded = predict(keys)
            batches.append({"keys": [list(key) for key in keys], "paddedTokens": padded})
            current = []
            for key, p, length in zip(keys, ps, lengths, strict=True):
                style, fee, a, b = key
                points, logits, _ = limits[style, fee]
                odds = points.new_tensor(p).logit(eps=1e-12) - offset(points, logits, a + b)
                current.append({"odds": odds.item(), "tokens": length})
            rows.extend(current)
            return current

        if method == "fullBatch":
            choice = choose_batch(request(oriented_keys(evidence, costs)))
        else:
            choice = choose_sequence(evidence, costs, order, request)
        return {"choice": choice, "batches": batches, "readouts": rows}

    parity = {split: [run("fullBatch", a.tolist(), b.tolist())
                      for a, b in zip(inputs["clean"][:2], costs[:2], strict=True)]
              for split, (inputs, costs, _) in old_cases.items()}
    inputs, costs, _ = cases["nominal"]
    for method in METHODS:
        for i in range(2):
            run(method, inputs["clean"][i].tolist(), costs[i].tolist())
    calls -= 8
    results = []
    for split, index, order in schedule(cases):
        inputs, all_costs, _ = cases[split]
        costs = all_costs[index].tolist()
        reports = {}
        for state, methods in order.items():
            evidence = inputs[state][index].tolist()
            reports[state] = {}
            for method in methods:
                started = perf_counter_ns()
                current = run(method, evidence, costs)
                reports[state][method] = {**current, "ns": perf_counter_ns() - started}
        reverse = run("sequential", inputs["clean"][index].tolist(), costs, DESCENDING)
        results.append({"split": split, "index": index, "order": order, "states": reports, "reverse": reverse})
    assert monotonic() - start < 720
    signal.alarm(0)
    return {"model": MODEL, "revision": REVISION, "adapterFit": fit, "torch": torch.__version__, "host": platform.platform(),
            "anchorNs": anchor_ns, "parity": parity, "samples": results, "inferenceForwards": calls}


def inspect(result, method, evidence, costs, order=ASCENDING):
    batches, readouts = result["batches"], result["readouts"]
    expected_batches, each, used = (1, 12, 0) if method == "fullBatch" else (3, 1, 0)
    assert len(batches) == expected_batches and len(readouts) == expected_batches * each

    def replay(keys):
        nonlocal used
        batch = batches[used // each]
        assert batch["keys"] == [list(key) for key in keys]
        rows = readouts[used:used + each]
        assert all(math.isfinite(row["odds"]) and row["tokens"] > 0 for row in rows)
        assert batch["paddedTokens"] == each * max(row["tokens"] for row in rows)
        used += each
        return rows

    if method == "fullBatch":
        decision = choose_batch(replay(oriented_keys(evidence, costs)))
    else:
        decision = choose_sequence(evidence, costs, order, replay)
    assert decision == result["choice"] and used == len(readouts)
    return decision


def verify_padding(record, old, archive, anchors):
    keys = {method: values["inputs"] for method, values in archive["readouts"].items()}
    reference, _ = model_tables(keys, anchors, archive["readouts"])
    max_delta, differences = 0.0, 0
    for split, rows in record["parity"].items():
        inputs, costs, _ = old[split]
        for index, result in enumerate(rows):
            evidence, fees = inputs["clean"][index].tolist(), costs[index].tolist()
            choice = inspect(result, "fullBatch", evidence, fees)
            expected = [reference["adapter"][key][0] for key in oriented_keys(evidence, fees)]
            expected_result = [{"odds": odds} for odds in expected]
            differences += int(choice != choose_batch(expected_result))
            actual = torch.tensor([row["odds"] for row in result["readouts"]], dtype=torch.float64).sigmoid()
            baseline = torch.tensor(expected, dtype=torch.float64).sigmoid()
            max_delta = max(max_delta, (actual - baseline).abs().max().item())
    assert set(record["parity"]) == set(old) and all(len(rows) == 2 for rows in record["parity"].values())
    return {"choiceDifferences": differences, "maxProbabilityDelta": max_delta}


def timing(rows):
    cut = median(1 - candidate / full for candidate, full in rows)
    columns = [sorted(column) for column in zip(*rows, strict=True)]
    rank = math.ceil(0.95 * len(rows)) - 1
    return {"pairedReduction": cut, "medianMs": {name: median(values) / 1e6 for name, values in zip(METHODS, columns, strict=True)},
            "p95Ms": {name: values[rank] / 1e6 for name, values in zip(METHODS, columns, strict=True)}}


def evaluate(record, cases, old_cases, reference, anchors):
    padding = verify_padding(record, old_cases, reference, anchors)
    reports = {split: [] for split in cases}
    assert record["inferenceForwards"] == len(record["samples"]) * 15 + 9
    for entry, (split, index, order) in zip(record["samples"], schedule(cases), strict=True):
        assert (entry["split"], entry["index"], entry["order"]) == (split, index, order)
        inputs, fees, actual = cases[split]
        costs = fees[index].tolist()
        decisions = {}
        for state, methods in order.items():
            results = entry["states"][state]
            assert set(results) == set(methods)
            decisions[state] = {name: inspect(results[name], name, inputs[state][index].tolist(), costs) for name in methods}
            assert all(isinstance(results[name]["ns"], int) and results[name]["ns"] > 0 for name in methods)
        x = entry["states"]["clean"]["sequential"]["readouts"]
        y = entry["states"]["restored"]["sequential"]["readouts"]
        logits = torch.tensor([[row["odds"] for row in v] for v in (x, y)], dtype=torch.float64).sigmoid()
        repair = (logits[0] - logits[1]).abs().max().item()
        restored = (decisions["clean"]["sequential"] == decisions["restored"]["sequential"] and
                    entry["states"]["clean"]["sequential"]["batches"] == entry["states"]["restored"]["sequential"]["batches"])
        evidence = inputs["clean"][index].tolist()
        reverse = inspect(entry["reverse"], "sequential", evidence, costs, DESCENDING)
        net = inputs["clean"][index] - fees[index]
        direct, seq, full = net.argmax().item(), decisions["clean"]["sequential"], decisions["clean"]["fullBatch"]
        reports[split].append({"regret": (net[direct] - net[seq]).item() / 1000, "fullRegret": (net[direct] - net[full]).item() / 1000,
                               "utilityLoss": (actual[index, direct] - actual[index, seq]).item() / 1000,
                               "sameDirect": seq == direct, "sameFull": seq == full, "sameReverse": seq == reverse,
                               "restored": restored, "repairError": repair,
                               "times": [entry["states"]["clean"][name]["ns"] for name in METHODS]})
    summary = {}
    for split, rows in reports.items():
        n = len(rows)
        summary[split] = {"regret": sum(row["regret"] for row in rows) / n,
                          "fullRegret": sum(row["fullRegret"] for row in rows) / n,
                          "utilityLoss": sum(row["utilityLoss"] for row in rows) / n,
                          "directMatches": sum(row["sameDirect"] for row in rows), "fullMatches": sum(row["sameFull"] for row in rows),
                          "reverseDifferences": sum(not row["sameReverse"] for row in rows),
                          "repairError": max(row["repairError"] for row in rows),
                          "repairDifferences": sum(not row["restored"] for row in rows), **timing([row["times"] for row in rows])}
    overall = timing([row["times"] for rows in reports.values() for row in rows])
    gates = {
        "passesPadding": padding["choiceDifferences"] == 0 and padding["maxProbabilityDelta"] <= 2e-4,
        "passesQuality": all(s["regret"] <= 0.03 and s["regret"] - s["fullRegret"] <= 0.015 and s["utilityLoss"] <= 0.06
                             for s in summary.values()),
        "passesOrder": all(s["reverseDifferences"] <= 1 for s in summary.values()),
        "passesRepair": all(s["repairDifferences"] == 0 and s["repairError"] <= 1e-6 for s in summary.values()),
        "passesLatency": overall["pairedReduction"] >= 0.20 and overall["p95Ms"]["sequential"] <= overall["p95Ms"]["fullBatch"]
                         and all(s["pairedReduction"] >= 0.15 for s in summary.values()),
    }
    return {"keepSequential": all(gates.values()), **gates, "paddingCheck": padding, "overall": overall, "conditions": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    training, _, _ = dataset(TRAIN_REFERENCE)
    cases, data = fresh_cases(DOMAIN)
    old_cases, old_data = fresh_cases()
    reference = json.loads((RESEARCH / "results/rtm-autoresearch-118.json").read_text())
    assert reference["data"] == old_data
    anchors = {key: points for key, points in tie_inputs().items() if key[0] == STYLE}
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert record["data"] == data
    else:
        record = {"run": "119", "data": data, **measure(training, cases, old_cases, anchors)}
    assert record["adapterFit"] == reference["adapterFit"]
    verify_or_print({**record, "scores": evaluate(record, cases, old_cases, reference, anchors)}, args.verify)
