import argparse
import json
import math
from pathlib import Path
import platform
import signal
from time import monotonic

import torch

from qwen_four_route_choice import ORDERS, fresh_cases
from qwen_route_dispatch import ASCENDING, DESCENDING, choose_sequence
from qwen_route_policy import STATES, dataset, memory, train_bridge
from qwen_tie_anchors import DOMAIN as TRAIN_REFERENCE, offset
from track_b_role_readout import RESEARCH
from two_mode_factorized import verify_or_print


DOMAIN = "rtm/hidden-stage-revision/120"
FEES = {"legacy": (0, 0, 250, 250), "novel": (0, 100, 300, 500)}


def fees_for(scheme):
    return torch.tensor([[FEES[scheme][i] for i in order] for order in ORDERS])


def anchor_inputs():
    differences = sorted({a - b for fees in FEES.values() for a in fees for b in fees})
    assert len(differences) == 13
    result = {}
    for d in differences:
        fee_a, fee_b = max(d, 0), max(-d, 0)
        base = [round((1000 - abs(d)) * k / 4) for k in range(5)]
        result[d] = [(d, q + fee_a, q + fee_b) for q in base]
        assert all(a - fee_a == b - fee_b and 0 <= a <= 1000 and 0 <= b <= 1000 for _, a, b in result[d])
    return result


def numeric_key(evidence, costs, x, y):
    return costs[x] - costs[y], evidence[x], evidence[y]


def numeric_prompt(d):
    a, b = max(d, 0) / 1000, max(-d, 0) / 1000
    return ("Choose A or B. A successful route earns 1. "
            f"Trying A costs {a:.3f} and trying B costs {b:.3f}. Pick the larger expected net reward. Answer:")


def fee_router(bridge, model, tokens, answers, anchors, reserve):
    def logits(keys):
        reserve()
        d = keys[0][0]
        assert all(key[0] == d for key in keys)
        batch = tokens(numeric_prompt(d)).repeat(len(keys), 1)
        values = memory([key[1:] for key in keys])
        with torch.no_grad():
            output = bridge.logits(model, batch, values).double()[:, answers]
            return (output[:, 1] - output[:, 0]).tolist()

    anchors_out = {str(d): logits(keys) for d, keys in anchors.items()}
    centers = centers_for(anchors, anchors_out)

    def run(evidence, costs, order=ASCENDING):
        calls = []

        def predict(keys):
            odds = logits(keys)
            result = []
            for key, value in zip(keys, odds, strict=True):
                d, a, b = key
                delta = value - offset(*centers[d], a + b).item()
                result.append({"key": list(key), "rawOdds": value, "odds": delta})
            calls.extend(result)
            return result

        choice = choose_sequence(evidence, costs, order, predict, key_for=numeric_key)
        return {"choice": choice, "calls": calls}

    return anchors_out, run


def model_forward(training, cases, anchors):
    from qwen_bridge import MODEL, REVISION, QwenBridge, load_checkpoint

    model, tokenizer = load_checkpoint()
    started = monotonic()
    signal.alarm(720)

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    answers = [tokens(label).item() for label in (" A", " B")]
    assert len(set(answers)) == 2
    bridge = QwenBridge()
    fit = train_bridge(bridge, model, tokens, answers, training)
    forwards = 0

    def reserve():
        nonlocal forwards
        forwards += 1
        assert forwards <= 1100

    anchors_out, run = fee_router(bridge, model, tokens, answers, anchors, reserve)
    results = {}
    for split, (inputs, _, _) in cases.items():
        results[split] = {}
        for scheme in FEES:
            fees = fees_for(scheme).tolist()
            states = ("clean",) if scheme == "legacy" else STATES
            result = {state: [run(row, cost) for row, cost in zip(inputs[state].tolist(), fees, strict=True)] for state in states}
            if scheme == "novel":
                result["reverse"] = [run(row, cost, DESCENDING) for row, cost in zip(inputs["clean"].tolist(), fees, strict=True)]
            results[split][scheme] = result
    assert monotonic() - started < 720
    signal.alarm(0)
    return {"model": MODEL, "revision": REVISION, "torch": torch.__version__,
            "host": platform.platform(), "adapterFit": fit, "anchorOdds": anchors_out, "requests": results, "forwards": forwards}


def centers_for(anchors, raw):
    assert set(raw) == {str(d) for d in anchors}
    result = {}
    for d, keys in anchors.items():
        sums = torch.tensor([a + b for _, a, b in keys], dtype=torch.float64)
        odds = torch.tensor(raw[str(d)], dtype=torch.float64)
        assert (sums.diff() > 0).all() and sums.shape == odds.shape and torch.isfinite(odds).all()
        result[d] = sums, odds
    return result


def inspect(result, evidence, costs, centers, order=ASCENDING):
    calls = iter(result["calls"])
    assert len(result["calls"]) == 3

    def replay(keys):
        rows = []
        for key in keys:
            row = next(calls)
            assert row["key"] == list(key) and math.isfinite(row["rawOdds"]) and math.isfinite(row["odds"])
            d, a, b = key
            assert abs(row["odds"] - (row["rawOdds"] - offset(*centers[d], a + b).item())) < 1e-10
            rows.append(row)
        return rows

    choice = choose_sequence(evidence, costs, order, replay, key_for=numeric_key)
    assert next(calls, None) is None and choice == result["choice"]
    return choice


def score(cases, anchors, results):
    centers = centers_for(anchors, results["anchorOdds"])
    assert results["forwards"] == len(anchors) + sum(len(costs) * 15 for _, costs, _ in cases.values())
    measurements = {}
    changed_count = recovered = 0
    for split, (inputs, original_fees, original_utility) in cases.items():
        effects, choices, truth = {}, {}, {}
        physical = original_utility + original_fees
        index = torch.arange(len(original_fees))
        for scheme in FEES:
            fees = fees_for(scheme)
            groups = results["requests"][split][scheme]
            assert set(groups) == ({"clean"} if scheme == "legacy" else {*STATES, "reverse"})
            for state, rows in groups.items():
                order = DESCENDING if state == "reverse" else ASCENDING
                evidence = inputs["clean" if state == "reverse" else state]
                evaluated = [inspect(row, x, cost, centers, order) for row, x, cost in
                             zip(rows, evidence.tolist(), fees.tolist(), strict=True)]
                if state == "clean":
                    choice = torch.tensor(evaluated)
            expected = inputs["clean"] - fees
            actual = physical - fees
            direct = expected.argmax(dim=1)
            truth[scheme], choices[scheme] = direct, choice
            effects[scheme] = {"regret": (expected[index, direct] - expected[index, choice]).double().mean().item() / 1000,
                               "utilityLoss": (actual[index, direct] - actual[index, choice]).double().mean().item() / 1000,
                               "matches": int((choice == direct).sum())}
            if scheme == "novel":
                before, after, reverse = (groups[key] for key in ("clean", "restored", "reverse"))
                repair_error, repair_differences, reverse_differences = [], 0, 0
                for a, b, rev in zip(before, after, reverse, strict=True):
                    probs = torch.tensor([[call["odds"] for call in row["calls"]] for row in (a, b)], dtype=torch.float64).sigmoid()
                    repair_error.append((probs[0] - probs[1]).abs().max().item())
                    repair_differences += int(a["choice"] != b["choice"] or
                                              [row["key"] for row in a["calls"]] != [row["key"] for row in b["calls"]])
                    reverse_differences += int(a["choice"] != rev["choice"])
                effects[scheme].update({"repairError": max(repair_error), "repairDifferences": repair_differences,
                                        "reverseDifferences": reverse_differences})
        changed = truth["legacy"] != truth["novel"]
        changed_count += int(changed.sum())
        both = (truth["legacy"] == choices["legacy"]) & (truth["novel"] == choices["novel"])
        recovered += int((both & changed).sum())
        measurements[split] = {**effects, "directSwitches": int(changed.sum()), "recoveredSwitches": int((both & changed).sum())}
    gates = {
        "passesNovel": all(row["novel"]["regret"] <= 0.03 and row["novel"]["utilityLoss"] <= 0.06
                           and row["novel"]["matches"] >= 22 for row in measurements.values()),
        "passesLegacy": all(row["legacy"]["regret"] <= 0.03 and row["legacy"]["utilityLoss"] <= 0.06
                            and row["legacy"]["matches"] >= 22 for row in measurements.values()),
        "passesSwitch": changed_count >= 8 and recovered >= 0.95 * changed_count,
        "passesOrder": all(row["novel"]["reverseDifferences"] <= 1 for row in measurements.values()),
        "passesRepair": all(row["novel"]["repairError"] <= 1e-6 and row["novel"]["repairDifferences"] == 0
                            for row in measurements.values()),
    }
    return {"keepFeeTransfer": all(gates.values()), **gates, "directSwitches": changed_count,
            "recoveredSwitches": recovered, "conditions": measurements}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    training, _, _ = dataset(TRAIN_REFERENCE)
    cases, data = fresh_cases(DOMAIN, count=24)
    anchors = anchor_inputs()
    reference = json.loads((RESEARCH / "results/rtm-autoresearch-119.json").read_text())
    if args.verify:
        results = json.loads(args.verify.read_text())
        assert results["data"] == data
    else:
        results = {"run": "120", "data": data, **model_forward(training, cases, anchors)}
    assert results["adapterFit"] == reference["adapterFit"]
    verify_or_print({**results, "scores": score(cases, anchors, results)}, args.verify)
