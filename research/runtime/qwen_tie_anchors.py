import argparse
import json
from pathlib import Path

import torch

from qwen_route_policy import COSTS, dataset, keys_for, measure, score
from track_b_role_readout import RESEARCH
from two_mode_factorized import verify_or_print


DOMAIN = "rtm/hidden-stage-revision/115"
STYLES = ("seen", "prospective")


def tie_inputs():
    points = {}
    for style in STYLES:
        for priority, (a, b) in enumerate(COSTS):
            fees = int(1000 * a), int(1000 * b)
            base = (0, 250, 500, 750, 1000) if priority == 0 else (0, 188, 375, 562, 750)
            anchors = [(style, priority, z + fees[0], z + fees[1]) for z in base]
            assert all(p - fees[0] == q - fees[1] and 0 <= p <= 1000 and 0 <= q <= 1000 for _, _, p, q in anchors)
            points[style, priority] = anchors
    return points


def inference_keys(evaluation, anchors):
    tie = {key for points in anchors.values() for key in points}
    return {name: [list(key) for key in sorted({tuple(row) for row in group} | (tie if name != "frozen" else set()))]
            for name, group in evaluation.items()}


def anchor_table(table, anchors):
    result = {}
    for group, keys in anchors.items():
        points = torch.tensor([a + b for _, _, a, b in keys], dtype=torch.float64)
        values = torch.tensor([table[key] for key in keys], dtype=torch.float64)
        assert (points.diff() > 0).all()
        assert torch.isfinite(values).all() and (values[:, 2] > 0).all()
        logits = values[:, 0].logit(eps=1e-12)
        result[group] = points, logits, values[:, 2].sum().item()
    return result


def offset(points, logits, total):
    x = points.new_tensor(total).clamp(points[0], points[-1])
    high = torch.searchsorted(points, x).clamp(1, len(points) - 1).item()
    low = high - 1
    fraction = (x - points[low]) / (points[high] - points[low])
    return logits[low] + fraction * (logits[high] - logits[low])


def centered_probability(p, points, logits, total):
    bias = offset(points, logits, total)
    return torch.sigmoid(points.new_tensor(p).logit(eps=1e-12) - bias).item()


def view_outputs(evaluation, inference, anchors, readouts):
    raw, adjusted, token_cost = {}, {}, {}
    for name, record in readouts.items():
        assert record["inputs"] == inference[name]
        table = {tuple(key): values for key, values in zip(record["inputs"], record["outputs"], strict=True)}
        keys = evaluation[name]
        values = [table[tuple(key)] for key in keys]
        raw[name] = {**record, "inputs": keys, "outputs": values}
        if name == "frozen":
            adjusted[name] = raw[name]
            continue
        limits = anchor_table(table, anchors)
        token_cost[name] = {style: sum(limits[style, i][2] for i in range(3)) for style in STYLES}
        projected = []
        for (style, priority, a, b), (p, mass, length, valid) in zip(keys, values, strict=True):
            x, logits, cost = limits[style, priority]
            prob = centered_probability(p, x, logits, a + b)
            projected.append((prob, mass, length + cost / 32, valid))
        adjusted[name] = {**raw[name], "outputs": projected}
    return raw, adjusted, token_cost


def compare(cases, evaluation, inference, anchors, readouts):
    raw, adjusted, costs = view_outputs(evaluation, inference, anchors, readouts)
    base = score(cases, evaluation, raw, styles=STYLES)
    centered = score(cases, evaluation, adjusted, styles=STYLES)
    held = STYLES[-1]
    improvement = {split: base["conditions"][split][held]["adapter"]["clean"]["expectedRegret"] -
                   centered["conditions"][split][held]["adapter"]["clean"]["expectedRegret"] for split in cases}
    gain = all(delta >= 0.05 for delta in improvement.values())
    return {"keepAnchoredAdapter": gain and centered["keepAdapter"], "passesRawImprovement": gain,
            "rawRegretImprovement": improvement, "anchorInputTokens": costs, "raw": base, "anchored": centered}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    training, cases, data = dataset(DOMAIN)
    training_record = json.loads((RESEARCH / "results/rtm-autoresearch-114.json").read_text())["data"]
    assert all(data[key] == training_record[key] for key in ("trainRoutes", "trainSupport"))
    assert all(torch.equal(torch.bincount(priority), torch.tensor([32, 32, 32])) for _, priority, _, _ in cases.values())
    anchors = tie_inputs()
    evaluation = keys_for(cases, styles=STYLES)
    inference = inference_keys(evaluation, anchors)
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert record["data"] == data
    else:
        record = {"run": "115", "data": data, **measure(training, inference)}
    verify_or_print({**record, "scores": compare(cases, evaluation, inference, anchors, record["readouts"])}, args.verify)
