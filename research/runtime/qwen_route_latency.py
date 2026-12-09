import argparse
import json
from math import ceil, isfinite
from pathlib import Path
import platform
import random
import signal
from statistics import median
from time import monotonic, perf_counter_ns

import torch

from qwen_route_policy import COSTS, dataset, keys_for, memory, route_request, train_bridge
from qwen_tie_anchors import DOMAIN, STYLES, centered_probability, inference_keys, tie_inputs, view_outputs
from track_b_role_readout import RESEARCH
from two_mode_factorized import verify_or_print


METHODS = ("adapter", "text", "direct")
STYLE = "prospective"


def registered_groups(cases):
    groups = {}
    for split, (inputs, priority, _, _) in cases.items():
        for fee in range(3):
            rows = inputs["clean"][priority == fee][:8].tolist()
            assert len(rows) == 8
            groups[split, fee] = [(STYLE, fee, a, b) for a, b in rows]
    return groups


def schedule(groups):
    rng = random.Random(11601)
    for trial in range(3):
        order = list(groups)
        rng.shuffle(order)
        for group in order:
            methods = []
            for _ in groups[group]:
                names = list(METHODS)
                rng.shuffle(names)
                methods.append(names)
            yield trial, group, methods


def direct_choice(key):
    _, fee, a, b = key
    left, right = COSTS[fee]
    return int(b - int(1000 * right) > a - int(1000 * left))


def measure(training, groups, anchors):
    from qwen_bridge import MODEL, REVISION, QwenBridge, load_checkpoint

    model, tokenizer = load_checkpoint()
    started = monotonic()
    signal.alarm(600)

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    answers = [tokens(label).item() for label in (" A", " B")]
    assert len(set(answers)) == 2
    bridge = QwenBridge()
    trained = train_bridge(bridge, model, tokens, answers, training)

    def probabilities(method, entries):
        batch = torch.cat([tokens(route_request(style, fee, (a, b) if method == "text" else None))
                           for style, fee, a, b in entries])
        with torch.no_grad():
            if method == "adapter":
                logits = bridge.logits(model, batch, memory([key[2:] for key in entries])).double()
            else:
                logits = model(batch, logits_to_keep=1, use_cache=False).logits[:, -1].double()
            return logits[:, answers].softmax(dim=1)[:, 1]

    def request(method, key, table):
        if method == "direct":
            return direct_choice(key), None, table
        style, fee, a, b = key
        if table is None:
            entries = anchors[style, fee]
            points = torch.tensor([x + y for _, _, x, y in entries], dtype=torch.float64)
            table = points, probabilities(method, entries).logit(eps=1e-12)
        p = centered_probability(probabilities(method, [key]).item(), *table, a + b)
        return int(p > 0.5), p, table

    for method in METHODS[:2]:
        for fee in range(3):
            request(method, groups["nominal", fee][0], None)
    samples = []
    for trial, group, order in schedule(groups):
        tables = dict.fromkeys(METHODS)
        requests = []
        for key, method_order in zip(groups[group], order, strict=True):
            report = {}
            for method in method_order:
                before = perf_counter_ns()
                choice, p, tables[method] = request(method, key, tables[method])
                elapsed = perf_counter_ns() - before
                report[method] = {"ns": elapsed, "choice": choice, "p": p}
            requests.append({"key": list(key), "order": method_order, "methods": report})
        samples.append({"trial": trial, "group": list(group), "requests": requests})
    assert monotonic() - started < 600
    signal.alarm(0)
    return {"model": MODEL, "revision": REVISION, "fit": trained,
            "host": {"platform": platform.platform(), "torch": torch.__version__, "threads": torch.get_num_threads()},
            "samples": samples}


def timings_summary(samples, groups, reference):
    times = {kind: {method: [] for method in METHODS} for kind in ("cold", "warm", "burst")}
    differences = dict.fromkeys(METHODS, 0)
    max_error = dict.fromkeys(METHODS[:2], 0.0)
    for burst, (trial, group, order) in zip(samples, schedule(groups), strict=True):
        assert burst["trial"] == trial and burst["group"] == list(group)
        total = dict.fromkeys(METHODS, 0)
        for index, (row, key, methods) in enumerate(zip(burst["requests"], groups[group], order, strict=True)):
            assert row["key"] == list(key) and row["order"] == methods and set(row["methods"]) == set(METHODS)
            kind = "cold" if index == 0 else "warm"
            for method, measurement in row["methods"].items():
                duration, choice, p = (measurement[name] for name in ("ns", "choice", "p"))
                assert isinstance(duration, int) and duration > 0 and choice in (0, 1)
                if method == "direct":
                    assert p is None
                    expected = direct_choice(key)
                else:
                    assert isfinite(p) and 0 <= p <= 1 and choice == int(p > 0.5)
                    expected_p = reference[method][key]
                    expected = int(expected_p > 0.5)
                    max_error[method] = max(max_error[method], abs(expected_p - p))
                differences[method] += int(choice != expected)
                times[kind][method].append(duration)
                total[method] += duration
        for method, duration in total.items():
            times["burst"][method].append(duration)
    stats = {}
    for kind, wanted in (("cold", 27), ("warm", 189), ("burst", 27)):
        stats[kind] = {}
        for method, durations in times[kind].items():
            assert len(durations) == wanted
            stats[kind][method] = {"medianMs": median(durations) / 1e6,
                                   "p95Ms": sorted(durations)[ceil(0.95 * wanted) - 1] / 1e6}
    paired = {kind: median(1 - a / b for a, b in zip(values["adapter"], values["text"], strict=True))
              for kind, values in times.items()}
    gates = {
        "passesCold": paired["cold"] >= -0.05,
        "passesWarm": paired["warm"] >= 0.15,
        "passesBurst": paired["burst"] >= 0.15,
        "passesWarmP95": stats["warm"]["adapter"]["p95Ms"] <= 1.05 * stats["warm"]["text"]["p95Ms"],
        "passesReadout": not any(differences.values()) and max(max_error.values()) <= 2e-4,
    }
    return {"keepLatency": all(gates.values()), **gates, "timing": stats, "pairedReduction": paired,
            "choiceDifferences": differences, "maxProbabilityDelta": max_error}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    training, cases, data = dataset(DOMAIN)
    reference = json.loads((RESEARCH / "results/rtm-autoresearch-115.json").read_text())
    assert reference["data"] == data
    anchors = tie_inputs()
    evaluation = keys_for(cases, styles=STYLES)
    inference = inference_keys(evaluation, anchors)
    _, adjusted, _ = view_outputs(evaluation, inference, anchors, reference["readouts"])
    expected = {method: {tuple(key): row[0] for key, row in zip(values["inputs"], values["outputs"], strict=True)}
                for method, values in adjusted.items() if method != "frozen"}
    groups = registered_groups(cases)
    if args.verify:
        record = json.loads(args.verify.read_text())
    else:
        record = {"run": "116", **measure(training, groups, anchors)}
    verify_or_print({**record, "scores": timings_summary(record["samples"], groups, expected)}, args.verify)
