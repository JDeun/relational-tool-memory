import argparse
import json
from pathlib import Path
import platform
import signal
from time import monotonic

import torch
from torch.nn.functional import cross_entropy

from qwen_route_policy import dataset, keys_for, memory, prompt, read_routes, train_bridge
from qwen_tie_anchors import DOMAIN as REPLAY_DOMAIN, STYLES, inference_keys, tie_inputs, view_outputs
from track_b_role_readout import RESEARCH
from two_mode_factorized import verify_or_print


DOMAIN = "rtm/hidden-stage-revision/117"
PRECISIONS = ("fp32", "bf16")


def inputs_for(cohorts, anchors):
    choices = set()
    for cases in cohorts.values():
        choices.update(tuple(key) for key in keys_for(cases, STYLES)["adapter"])
    return inference_keys({"adapter": [list(key) for key in sorted(choices)]}, anchors)


def diagnostic_cases(cases):
    sample = {}
    for split, (inputs, priority, costs, actual) in cases.items():
        selected = torch.cat([(priority == i).nonzero().flatten()[:4] for i in range(3)]).sort().values
        assert torch.equal(torch.bincount(priority[selected]), torch.tensor([4, 4, 4]))
        sample[split] = {state: values[selected] for state, values in inputs.items()}, priority[selected], costs[selected], actual[selected]
    return sample


def gradient_probe(model, bridge, tokens, answers, training):
    device = next(model.parameters()).device
    inputs, _, costs, utility = training
    prefix = tokens(prompt("seen", 0)).repeat(6, 1).to(device)
    evidence = memory(inputs["clean"][:6]).to(device)
    targets = (utility[:6] + costs[:6]).argmax(dim=1).to(device)
    bridge.zero_grad(set_to_none=True)
    logits = bridge.logits(model, prefix, evidence)[:, answers]
    cross_entropy(logits.float(), targets).backward()
    report = wiring_report(model, bridge)
    bridge.zero_grad(set_to_none=True)
    return report


def wiring_report(model, bridge):
    gradients = {name: p.grad.detach().double().norm().item() for name, p in bridge.named_parameters() if p.grad is not None}
    return {"modelDtypes": sorted({str(p.dtype) for p in model.parameters()}),
            "bridgeDtypes": sorted({str(p.dtype) for p in bridge.parameters()}),
            "backboneFrozen": all(not p.requires_grad and p.grad is None for p in model.parameters()),
            "gradientNorms": gradients}


def wiring_passes(check, dtype):
    norms = check["gradientNorms"]
    return (check["modelDtypes"] == [dtype] and check["bridgeDtypes"] == ["torch.float32"] and check["backboneFrozen"]
            and len(norms) == 3 and all(0 < norm < float("inf") for norm in norms.values()))


def describe_host(device):
    host = {"device": device, "platform": platform.platform(), "torch": torch.__version__, "threads": torch.get_num_threads()}
    if device == "cuda":
        host.update({"gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
                     "capability": list(torch.cuda.get_device_capability(0)), "tf32": torch.backends.cuda.matmul.allow_tf32})
    return host


def measure_wiring(device):
    from qwen_bridge import MODEL, REVISION, PROJECTION_CAP, QwenBridge, load_checkpoint

    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    model, tokenizer = load_checkpoint(device=device, dtype=torch.bfloat16)
    started = monotonic()
    signal.alarm(90)

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)

    prefix = tokens("Route A or B:")
    answers = [tokens(label).item() for label in (" A", " B")]
    bridge = QwenBridge().to(device)
    evidence = torch.zeros((1, 64), device=device)
    evidence[0, 0] = 4
    with torch.no_grad():
        bridge.projection[0, 0] = PROJECTION_CAP
        before = bridge.logits(model, prefix, evidence).float()
        changed = bridge.logits(model, prefix, -evidence).float()
        restored = bridge.logits(model, prefix, evidence).float()
    logits = bridge.logits(model, prefix, evidence)[:, answers]
    cross_entropy(logits.float(), torch.tensor([1], device=device)).backward()
    elapsed = monotonic() - started
    assert elapsed < 90
    signal.alarm(0)
    return {"run": "117", "scope": "wiring", "model": MODEL, "revision": REVISION, "host": describe_host(device),
            "elapsedAfterLoadSeconds": elapsed, "wiring": wiring_report(model, bridge),
            "changedLogitMax": (before - changed).abs().max().item(), "restoredLogitMax": (before - restored).abs().max().item()}


def wiring_score(record):
    checks = {"passesWiring": wiring_passes(record["wiring"], "torch.bfloat16"),
              "passesChange": 0 < record["changedLogitMax"] < float("inf"),
              "passesRestoration": record["restoredLogitMax"] == 0,
              "passesBudget": record["elapsedAfterLoadSeconds"] < 90}
    return {"passed": all(checks.values()), **checks}


def measure(training, keys, device, limit):
    from qwen_bridge import MODEL, REVISION, QwenBridge, load_checkpoint

    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    model, tokenizer = load_checkpoint()
    started = monotonic()
    signal.alarm(limit)

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    answers = [tokens(label).item() for label in (" A", " B")]
    assert len(set(answers)) == 2
    bridge = QwenBridge()
    fit = train_bridge(bridge, model, tokens, answers, training)
    assert fit["parameters"] == 66625
    bridge = bridge.to(device)
    records = {}
    for precision in PRECISIONS:
        if precision == "fp32":
            model = model.to(device)
        else:
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
            model, _ = load_checkpoint(device=device, dtype=torch.bfloat16)
        wiring = gradient_probe(model, bridge, tokens, answers, training)
        readouts = read_routes(model, bridge, tokens, answers, keys)
        assert all(p.grad is None for p in model.parameters())
        records[precision] = {"wiring": wiring, "readouts": readouts}
    elapsed = monotonic() - started
    assert elapsed < limit
    signal.alarm(0)
    return {"model": MODEL, "revision": REVISION, "adapterFit": fit, "host": describe_host(device),
            "elapsedAfterLoadSeconds": elapsed, "precisionRuns": records}


def lookup(cohorts, measured, anchors, readouts):
    joined = readouts["adapter"]
    assert joined["inputs"] == measured["adapter"]
    assert 0 < joined["inferenceForwards"] <= 400
    assert all(0 <= p <= 1 and 0 <= m <= 1 and n > 0 for p, m, n, _ in joined["outputs"])
    positions = {tuple(key): i for i, key in enumerate(joined["inputs"])}
    tables = {}
    for name, cases in cohorts.items():
        evaluation = {"adapter": keys_for(cases, STYLES)["adapter"]}
        inference = inference_keys(evaluation, anchors)
        keys = inference["adapter"]
        select = {"adapter": {**joined, "inputs": keys, "outputs": [joined["outputs"][positions[tuple(key)]] for key in keys]}}
        _, adjusted, _ = view_outputs(evaluation, inference, anchors, select)
        rows = adjusted["adapter"]
        tables[name] = {tuple(key): values[0] for key, values in zip(rows["inputs"], rows["outputs"], strict=True)}
    return tables


def compare(cases, fp32, bf16):
    measurements = {}
    for split, (inputs, priorities, costs, actual) in cases.items():
        u = inputs["clean"].double() / 1000 - costs
        direct = u.argmax(dim=1)
        i = torch.arange(len(priorities))
        measurements[split] = {}
        for style in STYLES:
            probabilities = {}
            for name, table in (("fp32", fp32), ("bf16", bf16)):
                probabilities[name] = {state: torch.tensor([table[style, fee, a, b] for fee, (a, b) in
                                                           zip(priorities.tolist(), evidence.tolist(), strict=True)], dtype=torch.float64)
                                       for state, evidence in inputs.items()}
            clean32, clean16 = (probabilities[name]["clean"] for name in PRECISIONS)
            choices = (clean16 > 0.5).long()
            drift = (clean32 - clean16).abs()
            repair = max((states["restored"] - states["clean"]).abs().max().item() for states in probabilities.values())
            repaired_choices = all(torch.equal(states["restored"] > 0.5, states["clean"] > 0.5) for states in probabilities.values())
            measurements[split][style] = {"agreement": ((clean32 > 0.5) == (clean16 > 0.5)).double().mean().item(),
                                         "meanProbabilityDelta": drift.mean().item(), "maxProbabilityDelta": drift.max().item(),
                                         "regret": (u[i, direct] - u[i, choices]).mean().item(),
                                         "utilityLoss": (actual[i, direct] - actual[i, choices]).mean().item(),
                                         "repairError": repair, "restoredChoices": repaired_choices}
    return measurements


def summarize(cohorts, keys, anchors, reference, record):
    model_runs = record["precisionRuns"]
    tables = {name: lookup(cohorts, keys, anchors, run["readouts"]) for name, run in model_runs.items()}
    original = lookup({"replay": cohorts["replay"]}, {"adapter": reference["readouts"]["adapter"]["inputs"]},
                      anchors, {"adapter": reference["readouts"]["adapter"]})["replay"]
    replay = tables["fp32"]["replay"]
    baseline_error = max(abs(replay[key] - expected) for key, expected in original.items())
    baseline_agreement = sum((replay[key] > 0.5) == (expected > 0.5) for key, expected in original.items()) / len(original)
    measurements = {name: compare(cases, tables["fp32"][name], tables["bf16"][name]) for name, cases in cohorts.items()}
    rows = [row for conditions in measurements.values() for styles in conditions.values() for row in styles.values()]
    wiring = [wiring_passes(model_runs[name]["wiring"], dtype) for name, dtype in
              (("fp32", "torch.float32"), ("bf16", "torch.bfloat16"))]
    gates = {
        "passesReference": baseline_error <= (2e-4 if record["host"]["device"] == "cpu" else 2e-3) and baseline_agreement >= 0.99,
        "passesAgreement": all(row["agreement"] >= 0.98 for row in rows),
        "passesDrift": all(row["meanProbabilityDelta"] <= 0.04 and row["maxProbabilityDelta"] <= 0.20 for row in rows),
        "passesUtility": all(row["regret"] <= 0.03 and row["utilityLoss"] <= 0.06 for row in rows),
        "passesRepair": all(row["repairError"] <= 1e-6 and row["restoredChoices"] for row in rows),
        "passesWiring": all(wiring),
    }
    return {"keepMixedPrecision": all(gates.values()), **gates, "referenceMaxError": baseline_error,
            "referenceAgreement": baseline_agreement, "conditions": measurements}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    scope_options = parser.add_mutually_exclusive_group()
    scope_options.add_argument("--diagnostic", action="store_true")
    scope_options.add_argument("--wiring-only", action="store_true")
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if not args.verify and args.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        parser.error("experiment 117 requires a CUDA device with BF16 support")
    torch.set_num_threads(4)
    if args.wiring_only and not args.verify:
        record = measure_wiring(args.device)
        verify_or_print({**record, "scores": wiring_score(record)}, None)
        raise SystemExit(0)
    if args.verify:
        record = json.loads(args.verify.read_text())
        if record.get("scope") == "wiring":
            verify_or_print({**record, "scores": wiring_score(record)}, args.verify)
            raise SystemExit(0)
        if "precisionRuns" not in record:
            parser.error(f"artifact has no completed model outputs ({record.get('status', 'missing precisionRuns')})")
    training, replay, replay_data = dataset(REPLAY_DOMAIN)
    _, fresh, fresh_data = dataset(DOMAIN)
    reference = json.loads((RESEARCH / "results/rtm-autoresearch-115.json").read_text())
    assert reference["data"] == replay_data
    cohorts, data = {"replay": replay, "fresh": fresh}, {"replay": replay_data, "fresh": fresh_data}
    if args.verify:
        assert record["data"] == data
        scope = record["scope"]
    else:
        scope = "diagnostic" if args.diagnostic else "full"
    assert scope in ("diagnostic", "full")
    if scope == "diagnostic":
        cohorts = {name: diagnostic_cases(cases) for name, cases in cohorts.items()}
    anchors = tie_inputs()
    keys = inputs_for(cohorts, anchors)
    limit = 240 if scope == "diagnostic" else 720
    if not args.verify:
        record = {"run": "117", "scope": scope, "data": data, **measure(training, keys, args.device, limit)}
    assert record["elapsedAfterLoadSeconds"] < limit
    scores = summarize(cohorts, keys, anchors, reference, record)
    if scope == "diagnostic":
        scores["diagnosticPassed"] = scores.pop("keepMixedPrecision")
    verify_or_print({**record, "scores": scores}, args.verify)
