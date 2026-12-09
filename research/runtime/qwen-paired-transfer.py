import hashlib
import json
import math
import platform
import signal
import sys
from statistics import mean
from time import monotonic

import torch
from torch.nn.functional import binary_cross_entropy_with_logits, cross_entropy

from paired_exchangeability import SOURCE, STATES, evaluate
from qwen_bridge import MODEL, REVISION, QwenBridge, load_checkpoint


PROMPT = "Will the restored record fail? Answer:"
STEPS = 16
BATCH = 6
EVAL_BATCH = 8
MAX_SECONDS = 300


def features(rows, corrected):
    bits = torch.tensor([row["bits"] for row in rows], dtype=torch.bool)
    assert bits.shape == (len(rows), 11)
    if corrected:
        bits[:, :10:2] = bits[:, :10:2] ^ bits[:, 1:10:2]
    memory = torch.zeros(len(rows), 64)
    memory[:, :11] = (2 * bits.float() - 1) * (8 / math.sqrt(11))
    assert torch.allclose(memory.norm(dim=1), torch.full((len(rows),), 8.))
    return memory


def votes(row):
    raw = row["bits"]
    return [raw[i] ^ raw[i + 1] for i in range(0, 10, 2)], raw[-1]


def fit_direct(rows):
    pair_errors = last_errors = 0
    for row in rows:
        paired, last = votes(row)
        pair_errors += sum(value != row["target"] for value in paired)
        last_errors += last != row["target"]
    return (pair_errors + 1) / (5 * len(rows) + 2), (last_errors + 1) / (len(rows) + 2)


def direct(row, pair_rate, last_rate):
    paired, last = votes(row)
    odds = ((1 - pair_rate) / pair_rate) ** (2 * sum(paired) - len(paired))
    odds *= ((1 - last_rate) / last_rate) ** (2 * last - 1)
    return odds / (1 + odds)


def metrics(probabilities, rows):
    accepted = [(p >= 0.90, row["target"]) for p, row in zip(probabilities, rows)
                if p <= 0.10 or p >= 0.90]
    return {
        "brier": mean(2 * (p - row["target"]) ** 2 for p, row in zip(probabilities, rows)),
        "coverage": len(accepted) / len(rows),
        "risk": mean(choice != target for choice, target in accepted) if accepted else None,
    }


def fit_affine(logits, rows):
    x = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor([row["target"] for row in rows], dtype=torch.float64)
    coeff = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([coeff], max_iter=32, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        scale = coeff[0].clamp(-4, 5).exp()
        loss = binary_cross_entropy_with_logits(x * scale + coeff[1], y) + 0.001 * coeff.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    scale, bias = coeff[0].clamp(-4, 5).exp().item(), coeff[1].item()
    assert math.isfinite(scale) and scale > 0 and math.isfinite(bias)
    return {"scale": scale, "bias": bias}


def roc_auc(logits, rows):
    positive = [score for score, row in zip(logits, rows) if row["target"]]
    negative = [score for score, row in zip(logits, rows) if not row["target"]]
    return mean(float(p > n) + 0.5 * (p == n) for p in positive for n in negative)


def fit_bridge(model, prefix, answer_ids, train, corrected):
    bridge = QwenBridge()
    parameters = sum(p.numel() for p in bridge.parameters() if p.requires_grad)
    assert parameters == 66625
    optimizer = torch.optim.Adam(bridge.parameters(), lr=0.002)
    memory = features(train, corrected)
    labels = torch.tensor([row["target"] for row in train])
    trajectory = []
    for start in range(0, len(train), BATCH):
        stop = start + BATCH
        optimizer.zero_grad(set_to_none=True)
        logits = bridge.logits(model, prefix.repeat(BATCH, 1), memory[start:stop])[:, answer_ids]
        loss = cross_entropy(logits, labels[start:stop])
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in bridge.parameters())
        optimizer.step()
        bridge.project()
        trajectory.append(loss.item())
    return bridge, {"parameters": parameters, "training_forwards": STEPS, "backwards": STEPS,
                    "train_loss": trajectory, "projection_norm": bridge.projection.double().norm().item()}


def exchangeability(model, prefix, answer_ids, payload, train, calibration, computed_at):
    source = json.loads(SOURCE.read_text())
    data_hash = hashlib.sha256(payload).hexdigest()
    assert source["dataset_sha256"] == data_hash and (source["model"], source["revision"]) == (MODEL, REVISION)
    bridge, adapter = fit_bridge(model, prefix, answer_ids, train, True)
    mapping = source["maps"]["corrected"]
    probabilities = []
    with torch.no_grad():
        for batch in features([{"bits": bits} for bits in STATES], True).split(EVAL_BATCH):
            logits = bridge.logits(model, prefix.repeat(len(batch), 1), batch)[:, answer_ids].double()
            odds = logits[:, 1] - logits[:, 0]
            probabilities.extend((mapping["scale"] * odds + mapping["bias"]).sigmoid().tolist())
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    analysis = evaluate(probabilities, [*train, *calibration], source["direct_errors"])
    seconds = monotonic() - computed_at
    signal.alarm(0)
    assert seconds <= MAX_SECONDS
    return {"run": "081", "model": MODEL, "revision": REVISION, "dataset_sha256": data_hash,
            "platform": f"{platform.system()} {platform.machine()}", "pytorch": torch.__version__, "device": "cpu",
            "compute_seconds": seconds, "adapter": adapter, "evaluation_rows": len(STATES),
            "evaluation_forwards": math.ceil(len(STATES) / EVAL_BATCH), "probabilities": probabilities, "analysis": analysis}


def main():
    assert sys.argv[1:] in ([], ["--exchangeability"])
    payload = sys.stdin.buffer.read()
    data = json.loads(payload)
    train, holdout = data["train"], data["holdout"]
    calibration = data.get("calibration")
    new_csv = data["run"] == "080"
    source = None
    if new_csv:
        source = json.loads(SOURCE.read_text())
        assert (source["model"], source["revision"]) == (MODEL, REVISION)
    evaluation = [case["rows"] for case in holdout]
    if calibration is not None:
        assert data["run"] in {"079", "080"} and len(calibration) == 64
        assert all(row["id"].startswith("078-word-") for row in calibration)
        if not new_csv:
            evaluation.append(calibration)
    else:
        assert data["run"] == "078"
    assert len(train) == STEPS * BATCH
    assert len(holdout) == (3 if new_csv else 2)
    assert all(len(case["rows"]) == (128 if new_csv else 64) for case in holdout)
    assert data["outsideCaptureRejected"] == (32 if new_csv else 16)
    assert all(row["id"].startswith("078-word-") for row in train)
    csv_prefix = "080-plain_csv-" if new_csv else "078-plain_csv-"
    assert all(row["id"].startswith(csv_prefix) for case in holdout for row in case["rows"])
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    model, tokenizer = load_checkpoint()
    prefix = tokenizer(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids
    answers = [tokenizer.encode(text, add_special_tokens=False) for text in [" no", " yes"]]
    assert all(len(token) == 1 for token in answers)
    answer_ids = [token[0] for token in answers]
    assert answer_ids[0] != answer_ids[1]

    computed_at = monotonic()
    signal.alarm(MAX_SECONDS)
    if sys.argv[1:] == ["--exchangeability"]:
        print(json.dumps(exchangeability(model, prefix, answer_ids, payload, train, calibration, computed_at), indent=2))
        return
    with torch.no_grad():
        off = model(prefix, use_cache=False, logits_to_keep=1).logits[0, -1, answer_ids].softmax(dim=-1)[1].item()

    options = {}
    predictions = {}
    odds = {}
    for name, corrected in [("raw", False), ("corrected", True)]:
        bridge, options[name] = fit_bridge(model, prefix, answer_ids, train, corrected)
        values = []
        log_odds = []
        with torch.no_grad():
            for rows in evaluation:
                result = []
                differences = []
                for batch in features(rows, corrected).split(EVAL_BATCH):
                    logits = bridge.logits(model, prefix.repeat(len(batch), 1), batch)[:, answer_ids]
                    result.extend(logits.softmax(dim=-1)[:, 1].tolist())
                    differences.extend((logits[:, 1].double() - logits[:, 0].double()).tolist())
                values.append(result)
                log_odds.append(differences)
        predictions[name] = values
        odds[name] = log_odds
        options[name]["eval_forwards"] = sum(math.ceil(len(rows) / EVAL_BATCH) for rows in evaluation)
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())

    if source is not None:
        maps = source["maps"]
        calibrated = source["direct_errors"]["calibrated"]
        bounded = source["direct_errors"]["bound"]
    else:
        maps = None if calibration is None else {name: fit_affine(values[-1], calibration) for name, values in odds.items()}
        calibrated = fit_direct(train if calibration is None else [*train, *calibration])
        bound = data["residualBound"]
        setting_and_option = data["settingRate"] + data["localRate"] - 2 * data["settingRate"] * data["localRate"]
        bounded = (2 * bound * (1 - bound), setting_and_option + bound - 2 * setting_and_option * bound)
    scores = []
    for i, case in enumerate(holdout):
        rows = case["rows"]
        probability = {"off": [off] * len(rows), "raw": predictions["raw"][i], "corrected": predictions["corrected"][i],
                       "direct_calibrated": [direct(row, *calibrated) for row in rows],
                       "direct_bound": [direct(row, *bounded) for row in rows]}
        entry = {"residual": case["residual"], "rows": len(rows), "predictions": probability}
        if new_csv:
            entry.update(setting_rate=case["settingRate"], local_rate=case["localRate"])
        if maps is not None:
            entry["auc"] = {}
            for name, mapping in maps.items():
                original_odds = odds[name][i]
                mapped = [mapping["scale"] * value + mapping["bias"] for value in original_odds]
                entry["auc"][name] = roc_auc(original_odds, rows)
                assert entry["auc"][name] == roc_auc(mapped, rows)
                probability[f"{name}_calibrated"] = torch.tensor(mapped, dtype=torch.float64).sigmoid().tolist()
        entry["scores"] = {name: metrics(values, rows) for name, values in probability.items()}
        scores.append(entry)
    seconds = monotonic() - computed_at
    signal.alarm(0)
    assert seconds <= MAX_SECONDS
    improved = all(row["scores"]["raw"]["brier"] - row["scores"]["corrected"]["brier"] >= 0.02
                   for row in scores)
    comparable = all(row["scores"]["corrected"]["brier"] <=
                     min(row["scores"][name]["brier"] for name in ["direct_bound", "direct_calibrated"]) + 0.02
                     for row in scores)
    report = {
        "run": data["run"], "model": MODEL, "revision": REVISION, "platform": f"{platform.system()} {platform.machine()}",
        "pytorch": torch.__version__, "device": "cpu", "dataset_sha256": hashlib.sha256(payload).hexdigest(),
        "outside_capture_rejected": data["outsideCaptureRejected"], "physical_reader_calls": data["physicalReaderCalls"],
        "prompt": PROMPT, "prompt_tokens": prefix.shape[-1], "training_rows": len(train), "compute_seconds": seconds,
        "adapter": options, "direct_errors": {"calibrated": calibrated, "bound": bounded}, "holdout": scores,
        "keep_representation": improved, "keep_decision_path": improved and comparable,
    }
    if maps is not None:
        keep_calibration = all(row["scores"]["corrected"]["brier"] - row["scores"]["corrected_calibrated"]["brier"] >= 0.025
                               for row in scores)
        comparable_calibrated = all(row["scores"]["corrected_calibrated"]["brier"] <=
                                    min(row["scores"][name]["brier"] for name in ["direct_bound", "direct_calibrated"]) + 0.02
                                    for row in scores)
        report.update(calibration_rows=len(calibration), maps=maps, keep_calibration=keep_calibration,
                      keep_decision_path=keep_calibration and comparable_calibrated)
    if source is not None:
        operating_point = all(row["scores"]["corrected_calibrated"]["coverage"] >= 0.25 and
                              row["scores"]["corrected_calibrated"]["risk"] <= 0.10 for row in scores)
        report.update(calibration_source="079", brier_gate=comparable_calibrated,
                      operating_point_gate=operating_point, keep_decision_path=comparable_calibrated and operating_point)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
