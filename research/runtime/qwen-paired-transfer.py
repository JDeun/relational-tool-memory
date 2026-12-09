import hashlib
import json
import math
import platform
import signal
import sys
from statistics import mean
from time import monotonic

import torch
from torch.nn.functional import cross_entropy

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


def main():
    payload = sys.stdin.buffer.read()
    data = json.loads(payload)
    train, holdout = data["train"], data["holdout"]
    assert len(train) == STEPS * BATCH
    assert len(holdout) == 2 and all(len(case["rows"]) == 64 for case in holdout)
    assert data["outsideCaptureRejected"] == 16
    assert all(row["id"].startswith("078-word-") for row in train)
    assert all(row["id"].startswith("078-plain_csv-") for case in holdout for row in case["rows"])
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
    with torch.no_grad():
        off = model(prefix, use_cache=False, logits_to_keep=1).logits[0, -1, answer_ids].softmax(dim=-1)[1].item()

    options = {}
    predictions = {}
    for name, corrected in [("raw", False), ("corrected", True)]:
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

        values = []
        with torch.no_grad():
            for case in holdout:
                result = []
                for batch in features(case["rows"], corrected).split(EVAL_BATCH):
                    logits = bridge.logits(model, prefix.repeat(len(batch), 1), batch)
                    result.extend(logits[:, answer_ids].softmax(dim=-1)[:, 1].tolist())
                values.append(result)
        predictions[name] = values
        options[name] = {"parameters": parameters, "training_forwards": STEPS, "backwards": STEPS,
                         "eval_forwards": sum(math.ceil(len(case["rows"]) / EVAL_BATCH) for case in holdout),
                         "train_loss": trajectory, "projection_norm": bridge.projection.double().norm().item()}
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    seconds = monotonic() - computed_at
    signal.alarm(0)
    assert seconds <= MAX_SECONDS

    calibrated = fit_direct(train)
    bound = data["residualBound"]
    setting_and_option = data["settingRate"] + data["localRate"] - 2 * data["settingRate"] * data["localRate"]
    bounded = (2 * bound * (1 - bound), setting_and_option + bound - 2 * setting_and_option * bound)
    scores = []
    for i, case in enumerate(holdout):
        rows = case["rows"]
        probability = {"off": [off] * len(rows), "raw": predictions["raw"][i], "corrected": predictions["corrected"][i],
                       "direct_calibrated": [direct(row, *calibrated) for row in rows],
                       "direct_bound": [direct(row, *bounded) for row in rows]}
        scores.append({"residual": case["residual"], "rows": len(rows),
                       "scores": {name: metrics(values, rows) for name, values in probability.items()},
                       "predictions": probability})
    improved = all(row["scores"]["raw"]["brier"] - row["scores"]["corrected"]["brier"] >= 0.02
                   for row in scores)
    comparable = all(row["scores"]["corrected"]["brier"] <=
                     min(row["scores"][name]["brier"] for name in ["direct_bound", "direct_calibrated"]) + 0.02
                     for row in scores)
    report = {
        "run": "078", "model": MODEL, "revision": REVISION, "platform": f"{platform.system()} {platform.machine()}",
        "pytorch": torch.__version__, "device": "cpu", "dataset_sha256": hashlib.sha256(payload).hexdigest(),
        "outside_capture_rejected": data["outsideCaptureRejected"], "physical_reader_calls": data["physicalReaderCalls"],
        "prompt": PROMPT, "prompt_tokens": prefix.shape[-1], "training_rows": len(train), "compute_seconds": seconds,
        "adapter": options, "direct_errors": {"calibrated": calibrated, "bound": bounded}, "holdout": scores,
        "keep_representation": improved, "keep_decision_path": improved and comparable,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
