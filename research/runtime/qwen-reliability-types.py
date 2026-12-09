import hashlib
import json
import math
import platform
import signal
import sys
from time import monotonic

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

import paired_direction_evaluation as direction
import paired_question_evaluation as question
from paired_reliability import generate_source
from paired_type_evaluation import ARCHIVE, evaluate, evaluation_grid, histogram, read_fixture
from qwen_bridge import MODEL, REVISION, QwenBridge, fit_affine, fit_memory_bridge, load_checkpoint


PROMPT = "Will the restored record fail? Answer:"
TRAIN_PROMPTS = (PROMPT, "Will the restored record succeed? Answer:")
TRAIN_ROWS = 120
BATCH = 6
EVAL_BATCH = 8
MAX_SECONDS = 300


def memory(hists, typed):
    counts = torch.tensor(hists, dtype=torch.float32)
    vector = torch.zeros(len(hists), 64)
    if typed:
        vector[:, :8] = counts[:, :8].sqrt()
    else:
        merged = ((counts[:, :4] + counts[:, 4:8]) / 2).sqrt()
        vector[:, :4] = vector[:, 4:8] = merged
    vector[:, 8] = 2 * counts[:, -1] - 1
    vector *= 8 / math.sqrt(6)
    assert torch.allclose(vector.norm(dim=1), torch.full((len(hists),), 8.))
    return vector


def log_odds(model, bridge, prefix, ids, hists, typed, sign=1):
    result = []
    with torch.no_grad():
        for batch in memory(hists, typed).split(EVAL_BATCH):
            logits = bridge.logits(model, prefix.repeat(len(batch), 1), sign * batch)[:, ids].double()
            result.extend((logits[:, 1] - logits[:, 0]).tolist())
    return result


def inactive_odds(model, tokens, ids):
    with torch.no_grad():
        logits = model(tokens, use_cache=False, logits_to_keep=1).logits[0, -1, ids].double()
        return (logits[1] - logits[0]).item()


def question_transfer(model, tokenizer, prefix, ids, train, grid, physical, payload, computed_at):
    data = (ARCHIVE / "rtm-autoresearch-084.json").read_bytes()
    expected = json.loads(data)
    fixture_hash = hashlib.sha256(payload).hexdigest()
    assert (expected["model"], expected["revision"], expected["fixture_sha256"]) == (MODEL, REVISION, fixture_hash)
    sampled = [histogram(codes, last) for codes, last, _ in train]
    labels = torch.tensor([y for _, _, y in train])
    bridge, adapter = fit_memory_bridge(model, prefix, ids, memory(sampled, True), labels, BATCH)
    assert all(math.isclose(value, archived, rel_tol=0, abs_tol=1e-6)
               for value, archived in zip(adapter["train_loss"], expected["adapter"]["typed"]["train_loss"], strict=True))
    assert math.isclose(adapter["projection_norm"], expected["adapter"]["typed"]["projection_norm"], rel_tol=0, abs_tol=1e-6)
    mapping = expected["adapter"]["typed"]["calibration"]
    original = log_odds(model, bridge, prefix, ids, grid, True)
    probabilities = [question.sigmoid(mapping["scale"] * value + mapping["bias"]) for value in original]
    replay_error = max(abs(a - b) for a, b in zip(probabilities, expected["probabilities"]["typed"], strict=True))
    assert replay_error <= 1e-6

    frozen = inactive_odds(model, prefix, ids)
    readouts = {}
    for key, prompt in question.QUESTIONS.items():
        tokens = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        readouts[key] = {"active": log_odds(model, bridge, tokens, ids, grid, True),
                         "off": inactive_odds(model, tokens, ids), "tokens": tokens.shape[-1]}
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    analysis = question.evaluate(readouts, frozen, physical, expected)
    seconds = monotonic() - computed_at
    signal.alarm(0)
    assert seconds <= MAX_SECONDS
    return {"run": "085", "model": MODEL, "revision": REVISION, "device": "cpu",
            "platform": f"{platform.system()} {platform.machine()}", "pytorch": torch.__version__, "compute_seconds": seconds,
            "fixture_sha256": fixture_hash, "archive_sha256": hashlib.sha256(data).hexdigest(), "adapter": adapter,
            "original_replay_error": replay_error, "original_off": frozen, "prompts": question.QUESTIONS,
            "readouts": readouts, "eval_forwards_per_prompt": math.ceil(len(grid) / EVAL_BATCH), "analysis": analysis}


def grouped_rows(rows):
    return [[row for i, row in enumerate(rows) if i // 2 % 2 == k] for k in range(2)]


def fit_questions(model, ids, prefixes, train, signed):
    bridge = QwenBridge()
    parameters = sum(p.numel() for p in bridge.parameters() if p.requires_grad)
    assert parameters == 66625
    optimizer = torch.optim.Adam(bridge.parameters(), lr=0.002)
    groups = []
    for index, ((tokens, baseline), source) in enumerate(zip(prefixes, grouped_rows(train), strict=True)):
        assert len(source) == 60 and sum(y for _, _, y in source) == 30
        hists = [histogram(codes, last) for codes, last, _ in source]
        labels = torch.tensor([y ^ index for _, _, y in source], dtype=torch.float64)
        sign = -1 if signed and index == 1 else 1
        groups.append((tokens, baseline, sign * memory(hists, True), labels))
    trajectory = []
    half_batch = BATCH // 2
    for start in range(0, len(train) // 2, half_batch):
        stop = start + half_batch
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for tokens, baseline, vectors, labels in groups:
            logits = bridge.logits(model, tokens.repeat(half_batch, 1), vectors[start:stop])[:, ids].double()
            losses.append(binary_cross_entropy_with_logits(logits[:, 1] - logits[:, 0] - baseline, labels[start:stop]))
        loss = torch.stack(losses).mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in bridge.parameters())
        optimizer.step()
        bridge.project()
        trajectory.append(loss.item())
    return bridge, {"parameters": parameters, "train_loss": trajectory, "training_forwards": 2 * len(trajectory),
                    "backwards": len(trajectory), "projection_norm": bridge.projection.double().norm().item()}


def signed_questions(model, tokenizer, ids, train, calibration, grid, physical, payload, computed_at):
    data = (ARCHIVE / "rtm-autoresearch-084.json").read_bytes()
    archived = json.loads(data)
    fixture_hash = hashlib.sha256(payload).hexdigest()
    assert (archived["model"], archived["revision"], archived["fixture_sha256"]) == (MODEL, REVISION, fixture_hash)

    def with_baseline(prompt):
        tokens = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        return tokens, inactive_odds(model, tokens, ids)

    prefixes = [with_baseline(text) for text in TRAIN_PROMPTS]
    held_out = {key: with_baseline(text) for key, text in direction.QUESTIONS.items()}
    adapters, readouts = {}, {}
    for name in direction.CANDIDATES:
        signed = name == "signed"
        bridge, record = fit_questions(model, ids, prefixes, train, signed)
        values, targets = [], []
        for index, ((tokens, baseline), source) in enumerate(zip(prefixes, grouped_rows(calibration), strict=True)):
            assert len(source) == 20 and sum(y for _, _, y in source) == 10
            polarity = 1 - 2 * index
            sign = polarity if signed else 1
            hists = [histogram(codes, last) for codes, last, _ in source]
            values.extend(polarity * (value - baseline) for value in log_odds(model, bridge, tokens, ids, hists, True, sign))
            targets.extend(y for _, _, y in source)
        adapters[name] = {**record, "calibration": fit_affine(values, targets),
                          "calibration_forwards": 2 * math.ceil((len(calibration) // 2) / EVAL_BATCH)}
        readouts[name] = {}
        for key, (tokens, baseline) in held_out.items():
            polarity = -1 if key.endswith("_success") else 1
            sign = polarity if signed else 1
            readouts[name][key] = [polarity * (value - baseline)
                                   for value in log_odds(model, bridge, tokens, ids, grid, True, sign)]
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    analysis = direction.evaluate(readouts, adapters, physical, archived)
    seconds = monotonic() - computed_at
    signal.alarm(0)
    assert seconds <= MAX_SECONDS
    return {"run": "086", "model": MODEL, "revision": REVISION, "device": "cpu", "compute_seconds": seconds,
            "platform": f"{platform.system()} {platform.machine()}", "pytorch": torch.__version__,
            "fixture_sha256": fixture_hash, "archive_sha256": hashlib.sha256(data).hexdigest(), "adapter": adapters,
            "train_prompts": TRAIN_PROMPTS, "test_prompts": direction.QUESTIONS, "readouts": readouts,
            "eval_forwards_per_prompt": math.ceil(len(grid) / EVAL_BATCH), "analysis": analysis}


def main():
    assert sys.argv[1:] in ([], ["--question-polarity"], ["--signed-question"])
    payload = sys.stdin.buffer.read()
    physical = read_fixture(payload)
    _, _, grid = evaluation_grid(physical)
    rows = generate_source()
    source_hash = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    assert source_hash == json.loads((ARCHIVE / "rtm-autoresearch-082.json").read_text())["source_sha256"]
    train, calibration = rows[:TRAIN_ROWS], rows[TRAIN_ROWS:]
    assert len(calibration) == 40
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    model, tokenizer = load_checkpoint()
    prefix = tokenizer(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids
    tokens = [tokenizer.encode(answer, add_special_tokens=False) for answer in (" no", " yes")]
    assert all(len(token) == 1 for token in tokens) and tokens[0] != tokens[1]
    ids = [token[0] for token in tokens]
    computed_at = monotonic()
    signal.alarm(MAX_SECONDS)
    if sys.argv[1:] == ["--question-polarity"]:
        report = question_transfer(model, tokenizer, prefix, ids, train, grid, physical, payload, computed_at)
        print(json.dumps(report, indent=2))
        return
    if sys.argv[1:] == ["--signed-question"]:
        report = signed_questions(model, tokenizer, ids, train, calibration, grid, physical, payload, computed_at)
        print(json.dumps(report, indent=2))
        return
    adapter = {}
    estimates = {}
    for name, typed in [("typed", True), ("pooled", False)]:
        train_hists = [histogram(codes, last) for codes, last, _ in train]
        labels = torch.tensor([y for _, _, y in train])
        bridge, record = fit_memory_bridge(model, prefix, ids, memory(train_hists, typed), labels, BATCH)
        cal_hists = [histogram(codes, last) for codes, last, _ in calibration]
        mapping = fit_affine(log_odds(model, bridge, prefix, ids, cal_hists, typed), [y for _, _, y in calibration])
        test = log_odds(model, bridge, prefix, ids, grid, typed)
        estimates[name] = (torch.tensor(test, dtype=torch.float64) * mapping["scale"] + mapping["bias"]).sigmoid().tolist()
        adapter[name] = {**record, "calibration": mapping, "eval_forwards": math.ceil(len(grid) / EVAL_BATCH),
                         "calibration_forwards": math.ceil(len(calibration) / EVAL_BATCH)}
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    analysis = evaluate(grid, estimates, physical)
    seconds = monotonic() - computed_at
    signal.alarm(0)
    assert seconds <= MAX_SECONDS
    print(json.dumps({"run": "084", "model": MODEL, "revision": REVISION, "device": "cpu",
                      "platform": f"{platform.system()} {platform.machine()}", "pytorch": torch.__version__,
                      "fixture_sha256": hashlib.sha256(payload).hexdigest(), "source_sha256": source_hash,
                      "train_rows": len(train), "calibration_rows": len(calibration), "physical_rows": len(physical),
                      "compute_seconds": seconds, "adapter": adapter, "grid": grid, "probabilities": estimates,
                      "analysis": analysis}, indent=2))


if __name__ == "__main__":
    main()
