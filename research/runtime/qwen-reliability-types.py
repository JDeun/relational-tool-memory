import hashlib
import json
import math
import platform
import signal
import sys
from time import monotonic

import torch

import paired_question_evaluation as question
from paired_reliability import generate_source
from paired_type_evaluation import ARCHIVE, evaluate, evaluation_grid, histogram, read_fixture
from qwen_bridge import MODEL, REVISION, fit_affine, fit_memory_bridge, load_checkpoint


PROMPT = "Will the restored record fail? Answer:"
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


def log_odds(model, bridge, prefix, ids, hists, typed):
    result = []
    with torch.no_grad():
        for batch in memory(hists, typed).split(EVAL_BATCH):
            logits = bridge.logits(model, prefix.repeat(len(batch), 1), batch)[:, ids].double()
            result.extend((logits[:, 1] - logits[:, 0]).tolist())
    return result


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

    def off(tokens):
        with torch.no_grad():
            logits = model(tokens, use_cache=False, logits_to_keep=1).logits[0, -1, ids].double()
            return (logits[1] - logits[0]).item()

    frozen = off(prefix)
    readouts = {}
    for key, prompt in question.QUESTIONS.items():
        tokens = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        readouts[key] = {"active": log_odds(model, bridge, tokens, ids, grid, True), "off": off(tokens), "tokens": tokens.shape[-1]}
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


def main():
    assert sys.argv[1:] in ([], ["--question-polarity"])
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
