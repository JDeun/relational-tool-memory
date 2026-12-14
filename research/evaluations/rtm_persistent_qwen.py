import argparse
from dataclasses import replace
import json
from pathlib import Path
import signal
import sys
from time import monotonic

import torch

from rtm_model.qwen import PersistentRTM
from qwen_joint_triple_readout import QUESTIONS
from qwen_physical_lora import encode
from rtm_function_worlds import World, capability, descriptor
from rtm_persistent_transfer import score


QUERIES = tuple(descriptor(kind, bit, bit, 1) for kind in range(4) for bit in (0, 1))


def answer(model, texts):
    batch = encode(model.tokenizer, texts)
    return model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, model.answer_ids].softmax(dim=-1)[:, 1].tolist()


def measure(model):
    forecasts = {name: [] for name in ("attached", "memory", "base", "sameMemoryInPrompt")}
    expected = []
    questions = [QUESTIONS[0].format(a=row[4], cue=row[5]) for row in QUERIES]
    base = answer(model, questions)
    for index in range(8):
        world = World("qwen-holdout", index)
        for record in world.observations:
            model.observe(record)
        standalone = model.memory.predict(QUERIES)
        forecasts["memory"].extend(standalone)
        forecasts["attached"].extend(model.predict(QUERIES))
        forecasts["base"].extend(base)
        forecasts["sameMemoryInPrompt"].extend(answer(model, [
            f"Based on past observations, the probability of failure is {p:.4f}. {question}"
            for p, question in zip(standalone, questions, strict=True)]))
        expected.extend(world.result(row, f"heldout-{i}", target=True) for i, row in enumerate(QUERIES))
        for record in world.observations:
            model.retract(record.identity)
        print(f"208: completed world {index + 1}/8", file=sys.stderr, flush=True)
    return {name: score(values, expected) for name, values in forecasts.items()}


def verify(model):
    batch = encode(model.tokenizer, ["The capital of France is", "물이 어는 온도는"])
    args = {**batch, "use_cache": False}
    with torch.inference_mode():
        plain = model.backbone(**args).logits
    assert model.predict(QUERIES) == [None] * len(QUERIES)
    world = World("qwen-audit", 0)
    for record in world.observations:
        model.observe(record)
    varying = {capability(event.descriptor) for event in world.observations
               if event.descriptor[-1] and sum(event.descriptor[4:6]) == 1}
    record = next(event for event in world.observations
                  if event.descriptor[4:] == (0, 0, 1) and capability(event.descriptor) in varying)
    queries = [query for query in QUERIES if capability(query) == capability(record.descriptor)]
    before = model.predict(queries)
    snapshot = model.snapshot()
    original_state = model.memory._state_relations.clone()
    changed = replace(record, rejected=1 - record.rejected)
    model.correct(changed)
    change = max(abs(p - q) for p, q in zip(model.predict(queries), before, strict=True))
    assert change > 0 and not torch.equal(model.memory._state_relations, original_state)
    model.correct(record)
    assert torch.equal(model.memory._state_relations, original_state)
    assert model.predict(queries) == before
    model.retract(record.identity)
    model.observe(record)
    assert model.predict(queries) == before
    for event in world.observations:
        if capability(event.descriptor) == 0:
            model.retract(event.identity)
    assert model.predict(QUERIES[:2]) == [None, None]
    model.restore(json.loads(json.dumps(snapshot)))
    assert model.snapshot() == snapshot and model.predict(queries) == before
    assert torch.equal(model(**args).logits, plain)
    print("208: update, replay and bypass audited", file=sys.stderr, flush=True)

    # Two policies use the same physical outcome probabilities with opposite goals.
    minimize_rejection = min(range(len(before)), key=before.__getitem__)
    maximize_rejection = max(range(len(before)), key=before.__getitem__)
    assert minimize_rejection != maximize_rejection and model.snapshot() == snapshot

    model.memory.requires_grad_(True)
    x = torch.tensor([[event.descriptor for event in world.observations]], dtype=torch.float32)
    y = torch.tensor([[event.rejected for event in world.observations]], dtype=torch.float32)
    mass = torch.ones_like(y)
    groups = torch.arange(y.numel()).reshape(y.shape)
    query = torch.tensor([QUERIES[:2]], dtype=torch.float32)
    probabilities = model.memory(x, y, mass, groups, query)[0].sigmoid()
    forecast = model.read_qwen(query[0], probabilities)
    gradients = torch.autograd.grad(forecast.sum(), tuple(model.memory.write.parameters()))
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    gradient = max(float(gradient.abs().max()) for gradient in gradients)
    assert gradient > 0 and all(not p.requires_grad for p in model.backbone.parameters())
    print("208: gradient reached persistent writer", file=sys.stderr, flush=True)
    model.memory.requires_grad_(False)
    for event in world.observations:
        model.retract(event.identity)
    return {"bypassLogitsEqual": True, "emptyAndMissingCapabilityAbstention": True,
            "qwenCorrectionMaximumChange": change, "restorationError": 0.0, "retractionReobserve": True,
            "jsonSnapshotExact": True, "goalsUseSameOutcomeEstimates": True,
            "writerGradientFromFrozenQwen": gradient}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(420)
    started = monotonic()
    model = PersistentRTM.load(args.checkpoint, args.weights, scope="evaluation-208")
    print("208: CPU checkpoint loaded", file=sys.stderr, flush=True)
    audit = verify(model)
    arms = measure(model)
    candidate = arms["attached"]["brier"]
    passed = (arms["base"]["brier"] - candidate >= 0.015 and candidate - arms["memory"]["brier"] <= 0.02
              and arms["attached"]["coverage"] == 1)
    print(json.dumps({"run": 208, "seconds": monotonic() - started, "queries": 64, "worlds": 8,
                      "weightsSha256": model.weights_digest, "baseCheckpoint": "Qwen/Qwen3.5-0.8B-Base",
                      "layer": model.bridge.layer_path, "audit": audit, "arms": arms,
                      "decision": "keep" if passed else "discard"}, indent=2))


if __name__ == "__main__":
    main()
