"""Run the same candidate checkpoint through the RTM readout and text path."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import re
import signal
from statistics import mean
import sys
from threading import BoundedSemaphore
from time import monotonic

from safetensors.torch import load_file
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from rtm_model.memory import RelationMemory
from rtm_model.qwen import PersistentRTM, valid_calibration
from rtm_model.schema_memory import SchemaRTM
from rtm_model.tool_schema import ToolSchema
from rtm_service import ROOT
from rtm_service.model import QwenRuntime, result
from qwen35_checkpoint import AFTER_LAYER
from qwen_bridge import QwenBridge
from qwen_joint_pair_receipts import load_weights
from qwen_joint_triple_readout import CALIBRATION, fit_coefficients
from qwen_physical_lora import encode
from rtm_instruct_backbone_contract import CANDIDATE, CANDIDATE_REVISION, sha256 as hash_file
from rtm_multilingual_isolation import QUESTIONS
from rtm_schema_categorical import DECLARATION, execute


WEIGHTS = "model.safetensors-00001-of-00001.safetensors"
WEIGHTS_DIGEST = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"


class InstructRuntime(QwenRuntime):
    def __init__(self, checkpoint):
        assert hash_file(checkpoint / WEIGHTS) == WEIGHTS_DIGEST
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest")
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
        self.tokenizer.padding_side = "left"
        self.model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
            checkpoint, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32,
            attn_implementation="eager", output_loading_info=True,
        )
        assert not any(loading[name] for name in ("missing_keys", "mismatched_keys", "error_msgs")), loading
        assert all(key.startswith("mtp.") for key in loading["unexpected_keys"]), loading
        self.model.eval().requires_grad_(False)
        self.slot = BoundedSemaphore(1)
        self.columns = [self.tokenizer(word, add_special_tokens=False).input_ids[0] for word in (" no", " yes")]
        assert self.columns == [874, 9542]
        reference, parent = result(183), result(145)
        weights = parent["stages"][1]["data"]["weights"]
        assert weights["sha256"] == reference["weightsDigest"]
        self.bridge = QwenBridge(f"model.language_model.layers.{AFTER_LAYER}").eval().requires_grad_(False)
        self.bridge.load_state_dict(load_weights(ROOT / "research" / "models", weights), strict=True)
        _, self.centers, self.slopes = fit_coefficients({"oddsByLeft": reference["reports"][0]["calibration"]}, CALIBRATION)
        self.schema_calibration_identity = {"checkpoint": CANDIDATE, "revision": CANDIDATE_REVISION, "calibration": 183}


def attach(runtime, weights):
    memory = RelationMemory().eval().requires_grad_(False)
    memory.load_state_dict(load_file(weights), strict=True)
    return PersistentRTM(runtime, memory, hash_file(weights), "instruct-diagnostic").eval()


def readout(attached):
    runtime_model = attached.backbone
    batch = encode(attached.tokenizer, ["The catalogue entry is", "조회 결과는 다음과 같다"])
    with torch.inference_mode():
        baseline = runtime_model(**batch, use_cache=False, logits_to_keep=1).logits
    low, high = attached.decode_schema_outcomes()
    compared = attached(**batch, use_cache=False, logits_to_keep=1).logits
    error = (low**2 + (1 - high)**2) / 2
    return {"probabilities": [low, high], "brier": error, "isolatedLogits": torch.equal(baseline, compared),
            "qualityGate": valid_calibration((low, high)) and error <= 0.08}


def neutral_read(attached, points):
    queries = attached.memory.key.weight.new_zeros((len(points), attached.memory.key.in_features))
    with torch.inference_mode():
        return attached.read_qwen(queries, queries.new_tensor(points))


def recalibrate(attached):
    train = (0.1, 0.25, 0.4, 0.6, 0.75, 0.9)
    withheld = (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95)
    attached.centers[0, 0] = 0
    attached.slopes[0, 0] = 1
    odds = neutral_read(attached, train).logit()
    target = torch.tensor(train, dtype=torch.float64).logit()
    design = torch.stack((odds, torch.ones_like(odds)), dim=1)
    slope, bias = torch.linalg.lstsq(design, target).solution.tolist()
    assert slope > 0 and torch.isfinite(odds).all()
    attached.centers[0, 0] = -bias / slope
    attached.slopes[0, 0] = slope
    actual = neutral_read(attached, withheld).tolist()
    mae = mean(abs(p - q) for p, q in zip(actual, withheld, strict=True))
    return {"center": -bias / slope, "slope": slope, "withheld": list(zip(withheld, actual, strict=True)),
            "mae": mae, "qualityGate": mae <= 0.12, **{"endpoints": readout(attached)}}


def tool_cases(attached):
    modes = ("diff", "link", "pack", "push")
    schema = ToolSchema({**DECLARATION, "$defs": {"operation": {"enum": list(modes)}}}, categorical=True)
    records = []
    for world in range(8):
        limit, blocked = 1 + world // 4, modes[world % 4]
        inputs = list(product(modes, range(6)))
        Random(f"rtm/252/instruct/{world}").shuffle(inputs)
        approved = [{"job": {"operation": key, "units": size}} for key, size in inputs]
        grid = [schema.measure(payload, context={}) for payload in approved]
        study = SchemaRTM(attached, schema.digest, grid, compound=True)
        seen = {inputs.index((mode, limit + 1)) for mode in (blocked, modes[(world + 1) % 4])}
        for i in sorted(seen):
            study.observe(f"initial-{i}", i, execute(approved[i], blocked, limit, True))
        latest = None
        for _ in range(4):
            plan = study.plan()
            if plan is None:
                break
            truth = execute(approved[plan.point], blocked, limit, True)
            latest = (f"probe-{plan.point}", truth)
            study.record(latest[0], plan, truth)
            seen.add(plan.point)
        assert latest is not None
        holdout = sorted(set(range(len(grid))) - seen)
        _, predictions = study.forecast(holdout)
        study.correct(latest[0], 1 - latest[1])
        study.correct(*latest)
        assert study.forecast(holdout)[1] == predictions
        outcome = [execute(approved[i], blocked, limit, True) for i in holdout]
        records.extend(((0.5 if value is None else value) - truth)**2
                       for value, truth in zip(predictions, outcome, strict=True))
    return {"withheld": len(records), "brier": mean(records), "exactCorrection": True, "qualityGate": mean(records) <= 0.08}


def chat(runtime, device):
    rows = [(language, prompt, expected) for language, cases in QUESTIONS.items() for prompt, expected in cases]
    tokenizer = runtime.tokenizer
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
               for _, prompt, _ in rows]
    model = runtime.model.to(device)
    batch = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(**batch, max_new_tokens=16, use_cache=True, do_sample=False,
                                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    answers = tokenizer.batch_decode(output[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
    judged = {language: [] for language in QUESTIONS}
    for (language, _, expected), answer in zip(rows, answers, strict=True):
        first = re.search(r"(?<!\d)\d{3}(?!\d)", answer)
        judged[language].append({"expected": expected, "decoded": answer, "correct": bool(first and int(first[0]) == expected)})
    counts = {language: sum(entry["correct"] for entry in entries) for language, entries in judged.items()}
    return {"correct": sum(counts.values()), "total": len(rows), "byLanguage": counts, "results": judged,
            "qualityGate": sum(counts.values()) >= 13 and min(counts.values()) >= 3}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--chat-device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--recalibrate", action="store_true")
    args = parser.parse_args()
    signal.alarm(420)
    began = monotonic()
    runtime = InstructRuntime(args.checkpoint)
    attached = attach(runtime, args.weights)
    relation = recalibrate(attached) if args.recalibrate else readout(attached)
    trials = tool_cases(attached) if args.recalibrate else {}
    neutral = relation["endpoints"] if args.recalibrate else relation
    print(json.dumps({"neutral": relation, "tools": trials}), file=sys.stderr, flush=True)
    language = chat(runtime, args.chat_device)
    passed = relation["qualityGate"] and neutral["qualityGate"] and neutral["isolatedLogits"] and language["qualityGate"]
    if args.recalibrate:
        passed = passed and trials["qualityGate"]
    print(json.dumps({"run": 252 if args.recalibrate else 251, "seconds": monotonic() - began,
                      "decision": "keep" if passed else "discard",
                      "checkpoint": CANDIDATE, "revision": CANDIDATE_REVISION, "chatDevice": args.chat_device,
                      "fixtureSha256": sha256(json.dumps(QUESTIONS, ensure_ascii=False).encode()).hexdigest(),
                      "neutralReadout": relation, "actualTool": trials, "multilingual": language}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
