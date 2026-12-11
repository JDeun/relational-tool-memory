import argparse
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
import signal
import sys
from time import monotonic

import torch
from torch.nn.functional import cross_entropy

from qwen35_checkpoint import FILES, MODEL, REVISION
from qwen_gb10_nf4_probe import DEVICE, LAYER, PACKAGES, load_backbone, lora_for, training_batch
from qwen_joint_pair import BATCH, INFERENCE_BATCH, REPEATS, examples, parent_record
from qwen_joint_triple_readout import CONTEXTS, QUESTIONS, STATES
from qwen_joint_triple_text_control import FIXED_DENOMINATOR, calibrators, point_sets, prompt
from qwen_joint_triple_transfer import RESULTS, TOOLS, observe
from qwen_physical_lora import RANK, encode, logits


CAP = 420
PRECISIONS = ("bf16", "nf4")


def measure(checkpoint, rows, evidence, precision):
    model, tokenizer, answer_ids, projection, hardware = load_backbone(checkpoint, nf4=precision == "nf4")
    print(f"165 {precision}: checkpoint ready", file=sys.stderr, flush=True)
    loaded = monotonic()
    apply, parameters, optimizer = lora_for(projection)
    assert sum(p.numel() for p in parameters) == 64512
    batches = [training_batch(tokenizer, rows[index:index + BATCH]) for index in range(0, len(rows), BATCH)]
    input_tokens = sum(batch.attention_mask.sum().item() for batch, _ in batches)
    padded_tokens = sum(batch.input_ids.numel() for batch, _ in batches)
    losses = []
    reports = []
    _, points, _ = point_sets(evidence)
    with projection.register_forward_hook(apply):
        for batch, targets in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(logits(model, batch)[:, answer_ids].float(), targets)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
            optimizer.step()
            losses.append(loss.item())
            if len(losses) % 8 == 0:
                print(f"165 {precision}: {len(losses)}/56 updates", file=sys.stderr, flush=True)
        trained = monotonic()
        with torch.no_grad():
            for question in QUESTIONS:
                report = []
                for a, by_a in enumerate(points):
                    answers = []
                    for start in range(0, len(by_a), INFERENCE_BATCH):
                        texts = [prompt(question.format(a=a, cue=b), p, fixed=True)
                                 for b, p in by_a[start:start + INFERENCE_BATCH]]
                        batch = encode(tokenizer, texts).to(DEVICE)
                        odds = logits(model, batch)[:, answer_ids].double().diff(dim=1).flatten().tolist()
                        answers.extend(zip(odds, batch.attention_mask.sum(dim=1).tolist(), strict=True))
                    report.append(answers)
                reports.append(report)
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    return {**hardware, "precision": precision, "rank": RANK, "parameters": sum(p.numel() for p in parameters),
            "trainLoss": losses, "inputTokens": input_tokens, "paddedTokens": padded_tokens, "reports": reports,
            "trainingSeconds": trained - loaded, "evaluationSeconds": monotonic() - trained,
            "peakAllocatedBytes": torch.cuda.max_memory_allocated(DEVICE),
            "peakReservedBytes": torch.cuda.max_memory_reserved(DEVICE)}


def validate(record, identity, precision):
    assert all(record[key] == value for key, value in identity.items())
    assert (record["precision"], record["gpu"], record["computeCapability"]) == (precision, "NVIDIA GB10", [12, 1])
    assert record["packages"] == PACKAGES and record["computeDtype"] == "torch.bfloat16"
    assert (record["system"], record["architecture"]) == ("Linux", "aarch64")
    if precision == "nf4":
        assert record["quantizedLinearCount"] > 0 and record["doubleQuant"] is True
        assert (record["quantType"], record["storageDtype"]) == ("nf4", "torch.uint8")
    else:
        assert record["quantizedLinearCount"] == 0 and record["doubleQuant"] is False
        assert (record["quantType"], record["storageDtype"]) == (None, "torch.bfloat16")
    assert (record["rank"], record["parameters"]) == (21, 64512)
    assert len(record["trainLoss"]) == 56 and all(isfinite(x) and x >= 0 for x in record["trainLoss"])
    assert 0 < record["inputTokens"] <= record["paddedTokens"] <= 20000
    assert 0 < record["trainingSeconds"] + record["evaluationSeconds"] < record["seconds"] <= CAP
    assert 0 < record["peakAllocatedBytes"] <= record["peakReservedBytes"]


def score(records, identity, evidence):
    bf16, nf4 = records
    for record, precision in zip(records, PRECISIONS, strict=True):
        validate(record, identity, precision)
    assert all(bf16[key] == nf4[key] for key in ("inputTokens", "paddedTokens", "cuda", "pytorch"))
    points = point_sets(evidence)
    archive, cpu_lora, cpu_dora = [json.loads((RESULTS / f"rtm-autoresearch-{run}.json").read_bytes())
                                  for run in (157, 161, 163)]
    assert all(record["parentDigest"] == identity["parentDigest"] for record in (archive, cpu_lora, cpu_dora))
    groups = []
    for question, base, quantized, addressed, original in zip(
        QUESTIONS, bf16["reports"], nf4["reports"], cpu_lora["reports"], archive["reports"], strict=True,
    ):
        arms = ("addressed", *PRECISIONS)
        read, slopes = calibrators({"addressed": addressed["addressed"], "bf16": base, "nf4": quantized},
                                   original, points, arms)
        for tool in TOOLS:
            entries = []
            for row in (item for item in evidence["rows"] if item["tool"] == tool):
                for index, (a, b) in enumerate(CONTEXTS):
                    rates = [row[state]["forecast"][index] for state in STATES]
                    scores = {arm: [read(arm, a, b, p) for p in rates] for arm in arms}
                    assert all(scores["bf16"][i][1] == scores["nf4"][i][1] for i in range(len(STATES)))
                    entries.append((row["support"][index], rates[0], scores))
            weight = sum(n for n, _, _ in entries)
            assert weight == 80
            excess = {arm: fsum(n * 2 * (values[arm][0][0] - p)**2 for n, p, values in entries) / weight
                      for arm in arms}
            restore = {arm: max(abs(values[arm][0][0] - values[arm][2][0]) for _, _, values in entries) for arm in arms}
            cpu = {arm: next(g["excessBrier"][arm] for g in record["scores"]["groups"]
                             if (g["tool"], g["wording"]) == (tool, question))
                   for arm, record in (("textLoRA", cpu_lora), ("textDoRA", cpu_dora))}
            difference = excess["nf4"] - excess["bf16"]
            groups.append({"wording": question, "tool": tool, "excessBrier": excess, "cpuTextExcessBrier": cpu,
                           "nf4BrierDifference": difference, "restoreError": restore, "calibrationSlopes": slopes,
                           "qualityPass": difference <= 0.005 and max(restore.values()) <= 1e-6})
    saving = 1 - nf4["peakAllocatedBytes"] / bf16["peakAllocatedBytes"]
    return {"groups": groups, "peakAllocationSaving": saving,
            "keep": len(groups) == 4 and saving >= 0.15 and all(g["qualityPass"] for g in groups)}


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--combine", type=Path, nargs=2)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--precision", choices=PRECISIONS)
    args = parser.parse_args()
    raw = sys.stdin.buffer.read()
    fixture = json.loads(raw)
    assert fixture["schema"] == "rtm/m4-pair-lm-fixture/1"
    digest = sha256(raw).hexdigest()
    _, _, parent = parent_record(digest)
    evidence = observe()
    transfer = json.loads((RESULTS / "rtm-autoresearch-158.json").read_bytes())
    assert transfer["evidenceDigest"] == evidence["evidenceDigest"] and transfer["physicalCalls"] == evidence["calls"]
    identity = {"run": "165", "model": MODEL, "revision": REVISION, "files": FILES, "trainingFixtureDigest": digest,
                "parentDigest": parent, "evidenceDigest": evidence["evidenceDigest"], "layer": LAYER,
                "batch": BATCH, "textDenominator": FIXED_DENOMINATOR}
    if args.checkpoint:
        if args.precision is None:
            parser.error("--checkpoint requires --precision")
        rows = examples(fixture["train"]) * REPEATS
        assert len(rows) == 336
        started = monotonic()
        signal.alarm(CAP)
        record = {**identity, **measure(args.checkpoint, rows, evidence, args.precision), "seconds": monotonic() - started}
        signal.alarm(0)
        validate(record, identity, args.precision)
        print(json.dumps(record, allow_nan=False, indent=2))
    elif args.combine:
        records = [json.loads(path.read_bytes()) for path in args.combine]
        print(json.dumps({"arms": records, "scores": score(records, identity, evidence)}, allow_nan=False, indent=2))
    else:
        archived = json.loads(args.verify.read_bytes())
        assert archived["scores"] == score(archived["arms"], identity, evidence)


if __name__ == "__main__":
    main()
