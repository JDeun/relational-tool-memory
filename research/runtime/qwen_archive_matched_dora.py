import argparse
from hashlib import sha256
from io import BytesIO
import json
from math import fsum, isfinite
from pathlib import Path
import signal
import sys
from time import monotonic

import torch

from archive_triple_forecast import CONTEXTS, HELD
from qwen35_checkpoint import FILES, MODEL, REVISION, load_checkpoint
from qwen_archive_triple_transfer import cohorts, score
from qwen_bridge import QwenBridge
from qwen_gb10_addressed_precision import LAYER_PATH
from qwen_joint_pair import BATCH, REPEATS, examples, model_input, parent_record, teacher
from qwen_joint_pair import QUESTIONS as TRAIN_QUESTIONS
from qwen_joint_pair_receipts import load_weights, publish, read_receipts
from qwen_joint_triple_readout import CALIBRATION, QUESTIONS, addressed
from qwen_joint_triple_transfer import RESULTS
from qwen_physical_lora import encode, logits, train_lora
from two_mode_factorized import verify_or_print


CAP = 540
TRAIN_TOKEN_CAP = 20_000
ARMS = ("addressed", "textFrozen", "textDoRA")


def render(question, p):
    return f"Selected failure rate: {p:.6f}. {question}"


def training_prompt(features):
    cue, n, diagonal = map(int, features)
    p = (diagonal if cue else n - diagonal) / n
    return render(TRAIN_QUESTIONS[0].format(cue=cue), p)


def shared_value(p):
    value = float(f"{p:.6f}")
    assert abs(value - p) <= 0.000000500000001
    return value


def measure(checkpoint, weights, inputs, support, identity, fit_path, started):
    import transformers

    device = torch.device("cuda:0")
    assert torch.cuda.get_device_name(device) == "NVIDIA GB10"
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    model, tokenizer = load_checkpoint(checkpoint)
    model.to(device)
    tokenizer.padding_side = "left"
    answer = [tokenizer(word, add_special_tokens=False).input_ids for word in (" no", " yes")]
    assert all(len(ids) == 1 for ids in answer) and answer[0] != answer[1]
    answer_ids = [ids[0] for ids in answer]
    bridge = QwenBridge(LAYER_PATH).to(device).requires_grad_(False)
    bridge.load_state_dict(weights, strict=True)
    projection = model.get_submodule(LAYER_PATH).self_attn.o_proj
    original = projection.weight
    training = examples(support["train"]) * REPEATS
    assert len(training) == 336 and len(training) // BATCH == 56
    features = torch.tensor([row[:3] for row in training], dtype=torch.float32) * 4
    expected = teacher(training).to(dtype=torch.float32, device=device)
    targets = torch.stack((1 - expected, expected), dim=1)
    loaded = monotonic()

    def progress(steps):
        print(f"173: {steps}/56 DoRA updates at {monotonic() - started:.1f}s", file=sys.stderr, flush=True)

    merged, fit = train_lora(model, projection, tokenizer, answer_ids, features, targets, render=training_prompt,
                             token_cap=TRAIN_TOKEN_CAP, progress=progress, use_dora=True)
    payload = BytesIO()
    torch.save({"identity": identity, "fit": fit, "o_proj.weight": merged.detach().cpu()}, payload)
    artifact = payload.getvalue()
    publish(fit_path, artifact)
    trained = monotonic()
    print(f"173: fit receipt written at {trained - started:.1f}s", file=sys.stderr, flush=True)

    @torch.no_grad()
    def read(arm, selected, question):
        supplied = [(b, shared_value(p)) for b, p in selected]
        if arm == "addressed":
            prompts, memory = model_input([addressed(b, p) for b, p in supplied], question, arm, device)
            batch = encode(tokenizer, prompts).to(device)
            raw = bridge.logits(model, batch.input_ids, memory, attention_mask=batch.attention_mask,
                                position_ids=batch.position_ids)
        else:
            prompts = [render(question.format(cue=b), p) for b, p in supplied]
            batch = encode(tokenizer, prompts).to(device)
            raw = logits(model, batch)
        odds = raw[:, answer_ids].diff(dim=1).flatten().double().tolist()
        return odds, batch.attention_mask.sum(dim=1).tolist()

    def read_cohort(arm, by_left):
        reports = []
        for question in QUESTIONS:
            rows = [read(arm, selected, question.replace("{a}", str(a))) for a, selected in enumerate(by_left)]
            reports.append({"oddsByLeft": [row[0] for row in rows], "tokensByLeft": [row[1] for row in rows]})
        return reports

    standards = [(b, p) for p in CALIBRATION for b in (0, 1)]
    records = {}
    try:
        for arm in ARMS:
            projection.weight = merged if arm == "textDoRA" else original
            records[arm] = {"calibration": read_cohort(arm, [standards, standards]),
                            "odds": {name: read_cohort(arm, points) for name, points in inputs.items()}}
    finally:
        projection.weight = original
    torch.cuda.synchronize(device)
    assert all(not parameter.requires_grad for parameter in model.parameters())
    end = monotonic()
    return {"gpu": torch.cuda.get_device_name(device), "cuda": torch.version.cuda, "pytorch": torch.__version__,
            "transformers": transformers.__version__, "precision": "float32", "seconds": end - started,
            "loadSeconds": loaded - started, "trainingSeconds": trained - loaded, "evaluationSeconds": end - trained,
            "fit": fit, "fitReceiptSha256": sha256(artifact).hexdigest(), "arms": records,
            "peakAllocatedBytes": torch.cuda.max_memory_allocated(device)}


def assess(record, archive, inputs):
    arms = record["arms"]
    assert tuple(arms) == ARMS
    predictions = {arm: score(result, result, archive, inputs) for arm, result in arms.items()}
    groups = []
    for index, question in enumerate(QUESTIONS):
        for j, cohort in enumerate(archive["groups"]):
            tool = cohort["tool"]
            records = {arm: result["groups"][index * len(archive["groups"]) + j]
                       for arm, result in predictions.items()}
            assert all((item["tool"], item["wording"]) == (tool, question) for item in records.values())
            context_counts = [sum(cohort["heldCounts"][i:i + 2]) for i in range(0, 8, 2)]
            assert sum(context_counts) == HELD
            tokens = {}
            for arm, result in arms.items():
                values = result["odds"][f"{tool}/baseline"][index]["tokensByLeft"]
                counts = [values[a][b] for a, b in CONTEXTS]
                assert all(type(count) is int and count > 0 for count in counts)
                tokens[arm] = sum(weight * count for weight, count in zip(context_counts, counts, strict=True)) / HELD
            assert tokens["textFrozen"] == tokens["textDoRA"]
            candidate = records["addressed"]
            brier = {arm: item["brier"]["addressed"] for arm, item in records.items()}
            brier.update({name: candidate["brier"][name] for name in ("triple", "pair")})
            gap = brier["addressed"] - min(brier[arm] for arm in ARMS[1:])
            saving = min(1 - tokens["addressed"] / tokens[arm] for arm in ARMS[1:])
            groups.append({"tool": tool, "wording": question, "brier": brier, "gapToBestText": gap, "tokens": tokens,
                           "tokenSaving": saving, "repair": {arm: {key: result[key] for key in
                           ("minSignedChange", "unchangedError", "restoreError")} for arm, result in records.items()},
                           "keep": candidate["keep"] and gap <= 0.005 and saving >= 0.25})
    return {"groups": groups, "keep": len(groups) == 4 and all(group["keep"] for group in groups)}


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    parser.add_argument("--fit-receipt", type=Path)
    args = parser.parse_args()
    raw = sys.stdin.buffer.read()
    support = json.loads(raw)
    assert support["schema"] == "rtm/m4-pair-lm-fixture/1"
    digest = sha256(raw).hexdigest()
    parent, binding, parent_digest = parent_record(digest)
    reference = parent["stages"][1]["data"]["weights"]
    archived = (RESULTS / "rtm-autoresearch-168.json").read_bytes()
    archive = json.loads(archived)
    assert archive["run"] == "168" and archive["keep"] and archive["physicalCalls"] == 4640
    inputs = cohorts(archive)
    for group in archive["groups"]:
        clean, dirty = (inputs[f"{group['tool']}/{state}"] for state in ("baseline", "dirty"))
        for a, b in CONTEXTS:
            p, q = clean[a][b][1], dirty[a][b][1]
            assert (q == p and shared_value(q) == shared_value(p)) or (q - p) * (shared_value(q) - shared_value(p)) > 0
    identity = {"run": "173", "model": MODEL, "revision": REVISION, "files": FILES, "layer": LAYER_PATH,
                "fixtureDigest": digest, "parentDigest": parent_digest, "weightsDigest": reference["sha256"],
                "archive168Digest": sha256(archived).hexdigest(), "evidenceDigest": archive["evidenceDigest"]}
    if args.checkpoint:
        if not args.parent_receipts or not args.fit_receipt:
            parser.error("--checkpoint requires --parent-receipts and --fit-receipt")
        assert read_receipts(args.parent_receipts, binding) == parent["stages"]
        weights = load_weights(args.parent_receipts, reference)
        started = monotonic()
        signal.alarm(CAP)
        record = {**identity, **measure(args.checkpoint, weights, inputs, support, identity, args.fit_receipt, started)}
        signal.alarm(0)
    else:
        record = json.loads(args.verify.read_bytes())
    assert all(record[key] == value for key, value in identity.items())
    assert (record["gpu"], record["precision"], record["transformers"]) == ("NVIDIA GB10", "float32", "5.14.0")
    assert 0 < record["seconds"] <= CAP and record["peakAllocatedBytes"] > 0
    phases = [record[key] for key in ("loadSeconds", "trainingSeconds", "evaluationSeconds")]
    assert all(value > 0 for value in phases) and abs(fsum(phases) - record["seconds"]) <= 1e-9
    fit = record["fit"]
    assert (fit["parameters"], fit["rank"], fit["magnitudeParameters"]) == (65_536, 21, 1024)
    assert len(fit["trainLoss"]) == 56 and all(isfinite(loss) and loss >= 0 for loss in fit["trainLoss"])
    assert 0 < fit["inputTokens"] <= fit["paddedTokens"] <= TRAIN_TOKEN_CAP
    assert 0 <= fit["mergedMaxLogOddsError"] <= 2e-4 and len(bytes.fromhex(record["fitReceiptSha256"])) == 32
    verify_or_print({**record, "scores": assess(record, archive, inputs)}, args.verify)


if __name__ == "__main__":
    main()
