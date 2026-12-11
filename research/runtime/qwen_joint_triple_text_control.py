import argparse
from fractions import Fraction
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from math import fsum, isfinite, lcm
from pathlib import Path
import platform
import signal
import sys
from time import monotonic

import torch

from qwen35_checkpoint import AFTER_LAYER, FILES, MODEL, REVISION, load_checkpoint
from qwen_bridge import QwenBridge
from qwen_joint_pair import BATCH, INFERENCE_BATCH, REPEATS, examples, model_input, parent_record, teacher
from qwen_joint_pair import QUESTIONS as TRAIN_QUESTIONS
from qwen_joint_pair_cue import scales
from qwen_joint_pair_dispatch import probability
from qwen_joint_pair_receipts import load_weights, publish, read_receipts
from qwen_joint_triple_readout import CALIBRATION, CONTEXTS, POINTS, QUESTIONS, STATES, addressed, decoder_for
from qwen_joint_triple_transfer import RESULTS, TOOLS, observe
from qwen_physical_lora import encode, logits, train_lora
from two_mode_factorized import verify_or_print


CAP = {"cuda": 540, "cpu": 1200}
TRAIN_TOKEN_CAP = 20000
FIXED_DENOMINATOR = lcm(16, 7, 9, 11, 13)
ARMS = ("addressed", "textFrozen", "textLoRA")
TEXT = ARMS[1:]


def arm_names(run):
    return (*ARMS[:2], "textDoRA") if run == "163" else ARMS


def prompt(question, p, *, fixed=False):
    ratio = Fraction(p).limit_denominator(40)
    assert abs(float(ratio) - p) <= 1e-12
    if fixed:
        scaled = ratio * FIXED_DENOMINATOR
        assert scaled.denominator == 1
        rate = f"{scaled.numerator:06d}/{FIXED_DENOMINATOR}"
    else:
        rate = f"{ratio.numerator}/{ratio.denominator}"
    return f"Selected failure rate: {rate}. {question}"


def render_training(features, *, fixed=False):
    cue, n, diagonal = map(int, features)
    probability = (diagonal if cue else n - diagonal) / n
    return prompt(TRAIN_QUESTIONS[0].format(cue=cue), probability, fixed=fixed)


def point_sets(evidence):
    held = [set(), set()]
    for row in evidence["rows"]:
        for idx, (a, b) in enumerate(CONTEXTS):
            held[a].update((b, row[state]["forecast"][idx]) for state in STATES)
    anchor = {(b, p) for p in CALIBRATION for b in (0, 1)}
    return [[sorted(values if arm == "addressed" else values | anchor) for values in held] for arm in ARMS]


def measure(checkpoint, weights, device, evidence, support, identity, fit_receipt):
    import transformers

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer = load_checkpoint(checkpoint)
    model.to(device)
    signal.alarm(CAP[device.type])
    started = monotonic()
    tokenizer.padding_side = "left"
    answer = [tokenizer(word, add_special_tokens=False).input_ids for word in (" no", " yes")]
    assert all(len(row) == 1 for row in answer) and answer[0] != answer[1]
    ids = [row[0] for row in answer]
    layer_path = f"model.language_model.layers.{AFTER_LAYER}"
    projection = model.get_submodule(layer_path).self_attn.o_proj
    original = projection.weight
    bridge = QwenBridge(layer_path).to(device)
    bridge.load_state_dict(weights, strict=True)
    training = examples(support["train"]) * REPEATS
    features = torch.tensor([row[:3] for row in training], dtype=torch.float32) * 4
    expected = teacher(training).to(dtype=torch.float32, device=device)
    targets = torch.stack((1 - expected, expected), dim=1)
    assert len(training) == 336 and len(training) // BATCH == 56
    run = identity["run"]
    arms = arm_names(run)
    fixed = run in ("161", "163")
    use_dora = run == "163"

    def progress(steps):
        print(f"{run}: {steps}/56 LoRA updates at {monotonic() - started:.1f}s", file=sys.stderr, flush=True)

    print(f"{run}: fitting matched {arms[2]} on {device.type}", file=sys.stderr, flush=True)
    merged, fit = train_lora(model, projection, tokenizer, ids, features, targets,
                             render=partial(render_training, fixed=fixed), token_cap=TRAIN_TOKEN_CAP,
                             progress=progress, use_dora=use_dora)
    training_done = monotonic()
    receipt = {}
    if fit_receipt:
        buffer = BytesIO()
        torch.save({"identity": identity, "fit": fit, "o_proj.weight": merged.detach().cpu()}, buffer)
        payload = buffer.getvalue()
        publish(fit_receipt, payload)
        receipt = {"fitReceiptSha256": sha256(payload).hexdigest()}
    print(f"{run}: {arms[2]} fit completed at {training_done - started:.1f}s", file=sys.stderr, flush=True)
    points = point_sets(evidence)

    @torch.no_grad()
    def read(arm, pairs, question):
        answers = []
        for i in range(0, len(pairs), INFERENCE_BATCH):
            batch_pairs = pairs[i:i + INFERENCE_BATCH]
            if arm == "addressed":
                prompts, memory = model_input([addressed(b, p) for b, p in batch_pairs], question, arm, device)
            else:
                prompts = [prompt(question.format(cue=b), p, fixed=fixed) for b, p in batch_pairs]
            batch = encode(tokenizer, prompts).to(device)
            if arm == "addressed":
                raw = bridge.logits(model, batch.input_ids, memory, attention_mask=batch.attention_mask,
                                    position_ids=batch.position_ids)
            else:
                raw = logits(model, batch)
            odds = raw[:, ids].diff(dim=1).flatten().double().tolist()
            answers.extend(zip(odds, batch.attention_mask.sum(dim=1).tolist(), strict=True))
        return answers

    reports = []
    try:
        for question in QUESTIONS:
            report = {}
            for arm, by_a in zip(arms, points, strict=True):
                projection.weight = merged if arm == arms[2] else original
                report[arm] = [read(arm, pairs, question.replace("{a}", str(a))) for a, pairs in enumerate(by_a)]
            reports.append(report)
            print(f"{run}: wording {len(reports)} completed at {monotonic() - started:.1f}s", file=sys.stderr, flush=True)
    finally:
        projection.weight = original
    seconds = monotonic() - started
    signal.alarm(0)
    assert seconds <= CAP[device.type] and all(not parameter.requires_grad for parameter in model.parameters())
    hardware = ({"gpu": torch.cuda.get_device_name(device), "cuda": torch.version.cuda} if device.type == "cuda"
                else {"system": platform.system(), "architecture": platform.machine()})
    return {"model": MODEL, "revision": REVISION, "files": FILES, **hardware, "device": device.type,
            "precision": "float32", "pytorch": torch.__version__, "transformers": transformers.__version__,
            "seconds": seconds, "trainingStageSeconds": training_done - started,
            "evaluationStageSeconds": seconds - (training_done - started), "fit": fit, "reports": reports, **receipt}


def calibrators(report, original, points, arms):
    tables = {arm: [dict(zip(keys, observations, strict=True)) for keys, observations in
                    zip(by_a, report[arm], strict=True)] for arm, by_a in zip(arms, points, strict=True)}
    assert all(isfinite(odds) and isinstance(tokens, int) and tokens > 0 for by_a in tables.values()
               for table in by_a for odds, tokens in table.values())
    _, addressed_slopes = decoder_for(original)
    anchors = {"addressed": [values[2 * POINTS.index(0.5):2 * POINTS.index(0.5) + 2]
                             for values in original["oddsByLeft"]]}
    slopes = {"addressed": addressed_slopes}
    targets = torch.tensor([p for p in CALIBRATION for _ in (0, 1)], dtype=torch.float64)
    for arm in arms[1:]:
        anchors[arm] = [[table[b, 0.5][0] for b in (0, 1)] for table in tables[arm]]
        slopes[arm] = [scales([table[b, p][0] for p in CALIBRATION for b in (0, 1)], targets, neutral)["byCue"]
                       for table, neutral in zip(tables[arm], anchors[arm], strict=True)]

    def decode(arm, a, b, p):
        odds, tokens = tables[arm][a][b, p]
        return probability(odds, anchors[arm][a][b], slopes[arm][a][b]), tokens

    return decode, slopes


def score(record, evidence, calibrated, lora_control=None):
    assert (record["model"], record["revision"], record["files"], record["precision"], record["transformers"]) == (
        MODEL, REVISION, FILES, "float32", "5.14.0")
    device = record["device"]
    assert 0 < record["trainingStageSeconds"] < record["seconds"] <= CAP[device]
    assert abs(fsum((record["trainingStageSeconds"], record["evaluationStageSeconds"])) - record["seconds"]) <= 1e-12
    if device == "cuda":
        assert record["gpu"] == "NVIDIA GB10"
    else:
        assert (record["system"], record["architecture"]) == ("Darwin", "arm64")
    arms = arm_names(record["run"])
    fit = record["fit"]
    expected = 65536 if record["run"] == "163" else 64512
    assert fit["parameters"] == expected and fit["rank"] == 21
    if record["run"] == "163":
        assert fit["magnitudeParameters"] == 1024 and lora_control is not None
    assert len(fit["trainLoss"]) == 56 and all(isfinite(loss) and loss >= 0 for loss in fit["trainLoss"])
    assert 0 < fit["inputTokens"] <= fit["paddedTokens"] <= TRAIN_TOKEN_CAP
    assert 0 <= fit["mergedMaxLogOddsError"] <= 2e-4

    points, groups = point_sets(evidence), []
    lora_groups = {(group["tool"], group["wording"]): group for group in lora_control["scores"]["groups"]} if lora_control else {}
    for question, report, original in zip(QUESTIONS, record["reports"], calibrated["reports"], strict=True):
        decode, slopes = calibrators(report, original, points, arms)
        for tool in TOOLS:
            rows = [row for row in evidence["rows"] if row["tool"] == tool]
            entries = []
            for row in rows:
                for index, (a, b) in enumerate(CONTEXTS):
                    p = [row[state]["forecast"][index] for state in STATES]
                    results = {arm: [decode(arm, a, b, value) for value in p] for arm in arms}
                    entries.append((row["support"][index], p[0], results))
            weight = sum(n for n, *_ in entries)
            assert weight == 80
            loss = {arm: fsum(n * 2 * (results[arm][0][0] - p)**2 for n, p, results in entries) / weight
                    for arm in arms}
            tokens = {arm: fsum(n * results[arm][0][1] for n, _, results in entries) / weight for arm in arms}
            restore = {arm: max(abs(results[arm][0][0] - results[arm][2][0]) for _, _, results in entries)
                       for arm in arms}
            dora = {}
            if lora_control is not None:
                prior = lora_groups[tool, question]
                loss["textLoRA"] = prior["excessBrier"]["textLoRA"]
                assert prior["weightedInputTokens"]["textLoRA"] == tokens["textDoRA"]
                dora = {"DoRABrierGainVsLoRA": loss["textLoRA"] - loss["textDoRA"]}
            advantage = min(value for arm, value in loss.items() if arm != "addressed") - loss["addressed"]
            saving = min(1 - tokens["addressed"] / tokens[arm] for arm in arms[1:])
            keep = loss["addressed"] <= 0.02 and advantage >= -0.002 and restore["addressed"] <= 1e-6 and saving >= 0.25
            groups.append({"tool": tool, "wording": question, "calibrationSlopes": slopes, "excessBrier": loss,
                           "advantageVsBestText": advantage, "weightedInputTokens": tokens,
                           "minimumTokenSaving": saving, "restoreError": restore, "keep": keep, **dora})
    return {"groups": groups, "keep": len(groups) == 4 and all(row["keep"] for row in groups)}


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    parser.add_argument("--cpu-control", action="store_true")
    parser.add_argument("--run", choices=("159", "160", "161", "163"), default="159")
    parser.add_argument("--fit-receipt", type=Path)
    args = parser.parse_args()
    evidence = observe()
    transfer = json.loads((RESULTS / "rtm-autoresearch-158.json").read_bytes())
    assert transfer["evidenceDigest"] == evidence["evidenceDigest"] and transfer["physicalCalls"] == evidence["calls"]
    raw = sys.stdin.buffer.read()
    support = json.loads(raw)
    assert support["schema"] == "rtm/m4-pair-lm-fixture/1"
    digest = sha256(raw).hexdigest()
    parent, binding, parent_digest = parent_record(digest)
    saved_weights = parent["stages"][1]["data"]["weights"]
    calibration = (RESULTS / "rtm-autoresearch-157.json").read_bytes()
    archived = json.loads(calibration)
    assert archived["weightsDigest"] == saved_weights["sha256"] and archived["parentDigest"] == parent_digest
    assert archived["calibrationFixtureDigest"] == digest and archived["run"] == "157" and archived["scores"]["keep"]
    identity = {"run": args.run, "calibrationFixtureDigest": digest, "parentDigest": parent_digest,
                "weightsDigest": saved_weights["sha256"], "calibrationArtifactDigest": sha256(calibration).hexdigest(),
                "physicalCalls": evidence["calls"], "evidenceDigest": evidence["evidenceDigest"]}
    if args.run == "161":
        control = (RESULTS / "rtm-autoresearch-160.json").read_bytes()
        reduced = json.loads(control)
        assert reduced["run"] == "160" and all(reduced[key] == value for key, value in identity.items() if key != "run")
        identity.update(textDenominator=FIXED_DENOMINATOR, reducedFractionArtifactDigest=sha256(control).hexdigest())
    lora = None
    if args.run == "163":
        control = (RESULTS / "rtm-autoresearch-161.json").read_bytes()
        lora = json.loads(control)
        assert lora["run"] == "161" and all(lora[key] == value for key, value in identity.items() if key != "run")
        assert lora["textDenominator"] == FIXED_DENOMINATOR
        identity.update(textDenominator=FIXED_DENOMINATOR, loraArtifactDigest=sha256(control).hexdigest())
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in identity.items())
        if record.get("status") == "incomplete":
            assert args.run == "159" and record["device"] == "cuda" and record["preflight"]["gpu"] == "NVIDIA GB10"
            assert record["exitStatus"] == 142 and record["postLoadCapSeconds"] == CAP["cuda"]
            assert record["interruptedStage"] == "textLoRAFit" and record["fitCompleted"] is False
            assert record["completedWordings"] == 0 and record["scores"] is None
            assert len(bytes.fromhex(record["logSha256"])) == 32
            return
    else:
        if not args.parent_receipts:
            parser.error("--checkpoint requires --parent-receipts")
        if args.run in ("160", "161", "163") and (not args.cpu_control or not args.fit_receipt):
            parser.error(f"run {args.run} requires --cpu-control and --fit-receipt")
        assert read_receipts(args.parent_receipts, binding) == parent["stages"], "changed parent receipts"
        weights = load_weights(args.parent_receipts, saved_weights)
        device = torch.device("cpu" if args.cpu_control else "cuda:0")
        if device.type == "cuda":
            torch.cuda.init()
        record = {**identity, **measure(args.checkpoint, weights, device, evidence, support, identity, args.fit_receipt)}
    if args.run in ("160", "161", "163"):
        assert record["device"] == "cpu" and len(bytes.fromhex(record["fitReceiptSha256"])) == 32
    scores = score(record, evidence, archived, lora)
    if args.run == "161":
        changes = []
        for old, current in zip(reduced["scores"]["groups"], scores["groups"], strict=True):
            assert (old["tool"], old["wording"]) == (current["tool"], current["wording"])
            changes.append({"tool": current["tool"], "wording": current["wording"],
                            "BrierGainByTextArm": {arm: old["excessBrier"][arm] - current["excessBrier"][arm]
                                                   for arm in TEXT}})
        scores["formatChanges"] = changes
    verify_or_print({**record, "scores": scores}, args.verify)


if __name__ == "__main__":
    main()
