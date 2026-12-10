import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import random
import signal
from statistics import median
import sys
from time import monotonic, perf_counter_ns

import torch

from qwen35_checkpoint import AFTER_LAYER, FILES, MODEL, REVISION, load_checkpoint
from qwen_joint_pair_receipts import (
    ARMS, CAP_SECONDS, STAGES, ReceiptWriter, binding, complete_payload, load_weights, read_receipts, stage_order, validate,
)
from qwen_physical_lora import encode, logits, train_lora
from two_mode_factorized import verify_or_print


QUESTIONS = (
    "Given that the first result was {cue}, will the second result be 1? Answer:",
    "The first observation was {cue}. Does step two produce result 1? Answer:",
    "Observation one is {cue}. Predict whether observation two equals 1. Answer:",
)
BATCH = 6
INFERENCE_BATCH = 16
REPEATS = 24


def examples(profiles, revision="clean"):
    return [(cue, profile["n"], profile[revision]["diagonal"], profile[revision]["vector"])
            for profile in profiles for cue in (0, 1)]


def teacher(rows):
    return torch.tensor([(k if cue == 1 else n - k) / n for cue, n, k, _ in rows], dtype=torch.float64)


def text_prompt(features, question):
    cue, n, k = (int(value) for value in features)
    return f"Paired counts 00={k}, 01={n-k}, 10={n-k}, 11={k}. {question.format(cue=cue)}"


def model_input(rows, question, arm, device):
    if arm == "text":
        return [text_prompt(row[:3], question) for row in rows], None
    text = [question.format(cue=cue) for cue, _, _, _ in rows]
    memory = torch.zeros((len(rows), 64), dtype=torch.float32, device=device)
    memory[:, :5] = torch.tensor([[cue, 0.5, 0.5, 0.5, 0.5] for cue, _, _, _ in rows], device=device)
    tables = torch.tensor([vector for _, _, _, vector in rows], dtype=torch.float32, device=device)
    if arm == "table":
        memory[:, 32:] = tables
    else:
        memory[:, 32:37] = torch.stack([table[cue * 5:cue * 5 + 5] for table, (cue, *_) in zip(tables, rows, strict=True)])
        memory[:, 57] = tables[:, 25]
    return text, memory


def slope(odds, target, anchor):
    x = torch.tensor(odds, dtype=torch.float64) - torch.tensor(anchor, dtype=torch.float64).repeat(len(odds) // 2)
    return max(1e-6, (x @ target.logit()).item() / max(1e-12, x.square().sum().item()))


def mapped(values, anchor, scale):
    return ((torch.tensor(values, dtype=torch.float64)
             - torch.tensor(anchor, dtype=torch.float64).repeat(len(values) // 2)) * scale).sigmoid()


def parent_record(fixture_digest):
    raw = (Path(__file__).resolve().parents[1] / "results" / "rtm-autoresearch-145.json").read_bytes()
    parent = json.loads(raw)
    parent_binding = binding(fixture_digest, parent["source"], parent["attempt"])
    assert all(parent[key] == value for key, value in parent_binding.items())
    validate(parent["stages"], parent_binding)
    assert parent["status"] == "incomplete" and parent["exitStatus"] == 142 and parent["postLoadCapSeconds"] == CAP_SECONDS
    assert tuple(row["stage"] for row in parent["stages"]) == STAGES[:5]
    return parent, parent_binding, sha256(raw).hexdigest()


def compare_internal(reports, parent):
    expected = {row["stage"]: row["data"] for row in parent["stages"]}
    errors = {}
    for arm in ARMS[:2]:
        odds_error, probability_error = 0.0, 0.0
        for actual, old in zip(reports[arm], expected[f"{arm}-held"], strict=True):
            comparisons = [(actual[key], old[key]) for key in ("anchor", "calibration")]
            for current, saved in zip(actual["cohorts"], old["cohorts"], strict=True):
                comparisons.extend((current[key], saved[key]) for key in ("clean", "dirty", "restored"))
            for current, saved in comparisons:
                odds_error = max(odds_error, *(abs(x - y) for x, y in zip(current, saved, strict=True)))
                new_p = mapped(current, old["anchor"], old["scale"])
                old_p = mapped(saved, old["anchor"], old["scale"])
                probability_error = max(probability_error, (new_p - old_p).abs().max().item())
        errors[arm] = {"odds": odds_error, "probability": probability_error}
    passed = all(error["odds"] <= 1e-4 and error["probability"] <= 1e-5 for error in errors.values())
    return {"errors": errors, "passed": passed, "reports": reports}


def measure(checkpoint, fixture, receipts=None, parent=None, inherited=None):
    import transformers

    from qwen_bridge import QwenBridge

    device = torch.device("cuda:0")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer = load_checkpoint(checkpoint)
    model.to(device)
    signal.alarm(CAP_SECONDS)
    started = monotonic()

    def elapsed():
        return monotonic() - started

    def stage_log(label):
        print(f"{label} at {elapsed():.1f}s", file=sys.stderr, flush=True)

    environment = {"model": MODEL, "revision": REVISION, "files": FILES, "gpu": torch.cuda.get_device_name(device),
                   "device": "cuda", "precision": "float32", "pytorch": torch.__version__, "cuda": torch.version.cuda,
                   "transformers": transformers.__version__, "trainingBlankForwards": 1}
    if receipts:
        receipts.record("loaded", elapsed(), environment)
    stage_log("Checkpoint ready on CUDA")
    if parent:
        assert environment == parent["stages"][0]["data"], "changed CUDA model environment"
    tokenizer.padding_side = "left"
    layer_path = f"model.language_model.layers.{AFTER_LAYER}"
    projection = model.get_submodule(layer_path).self_attn.o_proj
    original = projection.weight
    ids = [tokenizer(word, add_special_tokens=False).input_ids for word in (" no", " yes")]
    assert all(len(row) == 1 for row in ids) and ids[0] != ids[1]
    ids = [row[0] for row in ids]
    calibration = examples(fixture["train"])
    neutral = [row for row in calibration if row[2] == 8]
    assert len(neutral) == 2
    training = calibration * REPEATS
    p = teacher(training).to(device=device, dtype=torch.float32)
    targets = torch.stack((1 - p, p), dim=1)

    def odds(batch, bridge=None, memory=None):
        if bridge is None:
            raw = logits(model, batch)
        else:
            raw = bridge.logits(model, batch.input_ids, memory, attention_mask=batch.attention_mask,
                                position_ids=batch.position_ids)
        return raw[:, ids].diff(dim=1).flatten()

    def request(rows, question, arm):
        prompts, memory = model_input(rows, question, arm, device)
        batch = encode(tokenizer, prompts).to(device)
        raw = odds(batch, bridges.get(arm), memory)
        return raw, batch.attention_mask.sum(dim=1).tolist()

    bridges, fits, reports = {}, {}, {}
    if not parent:
        train_prompts = [QUESTIONS[0].format(cue=row[0]) for row in training]
        assert train_prompts == train_prompts[:BATCH] * (len(training) // BATCH)
        batch = encode(tokenizer, train_prompts[:BATCH]).to(device)
        with torch.no_grad():
            zero = odds(batch)

    def fit_internal(arm):
        bridge = QwenBridge(layer_path).to(device)
        bridges[arm] = bridge
        optimizer = torch.optim.Adam(bridge.parameters(), lr=0.002)
        _, memory = model_input(calibration, QUESTIONS[0], arm, device)
        loss_log = []
        for rows, labels in zip(memory.repeat(REPEATS, 1).split(BATCH), targets.split(BATCH), strict=True):
            optimizer.zero_grad(set_to_none=True)
            delta = odds(batch, bridge, rows) - zero
            loss = torch.nn.functional.binary_cross_entropy_with_logits(delta, labels[:, 1])
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bridge.parameters())
            optimizer.step()
            bridge.project()
            loss_log.append(loss.item())
        return {"parameters": sum(p.numel() for p in bridge.parameters()), "loss": loss_log,
                "inputTokens": len(loss_log) * batch.attention_mask.sum().item(),
                "paddedTokens": len(loss_log) * batch.input_ids.numel(),
                "projectionNorm": bridge.projection.double().norm().item()}

    def read(rows, question, arm):
        return [value for first in range(0, len(rows), INFERENCE_BATCH)
                for value in request(rows[first:first + INFERENCE_BATCH], question, arm)[0].double().tolist()]

    @torch.no_grad()
    def read_held(arm):
        questions = []
        for question in QUESTIONS[1:]:
            anchor = read(neutral, question, arm)
            raw_train = read(calibration, question, arm)
            scale = slope(raw_train, teacher(calibration), anchor)
            cohorts = [{revision: read(examples(item["profiles"], revision), question, arm)
                        for revision in ("clean", "dirty", "restored")} for item in fixture["held"]]
            questions.append({"anchor": anchor, "calibration": raw_train, "scale": scale, "cohorts": cohorts})
        return questions

    timing_arms = ("addressed", "text")
    samples = {arm: [] for arm in timing_arms}
    tokens = {arm: [] for arm in timing_arms}
    try:
        if parent:
            for arm in ARMS[:2]:
                bridge = QwenBridge(layer_path).to(device)
                bridge.load_state_dict(inherited[arm], strict=True)
                bridges[arm] = bridge
                reports[arm] = read_held(arm)
            replayed = compare_internal(dict(reports), parent)
            receipts.record("internal-replay", elapsed(), replayed)
            assert replayed["passed"], replayed["errors"]
            stage_log("Internal forecasts replayed")

        for arm in ("text",) if parent else ARMS:
            if arm == "text":
                text_features = torch.tensor([row[:3] for row in training], dtype=torch.float32) * 4
                merged, fits[arm] = train_lora(model, projection, tokenizer, ids, text_features, targets,
                                              render=lambda row: text_prompt(row, QUESTIONS[0]), token_cap=20000)
                fitted = {"o_proj.weight": merged}
                projection.weight = merged
            else:
                fits[arm] = fit_internal(arm)
                fitted = bridges[arm].state_dict()
            if receipts:
                receipts.fit(arm, elapsed, fits[arm], fitted)
            stage_log(f"{arm} fit")

            reports[arm] = read_held(arm)
            if receipts:
                receipts.record(f"{arm}-held", elapsed(), reports[arm])
            stage_log(f"{arm} held evaluation")

        with torch.no_grad():
            rng = random.Random(14421)
            for repeat in range(4):
                for row in examples(fixture["held"][0]["profiles"]):
                    order = list(timing_arms)
                    rng.shuffle(order)
                    for arm in order:
                        projection.weight = merged if arm == "text" else original
                        cue = row[0]
                        fit = reports[arm][0]
                        torch.cuda.synchronize(device)
                        begin = perf_counter_ns()
                        result, length = request([row], QUESTIONS[1], arm)
                        ((result.double() - fit["anchor"][cue]) * fit["scale"]).sigmoid().item()
                        torch.cuda.synchronize(device)
                        duration = perf_counter_ns() - begin
                        if repeat:
                            samples[arm].append(duration)
                            tokens[arm].extend(length)
    finally:
        projection.weight = original
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    timing = {"samplesNs": samples, "tokens": tokens}
    seconds = elapsed()
    assert seconds <= CAP_SECONDS
    if receipts:
        receipts.record("timing", seconds, timing)
    signal.alarm(0)
    return {**environment, "seconds": seconds, "fits": fits, "reports": reports, "timing": timing}


def held_comparisons(reports, fixture):
    calibration = teacher(examples(fixture["train"]))
    results = []
    for i, cohort in enumerate(fixture["held"]):
        direct = teacher(examples(cohort["profiles"]))
        wrong_direction = teacher(examples(cohort["profiles"], "dirty")) - direct
        for j, question in enumerate(QUESTIONS[1:]):
            predictions, repairs = {}, {}
            for arm, questions in reports.items():
                fit = questions[j]
                assert isclose(fit["scale"], slope(fit["calibration"], calibration, fit["anchor"]), abs_tol=1e-12)
                current, dirty, restored = (mapped(fit["cohorts"][i][revision], fit["anchor"], fit["scale"])
                                            for revision in ("clean", "dirty", "restored"))
                change = (dirty - current) * wrong_direction.sign()
                repairs[arm] = {"minSignedChange": change.min().item(), "restoreError": (current - restored).abs().max().item()}
                predictions[arm] = current
            predictions["marginal"] = torch.full_like(direct, 0.5)
            excess = {arm: (2 * (forecast - direct).square()).mean().item() for arm, forecast in predictions.items()}
            gain = {arm: value - excess["addressed"] for arm, value in excess.items() if arm != "addressed"}
            results.append({"n": cohort["n"], "wording": question, "excessBrier": excess, "gain": gain,
                            "repairs": repairs})
    return results


def score(record, fixture):
    assert (record["model"], record["revision"], record["files"]) == (MODEL, REVISION, FILES)
    assert (record["gpu"], record["device"], record["precision"], record["transformers"]) == (
        "NVIDIA GB10", "cuda", "float32", "5.14.0")
    assert 0 < record["seconds"] <= CAP_SECONDS and tuple(record["fits"]) == tuple(record["reports"]) == ARMS
    assert record["trainingBlankForwards"] == 1
    for arm, fit in record["fits"].items():
        assert 0 < fit["inputTokens"] <= fit["paddedTokens"] <= 20000
        if arm == "text":
            assert fit["rank"] == 21 and fit["parameters"] == 64512 and len(fit["trainLoss"]) == 56
        else:
            assert fit["parameters"] == 66625 and len(fit["loss"]) == 56 and fit["projectionNorm"] <= 1 / 8

    results = held_comparisons(record["reports"], fixture)
    for row in results:
        gain, repair = row["gain"], row["repairs"]["addressed"]
        row["passQuality"] = (row["excessBrier"]["addressed"] <= 0.02 and gain["text"] >= -0.01 and gain["marginal"] >= 0.05
                              and repair["minSignedChange"] >= 0.001 and repair["restoreError"] <= 1e-6)

    timing = record["timing"]
    a, b = (timing["samplesNs"][arm] for arm in ("addressed", "text"))
    ta, tb = (timing["tokens"][arm] for arm in ("addressed", "text"))
    assert all(len(values) == 48 and min(values) > 0 for values in (a, b, ta, tb))
    reduction = 1 - median(x / y for x, y in zip(a, b, strict=True))
    token_gain = 1 - sum(ta) / sum(tb)
    addressed_wins = sum(row["gain"]["table"] >= 0.01 for row in results)
    quality = all(row["passQuality"] for row in results) and addressed_wins >= 4
    cost = reduction >= 0.20 and token_gain >= 0.25
    return {"rows": results, "addressedWins": addressed_wins, "latencyMedianMs": {"addressed": median(a) / 1e6,
            "text": median(b) / 1e6}, "pairedLatencyGain": reduction, "tokenGain": token_gain,
            "passQuality": quality, "passCost": cost, "keep": quality and cost}


def receipt_report(run_binding, stages, exit_status, preflight, fixture, parent=None):
    validate(stages, run_binding)
    finished = len(stages) == len(stage_order(run_binding))
    assert exit_status != 0 or finished, "successful run without all receipts"
    result = {**run_binding, "postLoadCapSeconds": CAP_SECONDS, "exitStatus": exit_status, "preflight": preflight,
              "status": "scored" if finished else "incomplete", "stages": stages,
              "scoredConditions": 6 if finished else 0}
    if parent:
        result["pairedBudgetSeconds"] = parent["postLoadCapSeconds"] + CAP_SECONDS
        if len(stages) >= 2:
            replay = stages[1]["data"]
            recalculated = compare_internal(replay["reports"], parent)
            assert replay["passed"] == recalculated["passed"]
            assert all(isclose(value, recalculated["errors"][arm][field], abs_tol=1e-12)
                       for arm, errors in replay["errors"].items() for field, value in errors.items())
            if not finished and replay["passed"]:
                rows = held_comparisons(replay["reports"], fixture)
                wins = sum(row["gain"]["table"] >= 0.01 for row in rows)
                result["internalComparison"] = {"rows": rows, "addressedWins": wins, "requiredWins": 4,
                                                "adoptionRuledOutByInternalComparison": wins < 4}
    if finished:
        result["scores"] = score(complete_payload(stages, parent), fixture)
    return result


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--collect", type=Path, help="collect an attempt's preflight, exit status and durable receipts")
    action.add_argument("--verify", type=Path)
    parser.add_argument("--receipt-dir", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    parser.add_argument("--source")
    parser.add_argument("--attempt")
    args = parser.parse_args()
    raw = sys.stdin.buffer.read()
    fixture = json.loads(raw)
    assert fixture["schema"] == "rtm/m4-pair-lm-fixture/1"
    fixture_digest = sha256(raw).hexdigest()
    if args.collect or args.receipt_dir:
        if not (args.source and args.attempt):
            parser.error("receipt modes require --source and --attempt")
        parent, inherited, parent_digest = None, None, None
        if args.parent_receipts:
            parent, parent_binding, parent_digest = parent_record(fixture_digest)
            assert read_receipts(args.parent_receipts, parent_binding) == parent["stages"], "changed parent receipts"
            if args.checkpoint:
                inherited = {row["stage"].removesuffix("-fit"): load_weights(args.parent_receipts, row["data"]["weights"])
                             for row in parent["stages"] if row["stage"].endswith("-fit")}
        run_binding = binding(fixture_digest, args.source, args.attempt, parent_digest)
        if args.collect:
            if args.receipt_dir:
                parser.error("--receipt-dir requires --checkpoint")
            stages = read_receipts(args.collect / "receipts", run_binding)
            exit_status = int((args.collect / "exit-status").read_text())
            preflight = json.loads((args.collect / "preflight.json").read_text())
            verify_or_print(receipt_report(run_binding, stages, exit_status, preflight, fixture, parent), None)
        elif args.checkpoint:
            measure(args.checkpoint, fixture, ReceiptWriter(args.receipt_dir, run_binding), parent, inherited)
        else:
            parser.error("--receipt-dir requires --checkpoint")
        return

    identity = {"run": "144", "fixtureDigest": fixture_digest}
    if args.verify:
        record = json.loads(args.verify.read_text())
        if record["run"] in ("145", "146"):
            parent, _, parent_digest = parent_record(fixture_digest) if record["run"] == "146" else (None, None, None)
            run_binding = binding(fixture_digest, record["source"], record["attempt"], parent_digest)
            verify_or_print(receipt_report(run_binding, record["stages"], record["exitStatus"], record["preflight"], fixture, parent),
                            args.verify)
            return
        assert all(record[key] == value for key, value in identity.items())
        if record.get("status") == "incomplete":
            assert record["scoredConditions"] == 0 and len(record["attempts"]) > 0
            assert all(attempt["predictionBytes"] == 0 for attempt in record["attempts"])
            return
    else:
        record = {**identity, **measure(args.checkpoint, fixture)}
    verify_or_print({**record, "scores": score(record, fixture)}, args.verify)


if __name__ == "__main__":
    main()
