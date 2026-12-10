import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from math import ceil, exp, fsum, isfinite
from pathlib import Path
import random
import signal
from statistics import median
import sys
from time import monotonic, perf_counter_ns

import torch

from qwen35_checkpoint import AFTER_LAYER, FILES, MODEL, REVISION, load_checkpoint
from qwen_bridge import QwenBridge
from qwen_joint_pair import INFERENCE_BATCH, examples, model_input, parent_record, teacher
from qwen_joint_pair_cue import scales
from qwen_joint_pair_receipts import load_weights, read_receipts
from qwen_joint_pair_sparse import addressed_row, physical_fixture, sample_weight
from qwen_joint_pair_unequal import REVISIONS
from qwen_physical_lora import encode, logits
from qwen_physical_readout import decoder_job
from two_mode_factorized import verify_or_print


QUESTIONS = (
    "The first decoder's failure bit was {cue}. Will the next decoder fail? Answer:",
    "Earlier outcome: {cue}. Will the second operation fail? Answer:",
)
FALLBACKS = (0.20, 0.40, 0.60, 0.80)
MODELS = ("adapter", "text")
METHODS = (*MODELS, "direct")
CAP_SECONDS = {"cuda": 300, "cpu": 420}


def fixture():
    cases, supports = physical_fixture()
    receipt = sha256()
    for case in cases:
        tool = case["tool"]
        key = "/".join(str(case[name]) for name in ("tool", "n", "rare", "truth", "count"))
        draw = sha256(f"rtm/153/{key}".encode()).digest()
        option = draw[0] & 1
        decode = decoder_job(tool, option, draw[1:])
        outcomes = [decode(option), decode(option ^ 1)]
        assert outcomes == [0, 1]
        receipt.update(draw + bytes(outcomes))
        case["outcomes"] = outcomes
    return cases, {"support": supports, "nextOutcomeDigest": receipt.hexdigest(),
                   "physicalCalls": supports["physicalCalls"] + 2 * len(cases)}


def rate(case, revision, *, shrink=True):
    count = case["dirtyCount"] if revision == "dirty" else case["count"]
    return Fraction(count + int(shrink), case["n"] + 2 * int(shrink))


def input_row(arm, case, revision):
    if arm == "adapter":
        return addressed_row(case, revision, "shrink")
    return case["rare"], rate(case, revision)


def calibration_rows(arm, rows):
    if arm == "adapter":
        return rows
    return [(cue, Fraction(k if cue == 1 else n - k, n)) for cue, n, k, _ in rows]


def probability(odds, anchor, slope):
    value = (odds - anchor) * slope
    inverse = exp(-abs(value))
    return (1 if value >= 0 else inverse) / (1 + inverse)


def decisions(forecast):
    return [forecast < limit for limit in FALLBACKS]


def scheduled(cases):
    selected = [i for i, case in enumerate(cases)
                if case["truth"] == 1 and case["count"] in (0, case["n"] // 2, case["n"])]
    assert len(selected) == 24
    rng = random.Random(15301)
    schedules = []
    for _ in QUESTIONS:
        schedule = []
        for trial in range(3):
            order = selected.copy()
            rng.shuffle(order)
            for i in order:
                methods = list(METHODS)
                rng.shuffle(methods)
                schedule.append((trial, i, methods))
        schedules.append(schedule)
    return selected[0], schedules


@torch.no_grad()
def measure(checkpoint, support, cases, weights, device):
    import transformers

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer = load_checkpoint(checkpoint)
    model.to(device)
    signal.alarm(CAP_SECONDS[device.type])
    started = monotonic()
    bridge = QwenBridge(f"model.language_model.layers.{AFTER_LAYER}").to(device)
    bridge.load_state_dict(weights, strict=True)
    tokenizer.padding_side = "left"
    answer = [tokenizer(word, add_special_tokens=False).input_ids for word in (" no", " yes")]
    assert all(len(item) == 1 for item in answer) and answer[0] != answer[1]
    columns = [item[0] for item in answer]

    def read(arm, incoming, question):
        predictions, tokens = [], []
        for offset in range(0, len(incoming), INFERENCE_BATCH):
            rows = incoming[offset:offset + INFERENCE_BATCH]
            if arm == "adapter":
                prompts, memory = model_input(rows, question, "addressed", device)
            else:
                prompts = [f"Failure rate: {p}. {question.format(cue=cue)}" for cue, p in rows]
            batch = encode(tokenizer, prompts).to(device)
            if arm == "adapter":
                forecast = bridge.logits(model, batch.input_ids, memory, attention_mask=batch.attention_mask,
                                         position_ids=batch.position_ids)
            else:
                forecast = logits(model, batch)
            predictions.extend(forecast[:, columns].diff(dim=1).flatten().double().tolist())
            tokens.extend(batch.attention_mask.sum(dim=1).tolist())
        return predictions, tokens

    training = examples(support["train"])
    neutral = [row for row in training if row[2] == 8]
    warm, schedules = scheduled(cases)
    reports = []
    for question, schedule in zip(QUESTIONS, schedules, strict=True):
        arms = {}
        for arm in MODELS:
            anchor, anchor_tokens = read(arm, calibration_rows(arm, neutral), question)
            calibration, calibration_tokens = read(arm, calibration_rows(arm, training), question)
            by_revision = {rev: read(arm, [input_row(arm, case, rev) for case in cases], question)[0]
                           for rev in REVISIONS}
            arms[arm] = {"anchor": anchor, "calibration": calibration,
                         "setupTokens": sum(anchor_tokens + calibration_tokens),
                         "predictions": list(map(list, zip(*(by_revision[rev] for rev in REVISIONS), strict=True)))}
        policy = {arm: scales(report["calibration"], teacher(training), report["anchor"])["byCue"]
                  for arm, report in arms.items()}

        def request(arm, case):
            torch.cuda.synchronize(device)
            tick = perf_counter_ns()
            if arm == "direct":
                observed, tokens, estimate = None, 0, float(rate(case, "clean"))
            else:
                raw, lengths = read(arm, [input_row(arm, case, "clean")], question)
                observed, tokens = raw[0], lengths[0]
                cue = case["rare"]
                estimate = probability(observed, arms[arm]["anchor"][cue], policy[arm][cue])
            choice = decisions(estimate)
            if arm != "direct":
                torch.cuda.synchronize(device)
            return [observed, tokens, estimate, choice, perf_counter_ns() - tick]

        timings = []
        if device.type == "cuda":
            for arm in METHODS:
                request(arm, cases[warm])
            for _, i, order in schedule:
                timings.append({arm: request(arm, cases[i]) for arm in order})
        reports.append({"arms": arms, "timings": timings})
        print(f"153: {device.type} wording {len(reports)} completed at {monotonic() - started:.1f}s",
              file=sys.stderr, flush=True)
    seconds = monotonic() - started
    signal.alarm(0)
    assert seconds <= CAP_SECONDS[device.type] and all(not parameter.requires_grad for parameter in model.parameters())
    return {"model": MODEL, "revision": REVISION, "files": FILES, "device": device.type, "precision": "float32",
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "pytorch": torch.__version__, "transformers": transformers.__version__, "seconds": seconds, "reports": reports}


def actual_loss(choices, case):
    p = case["truth"] / 4
    success_loss, failure_loss = case["outcomes"]
    return fsum((1 - p) * success_loss + p * failure_loss if run else limit
                for run, limit in zip(choices, FALLBACKS, strict=True)) / len(FALLBACKS)


def quality(report, cases, policy, question):
    groups = defaultdict(list)
    predictions = {arm: report[arm]["predictions"] for arm in MODELS}
    assert all(len(rows) == len(cases) for rows in predictions.values())
    for i, case in enumerate(cases):
        cue = case["rare"]
        forecasts = {arm: [probability(odds, report[arm]["anchor"][cue], policy[arm][cue])
                           for odds in predictions[arm][i]] for arm in MODELS}
        clean, dirty, restored = forecasts["adapter"]
        choices = {arm: decisions(values[0]) for arm, values in forecasts.items()}
        choices["direct"] = decisions(float(rate(case, "clean")))
        choices["directRaw"] = decisions(float(rate(case, "clean", shrink=False)))
        losses = {arm: actual_loss(selection, case) for arm, selection in choices.items()}
        losses["oracle"] = actual_loss(decisions(case["truth"] / 4), case)
        disagreements = {arm: sum(a != b for a, b in zip(choices["adapter"], choices[arm], strict=True))
                         for arm in ("direct", "directRaw")}
        numerator, denominator = sample_weight(case)
        signed_change = (dirty - clean) * (1 if case["dirtyCount"] > case["count"] else -1)
        groups[case["tool"], case["n"]].append((numerator / denominator / 4, losses, signed_change,
                                               abs(restored - clean), decisions(restored) != choices["adapter"],
                                               disagreements))
    results = []
    for (tool, n), rows in groups.items():
        assert fsum(row[0] for row in rows) == 1
        regret = {arm: fsum(weight * (losses[arm] - losses["oracle"]) for weight, losses, *_ in rows)
                  for arm in (*METHODS, "directRaw")}
        direction = min(row[2] for row in rows)
        restore = max(row[3] for row in rows)
        changed = sum(row[4] for row in rows)
        keep = (all(regret["adapter"] - regret[arm] <= 0.01 for arm in ("text", "direct"))
                and direction >= 0.001 and restore <= 1e-6 and changed == 0)
        results.append({"tool": tool, "rareSupport": n, "wording": question, "regret": regret,
                        "minSignedChange": direction, "restoreError": restore, "changedRestoredChoices": changed,
                        "choiceDisagreements": {arm: sum(row[5][arm] for row in rows) for arm in ("direct", "directRaw")},
                        "keep": keep})
    return results


def check_timings(timings, schedule, cases, arms, policy):
    assert len(timings) == len(schedule)
    for timing, (_, i, order) in zip(timings, schedule, strict=True):
        assert list(timing) == order
        case = cases[i]
        for arm, (observed, tokens, estimate, choices, elapsed) in timing.items():
            assert elapsed > 0
            if arm == "direct":
                assert observed is None and tokens == 0 and estimate == float(rate(case, "clean"))
            else:
                cue = case["rare"]
                assert isfinite(observed) and tokens > 0
                assert abs(estimate - probability(observed, arms[arm]["anchor"][cue], policy[arm][cue])) <= 1e-12
            assert choices == decisions(estimate)


def cost(timings):
    token_saving = median(1 - row["adapter"][1] / row["text"][1] for row in timings)
    latency_saving = median(1 - row["adapter"][4] / row["text"][4] for row in timings)
    p95 = {arm: sorted(row[arm][4] for row in timings)[ceil(0.95 * len(timings)) - 1] / 1e6 for arm in METHODS}
    medians = {arm: median(row[arm][4] for row in timings) / 1e6 for arm in METHODS}
    return {"pairs": len(timings), "tokenSaving": token_saving, "latencySaving": latency_saving,
            "medianMilliseconds": medians, "p95Milliseconds": p95,
            "keep": token_saving >= 0.25 and latency_saving >= 0.20 and p95["adapter"] <= 1.05 * p95["text"]}


def score(record, support, cases):
    assert (record["model"], record["revision"], record["files"], record["precision"], record["transformers"]) == (
        MODEL, REVISION, FILES, "float32", "5.14.0")
    device = record["device"]
    assert record["gpu"] == ("NVIDIA GB10" if device == "cuda" else None)
    assert 0 < record["seconds"] <= CAP_SECONDS[device]
    _, schedules = scheduled(cases)
    training = teacher(examples(support["train"]))
    rows, timings, wording_costs = [], [], []
    for question, report, schedule in zip(QUESTIONS, record["reports"], schedules, strict=True):
        arms = report["arms"]
        assert set(arms) == set(MODELS) and all(fit["setupTokens"] > 0 for fit in arms.values())
        policy = {arm: scales(fit["calibration"], training, fit["anchor"])["byCue"] for arm, fit in arms.items()}
        rows.extend(quality(arms, cases, policy, question))
        check_timings(report["timings"], schedule if device == "cuda" else [], cases, arms, policy)
        timings.extend(report["timings"])
        if device == "cuda":
            wording_costs.append({"wording": question, **cost(report["timings"])})
    assert len(rows) == 8
    correctness = all(row["keep"] for row in rows)
    speed = cost(timings) if device == "cuda" else None
    return {"qualityKeep": correctness, "cost": speed, "keep": correctness and speed["keep"] if speed else None,
            "costByWording": wording_costs, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    parser.add_argument("--cpu-control", action="store_true")
    args = parser.parse_args()
    cases, evidence = fixture()
    if not (args.checkpoint or args.verify):
        print(json.dumps(evidence, indent=2))
        return
    raw = sys.stdin.buffer.read()
    support = json.loads(raw)
    assert support["schema"] == "rtm/m4-pair-lm-fixture/1"
    digest = sha256(raw).hexdigest()
    parent, binding, parent_digest = parent_record(digest)
    addressed = parent["stages"][1]["data"]["weights"]
    identity = {"run": "153", "calibrationFixtureDigest": digest, "parentDigest": parent_digest,
                "weightsDigest": addressed["sha256"], **evidence}
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in identity.items())
    else:
        if not args.parent_receipts:
            parser.error("--checkpoint requires --parent-receipts")
        assert read_receipts(args.parent_receipts, binding) == parent["stages"], "changed parent receipts"
        weights = load_weights(args.parent_receipts, addressed)
        device = torch.device("cpu" if args.cpu_control else "cuda:0")
        record = {**identity, **measure(args.checkpoint, support, cases, weights, device)}
    verify_or_print({**record, "scores": score(record, support, cases)}, args.verify)


if __name__ == "__main__":
    main()
