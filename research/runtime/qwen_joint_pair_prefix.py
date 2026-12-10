import argparse
from contextlib import nullcontext
from copy import copy
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
import signal
from statistics import median
import sys
from time import monotonic, perf_counter_ns

import torch

from qwen35_checkpoint import AFTER_LAYER, FILES, KV_LAYERS, MODEL, REVISION, load_checkpoint
from qwen_bridge import QwenBridge
from qwen_joint_pair import examples, model_input, parent_record, teacher
from qwen_joint_pair_cue import scales
from qwen_joint_pair_dispatch import (
    MODELS, QUESTIONS, calibration_rows, decisions, fixture, input_row, probability, scheduled,
)
from qwen_joint_pair_receipts import load_weights, read_receipts
from qwen_joint_pair_unequal import REVISIONS
from two_mode_factorized import verify_or_print


CAP_SECONDS = {"cuda": 360, "cpu": 420}


def branch_cache(cache):
    child = copy(cache)
    child.layers = [copy(layer) for layer in cache.layers]
    for i, layer in enumerate(child.layers):
        if i not in KV_LAYERS:
            layer.conv_states = {j: tensor.clone() for j, tensor in layer.conv_states.items()}
            layer.recurrent_states = {j: tensor.clone() for j, tensor in layer.recurrent_states.items()}
            layer.has_previous_state = copy(layer.has_previous_state)
            layer.is_conv_states_initialized = copy(layer.is_conv_states_initialized)
            layer.is_recurrent_states_initialized = copy(layer.is_recurrent_states_initialized)
            layer.conv_kernel_size = copy(layer.conv_kernel_size)
    return child


def cache_tensors(cache):
    for i, layer in enumerate(cache.layers):
        if i in KV_LAYERS:
            yield layer.keys
            yield layer.values
        else:
            yield from layer.conv_states.values()
            yield from layer.recurrent_states.values()


def snapshot(cache):
    return cache.get_seq_length(), [(t.data_ptr(), t._version, t.shape) for t in cache_tensors(cache)]


def dispatch_prefix(arm, question, cue):
    prompt = question.format(cue=cue)
    assert prompt.endswith(" Answer:")
    return prompt[:-1] if arm == "adapter" else prompt.removesuffix(" Answer:") + " Failure rate:"


def dispatch_suffix(arm, row):
    return ":" if arm == "adapter" else f" {row[1]}. Answer:"


def bench_order(cases):
    warm, schedules = scheduled(cases)
    timed = [[(i, [arm for arm in order if arm in MODELS]) for _, i, order in schedule]
             for schedule in schedules]
    selected = sorted({i for i, _ in timed[0]})
    probe = {next(i for i in selected if cases[i]["tool"] == tool) for tool in ("compression", "csv")}
    assert len(selected) == 24 and len(probe) == 2
    return warm, selected, probe, timed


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
    layer_path = f"model.language_model.layers.{AFTER_LAYER}"
    bridge = QwenBridge(layer_path).to(device)
    bridge.load_state_dict(weights, strict=True)
    layer = model.get_submodule(layer_path)

    def tokens(prompt):
        return tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)

    follow = tokens(" yes")
    answer = [tokens(word).item() for word in (" no", " yes")]

    def forward(ids, memory=None, previous=None, *, cache=False, position=-1):
        def inject(_layer, _args, hidden):
            hidden = hidden.clone()
            current = hidden[:, position].to(dtype=bridge.projection.dtype)
            hidden[:, position] += bridge(current, memory).to(dtype=hidden.dtype)
            return hidden

        with layer.register_forward_hook(inject) if memory is not None else nullcontext():
            result = model(ids, past_key_values=previous, use_cache=cache, logits_to_keep=1)
        return result.logits[0, -1, answer].tolist(), result.past_key_values

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    train = examples(support["train"])
    neutral = [row for row in train if row[2] == 8]
    warm, indexes, probe, schedule = bench_order(cases)
    reports = []
    for question, order in zip(QUESTIONS, schedule, strict=True):
        prefixes, signatures, setup = {}, {}, {}
        for arm in MODELS:
            for cue in (0, 1):
                key = arm, cue
                synchronize()
                tick = perf_counter_ns()
                text = dispatch_prefix(arm, question, cue)
                ids = tokens(text)
                _, cache_state = forward(ids, cache=True)
                synchronize()
                prefixes[key] = text, ids, cache_state
                signatures[key] = snapshot(cache_state)
                setup[f"{arm}:{cue}"] = {"tokens": ids.shape[1], "ns": perf_counter_ns() - tick,
                                          "bytes": sum(t.numel() * t.element_size() for t in cache_tensors(cache_state))}

        def request(arm, row, *, cached, continuation=False, check_boundary=False):
            text, prefix, state = prefixes[arm, row[0]]
            suffix = tokens(dispatch_suffix(arm, row))
            if arm == "adapter":
                assert suffix.shape[1] == 1
                _, memory = model_input([row], question, "addressed", device)
            else:
                memory = None
            if check_boundary:
                rendered = text + dispatch_suffix(arm, row)
                assert torch.equal(tokens(rendered), torch.cat((prefix, suffix), dim=1))
                if continuation:
                    assert torch.equal(tokens(rendered + " yes"), torch.cat((prefix, suffix, follow), dim=1))
            if cached:
                odds, current = forward(suffix, memory, branch_cache(state), cache=True)
                after = forward(follow, previous=current, cache=True)[0] if continuation else None
            else:
                prompt = torch.cat((prefix, suffix), dim=1)
                odds = forward(prompt, memory)[0]
                after = forward(torch.cat((prompt, follow), dim=1), memory, position=-2)[0] if continuation else None
            return odds, after, suffix.shape[1]

        def fit(arm, rows):
            fitted = []
            for row in calibration_rows(arm, rows):
                raw, _, _ = request(arm, row, cached=False, check_boundary=True)
                fitted.append(raw[1] - raw[0])
            return fitted

        calibration = {arm: {"anchor": fit(arm, neutral), "training": fit(arm, train)} for arm in MODELS}
        policy = {arm: scales(fit["training"], teacher(train), fit["anchor"])["byCue"]
                  for arm, fit in calibration.items()}
        quality = []
        for index in indexes:
            measurements = {}
            for arm in MODELS:
                comparisons = []
                for revision in REVISIONS:
                    row = input_row(arm, cases[index], revision)
                    full = request(arm, row, cached=False, continuation=index in probe, check_boundary=True)
                    cached = request(arm, row, cached=True, continuation=index in probe)
                    comparisons.append({"full": full[:2], "cached": cached[:2]})
                measurements[arm] = comparisons
            quality.append(measurements)

        def timed(arm, case):
            synchronize()
            tick = perf_counter_ns()
            row = input_row(arm, case, "clean")
            logits, _, count = request(arm, row, cached=True)
            cue = row[0]
            forecast = probability(logits[1] - logits[0], calibration[arm]["anchor"][cue], policy[arm][cue])
            choice = decisions(forecast)
            synchronize()
            return {"logits": logits, "tokens": count, "choices": choice, "ns": perf_counter_ns() - tick}

        timings = []
        if device.type == "cuda":
            for arm in MODELS:
                timed(arm, cases[warm])
            for index, methods in order:
                timings.append({arm: timed(arm, cases[index]) for arm in methods})
        assert all(snapshot(state) == signatures[key] for key, (_, _, state) in prefixes.items())
        reports.append({"setup": setup, "calibration": calibration, "quality": quality, "timings": timings})
        print(f"154: {device.type} wording {len(reports)} completed at {monotonic() - started:.1f}s",
              file=sys.stderr, flush=True)
        prefixes.clear()
    seconds = monotonic() - started
    signal.alarm(0)
    assert seconds <= CAP_SECONDS[device.type]
    return {"model": MODEL, "revision": REVISION, "files": FILES, "device": device.type, "precision": "float32",
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "pytorch": torch.__version__, "transformers": transformers.__version__, "seconds": seconds, "reports": reports}


def score(record, support, cases):
    assert (record["model"], record["revision"], record["files"], record["precision"], record["transformers"]) == (
        MODEL, REVISION, FILES, "float32", "5.14.0")
    device = record["device"]
    assert record["gpu"] == ("NVIDIA GB10" if device == "cuda" else None)
    assert 0 < record["seconds"] <= CAP_SECONDS[device]
    _, indexes, probe, schedules = bench_order(cases)
    train = teacher(examples(support["train"]))
    timings, groups = [], []
    for question, report, order in zip(QUESTIONS, record["reports"], schedules, strict=True):
        assert set(report["setup"]) == {f"{arm}:{cue}" for arm in MODELS for cue in (0, 1)}
        assert all(all(value > 0 for value in entry.values()) for entry in report["setup"].values())
        calibration = report["calibration"]
        policy = {arm: scales(fit["training"], train, fit["anchor"])["byCue"] for arm, fit in calibration.items()}

        def forecast(arm, cue, logits):
            no, yes = logits
            assert isfinite(no) and isfinite(yes)
            return probability(yes - no, calibration[arm]["anchor"][cue], policy[arm][cue])

        max_logit_error, max_prob_error, differences = 0.0, 0.0, 0
        max_restore, min_change, repair_decisions = 0.0, 1.0, 0
        for index, quality in zip(indexes, report["quality"], strict=True):
            case = cases[index]
            cue = case["rare"]
            for arm in MODELS:
                revisions = []
                for _, revision in zip(REVISIONS, quality[arm], strict=True):
                    full, cached = revision["full"], revision["cached"]
                    assert len(full) == len(cached) == 2
                    assert (full[1] is not None) == (cached[1] is not None) == (index in probe)
                    for original, continued in zip(full, cached, strict=True):
                        if original is None:
                            continue
                        max_logit_error = max(max_logit_error, *(abs(a - b) for a, b in zip(original, continued, strict=True)))
                        base, candidate = forecast(arm, cue, original), forecast(arm, cue, continued)
                        max_prob_error = max(max_prob_error, abs(base - candidate))
                        differences += sum(a != b for a, b in zip(decisions(base), decisions(candidate), strict=True))
                    revisions.append(forecast(arm, cue, cached[0]))
                if arm == "adapter":
                    clean, dirty, restored = revisions
                    min_change = min(min_change, (dirty - clean) * (1 if case["dirtyCount"] > case["count"] else -1))
                    max_restore = max(max_restore, abs(restored - clean))
                    repair_decisions += sum(a != b for a, b in zip(decisions(clean), decisions(restored), strict=True))
        if device == "cuda":
            quality_by_index = dict(zip(indexes, report["quality"], strict=True))
            for timing, (index, methods) in zip(report["timings"], order, strict=True):
                assert list(timing) == methods
                for arm, result in timing.items():
                    assert result["tokens"] > 0 and result["ns"] > 0
                    cue = cases[index]["rare"]
                    original = quality_by_index[index][arm][0]["full"][0]
                    actual = forecast(arm, cue, result["logits"])
                    expected = forecast(arm, cue, original)
                    assert result["choices"] == decisions(actual)
                    max_logit_error = max(max_logit_error, *(abs(a - b) for a, b in zip(original, result["logits"], strict=True)))
                    max_prob_error = max(max_prob_error, abs(expected - actual))
                    differences += sum(a != b for a, b in zip(decisions(expected), result["choices"], strict=True))
                timings.append(timing)
        else:
            assert not report["timings"]
        groups.append({"wording": question, "maxAnswerLogitError": max_logit_error, "maxProbabilityError": max_prob_error,
                       "differentChoices": differences, "minSignedChange": min_change,
                       "restoreError": max_restore, "differentRestoredChoices": repair_decisions,
                       "keep": (max_logit_error <= 0.001 and max_prob_error <= 0.0002 and differences == 0
                                and min_change >= 0.001 and max_restore <= 1e-6 and repair_decisions == 0)})
    speed = None
    if device == "cuda":
        assert len(timings) == 144
        speedup = median(1 - row["adapter"]["ns"] / row["text"]["ns"] for row in timings)
        p95 = {arm: sorted(row[arm]["ns"] for row in timings)[ceil(len(timings) * 0.95) - 1] / 1e6 for arm in MODELS}
        speed = {"pairs": len(timings), "latencySaving": speedup, "p95Milliseconds": p95,
                 "medianMilliseconds": {arm: median(row[arm]["ns"] for row in timings) / 1e6 for arm in MODELS},
                 "keep": speedup >= 0.20 and p95["adapter"] <= p95["text"] * 1.05}
    quality_keep = all(row["keep"] for row in groups)
    return {"qualityKeep": quality_keep, "cost": speed, "keep": quality_keep and speed["keep"] if speed else None,
            "rows": groups}


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    parser.add_argument("--cpu-control", action="store_true")
    args = parser.parse_args()
    cases, evidence = fixture()
    raw = sys.stdin.buffer.read()
    support = json.loads(raw)
    assert support["schema"] == "rtm/m4-pair-lm-fixture/1"
    digest = sha256(raw).hexdigest()
    parent, binding, parent_digest = parent_record(digest)
    addressed = parent["stages"][1]["data"]["weights"]
    identity = {"run": "154", "calibrationFixtureDigest": digest, "parentDigest": parent_digest,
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
