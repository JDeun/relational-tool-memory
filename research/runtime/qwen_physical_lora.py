import argparse
import json
from pathlib import Path
import platform
import random
import signal
from statistics import median
from time import monotonic, perf_counter_ns

import torch
from torch import nn
from torch.nn.functional import cross_entropy

from qwen_channel_interaction import HELD, calibrated, episodes, fixture, memory, phase
from qwen_physical_readout import fit_readouts, physical_metrics, physical_rows
from qwen_readout_latency import compact_prompt
from two_mode_factorized import verify_or_print


RANK = 21
TRAIN_TOKEN_CAP = 6000


def encode(tokenizer, texts):
    batch = tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt")
    batch["position_ids"] = (batch.attention_mask.cumsum(dim=1) - 1).clamp_min(0)
    return batch


def logits(model, batch):
    return model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1]


def text_inputs(vectors, render=compact_prompt):
    return [render(row) for row in vectors[:, :3] / 4]


def train_lora(model, layer, tokenizer, answer_ids, vectors, labels, *, render=compact_prompt,
               token_cap=TRAIN_TOKEN_CAP, progress=None, use_dora=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12601)
        down = nn.Linear(layer.in_features, RANK, bias=False)
        up = nn.Linear(RANK, layer.out_features, bias=False)
        nn.init.zeros_(up.weight)
    original = layer.weight
    device = original.device
    down.to(device)
    up.to(device)
    parameters = [down.weight, up.weight]
    magnitude = None
    if use_dora:
        assert layer.bias is None and not original.requires_grad
        magnitude = nn.Parameter(original.detach().norm(dim=1))
        assert torch.all(magnitude > 0)
        parameters.append(magnitude)
    count = sum(p.numel() for p in parameters)
    assert count == 64512 + (layer.out_features if use_dora else 0)
    optimizer = torch.optim.Adam(parameters, lr=0.002)
    prompts = text_inputs(vectors, render)
    batches = [encode(tokenizer, prompts[i:i + 6]).to(device) for i in range(0, len(prompts), 6)]
    padded_tokens = sum(batch.input_ids.numel() for batch in batches)
    assert padded_tokens <= token_cap

    def magnitude_scale(delta):
        with torch.no_grad():
            row_norm = (original + delta).norm(dim=1)
        return magnitude / row_norm

    def apply(_layer, args, output):
        adapted = output + up(down(args[0]))
        if magnitude is not None:
            with torch.no_grad():
                delta = up.weight @ down.weight
            adapted = adapted * magnitude_scale(delta)
        return adapted

    started = monotonic()
    losses = []
    with layer.register_forward_hook(apply):
        for batch, targets in zip(batches, labels.split(6), strict=True):
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(logits(model, batch)[:, answer_ids], targets)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
            optimizer.step()
            losses.append(loss.item())
            if progress is not None and len(losses) % 8 == 0:
                progress(len(losses))
        seconds = monotonic() - started
        with torch.no_grad():
            hooked = logits(model, batches[0])[:, answer_ids].double().diff(dim=1)
            delta = up.weight @ down.weight
            weight = original + delta
            if magnitude is not None:
                weight = weight * magnitude_scale(delta)[:, None]

    merged = nn.Parameter(weight, requires_grad=False)
    layer.weight = merged
    try:
        with torch.no_grad():
            merge_error = (logits(model, batches[0])[:, answer_ids].double().diff(dim=1) - hooked).abs().max().item()
    finally:
        layer.weight = original
    assert merge_error <= 2e-4
    fit = {"parameters": count, "rank": RANK, "trainLoss": losses, "optimizerSeconds": seconds,
           "inputTokens": sum(batch.attention_mask.sum().item() for batch in batches),
           "paddedTokens": padded_tokens, "deltaFrobenius": delta.double().norm().item(),
           "mergedMaxLogOddsError": merge_error}
    if magnitude is not None:
        fit["magnitudeParameters"] = magnitude.numel()
    return merged, fit


def merged_readouts(model, tokenizer, answer_ids, vectors, cal_vectors, cal_indexes, labels):
    from qwen_bridge import fit_affine

    def evaluate(memory_vectors):
        prompts = text_inputs(memory_vectors)
        values = []
        with torch.no_grad():
            for i in range(0, len(prompts), 8):
                batch = encode(tokenizer, prompts[i:i + 8])
                raw = logits(model, batch).double()
                answers = raw[:, answer_ids]
                odds = answers.diff(dim=1).flatten()
                mass = (answers.logsumexp(dim=1) - raw.logsumexp(dim=1)).exp()
                values.extend(zip(odds.tolist(), mass.tolist(), batch.attention_mask.sum(dim=1).tolist(), strict=True))
        return values

    cal = evaluate(cal_vectors)
    mapping = fit_affine([cal[i][0] for i in cal_indexes.tolist()], labels.tolist())
    return {"calibration": mapping, "clean": evaluate(vectors), "restored": evaluate(vectors),
            "calibrationForwards": 4, "evaluationForwards": 4}


def timed_requests(model, bridge, prefix, tokenizer, ids, readouts, vectors, layer, merged_weight):
    names = ("adapter", "lora")
    original = layer.weight
    weights = {"adapter": original, "lora": merged_weight}
    expected = {name: calibrated([row[0] for row in readouts[name]["clean"]], readouts[name]["calibration"])[:, 1]
                for name in names}
    # Store unscaled observations so each timed request constructs its own vector or text.
    inputs = (vectors[:, :3] / 4).tolist()
    samples = {name: [] for name in names}
    errors = dict.fromkeys(names, 0.0)
    rng = random.Random(12621)

    def request(name, features):
        with torch.no_grad():
            if name == "adapter":
                vector = torch.zeros((1, 64))
                vector[0, :3] = torch.tensor(features) * 4
                values = bridge.logits(model, prefix, vector)[0, ids]
            else:
                values = logits(model, encode(tokenizer, [compact_prompt(features)]))[0, ids]
            mapping = readouts[name]["calibration"]
            odds = values.double().diff()[0]
            return (odds * mapping["scale"] + mapping["bias"]).sigmoid().item()

    try:
        for repeat in range(4):
            for i, features in enumerate(inputs):
                order = list(names)
                rng.shuffle(order)
                for name in order:
                    layer.weight = weights[name]
                    started = perf_counter_ns()
                    probability = request(name, features)
                    duration = perf_counter_ns() - started
                    errors[name] = max(errors[name], abs(probability - expected[name][i].item()))
                    if repeat:
                        samples[name].append(duration)
    finally:
        layer.weight = original
    assert max(errors.values()) <= 1e-4
    return {"samplesNs": samples, "maxProbabilityDelta": errors}


def measure(train, calibration, contrasts, signs, checkpoint=None):
    if checkpoint is None:
        from qwen_bridge import LAYER_PATH, MODEL, REVISION, load_checkpoint

        model, tokenizer = load_checkpoint()
        layer_path, time_cap = LAYER_PATH, 480
        metadata = {"model": MODEL, "revision": REVISION}
    else:
        import transformers

        from qwen35_checkpoint import AFTER_LAYER, FILES, MODEL, REVISION, load_checkpoint

        model, tokenizer = load_checkpoint(checkpoint)
        layer_path, time_cap = f"model.language_model.layers.{AFTER_LAYER}", 900
        metadata = {"model": MODEL, "revision": REVISION, "files": FILES, "afterLayer": AFTER_LAYER,
                    "transformers": transformers.__version__, "device": next(model.parameters()).device.type}
    tokenizer.padding_side = "left"
    started = monotonic()
    signal.alarm(time_cap)
    fit, readouts, bridge, prefix, ids = fit_readouts(model, tokenizer, train, calibration, contrasts, signs,
                                                      {"text": compact_prompt}, layer_path=layer_path)
    layer = model.get_submodule(layer_path).self_attn.o_proj
    original = layer.weight
    tp, tq, ty = train.T
    cp, cq, cy = calibration.T
    vectors = memory(contrasts, signs[HELD].expand(16), True)
    cal_vectors = memory(contrasts.repeat(2, 1), torch.tensor([-1., 1.]).repeat_interleave(16), True)
    merged, fit_lora = train_lora(model, layer, tokenizer, ids, memory(contrasts[tp], signs[tq], True), ty)
    layer.weight = merged
    try:
        readouts["lora"] = merged_readouts(model, tokenizer, ids, vectors, cal_vectors, cp + (signs[cq] == 1) * 16, cy)
    finally:
        layer.weight = original
    timing = timed_requests(model, bridge, prefix, tokenizer, ids, readouts, vectors, layer, merged)
    assert layer.weight is original and all(not p.requires_grad and p.grad is None for p in model.parameters())
    fit["inputTokens"] = fit["paddedTokens"] = prefix.numel() * len(train)
    assert fit["paddedTokens"] <= TRAIN_TOKEN_CAP and monotonic() - started <= time_cap
    signal.alarm(0)
    return {**metadata, "pytorch": torch.__version__, "platform": platform.platform(),
            "cpuThreads": torch.get_num_threads(), "adapterFit": fit, "loraFit": fit_lora,
            "readouts": readouts, "timing": timing}


def summarize(cases, contrasts, signs, record):
    readouts = record["readouts"]
    fit, lora = record["adapterFit"], record["loraFit"]
    assert fit["parameters"] == 66625 and lora["parameters"] == 64512 and lora["rank"] == RANK
    assert fit["training_forwards"] == fit["backwards"] == len(lora["trainLoss"]) == 20
    assert 0 < fit["inputTokens"] <= fit["paddedTokens"] <= TRAIN_TOKEN_CAP
    assert 0 < lora["inputTokens"] <= lora["paddedTokens"] <= TRAIN_TOKEN_CAP
    assert lora["mergedMaxLogOddsError"] <= 2e-4 and lora["deltaFrobenius"] > 0
    qwen35 = record["run"] == "132"
    if qwen35:
        from qwen35_checkpoint import AFTER_LAYER, FILES, MODEL, REVISION

        assert (record["model"], record["revision"], record["afterLayer"], record["files"]) == (
            MODEL, REVISION, AFTER_LAYER, FILES)
        assert (record["device"], record["transformers"], record["cpuThreads"]) == ("cpu", "5.14.0", 4)
        direct = calibrated((signs[HELD] * contrasts.prod(dim=1)).tolist(), readouts["direct"]["calibration"])
        decisions = {"direct": direct[:, 1] > 0.5}
        for name in ("adapter", "lora"):
            item = readouts[name]
            decisions[name] = calibrated([row[0] for row in item["clean"]], item["calibration"])[:, 1] > 0.5
    bootstrap_seed = 13211 if qwen35 else 12611
    primary = physical_metrics(cases, contrasts, signs, {**readouts, "text": readouts["lora"]}, bootstrap_seed)
    frozen = physical_metrics(cases, contrasts, signs, readouts, bootstrap_seed)
    for trained, plain in zip(primary["tools"], frozen["tools"], strict=True):
        trained["metrics"]["lora"] = trained["metrics"].pop("text")
        trained["metrics"]["frozenText"] = plain["metrics"]["text"]
        trained["upperBrierDifference"]["lora"] = trained["upperBrierDifference"].pop("text")
        trained["upperBrierDifference"]["frozenText"] = plain["upperBrierDifference"]["text"]
        if qwen35:
            patterns, _, _, targets = cases[trained["tool"]][0].T
            accuracy = {name: (prediction[patterns] == targets).double().mean().item()
                        for name, prediction in decisions.items()}
            trained["accuracy"] = accuracy
            trained["keep"] = trained["keep"] and accuracy["direct"] - accuracy["adapter"] <= 0.03
    cost = timing_summary(record["timing"])
    scores = {"keep": all(row["keep"] for row in primary["tools"]) and cost["pairedLoRAReduction"] >= 0.20,
              "tools": primary["tools"], **cost}
    if "timingReplication" in record:
        scores["timingReplication"] = timing_summary(record["timingReplication"])
    return scores


def timing_summary(timing):
    samples = timing["samplesNs"]
    assert max(timing["maxProbabilityDelta"].values()) <= 1e-4
    assert all(len(values) == 48 and min(values) > 0 for values in samples.values())
    latency = {name: {"medianMs": median(values) / 1e6, "p95Ms": sorted(values)[45] / 1e6}
               for name, values in samples.items()}
    reduction = 1 - median(a / b for a, b in zip(samples["adapter"], samples["lora"], strict=True))
    return {"latency": latency, "pairedLoRAReduction": reduction}


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--verify", type=Path)
    source.add_argument("--checkpoint", type=Path, help="Pinned Qwen3.5 checkpoint directory for run 132.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    record = json.loads(args.verify.read_text()) if args.verify else None
    run = record["run"] if record is not None else ("132" if args.checkpoint else "126")
    assert run in ("126", "132")
    train, train_digest = episodes("train")
    calibration, cal_digest = episodes("calibration")
    _, contrasts, _ = fixture()
    signs = phase(train, contrasts)
    cases = {f"{tool}-{level}": physical_rows(tool, rates, f"rtm/two-mode/{run}/{level}")
             for tool in ("compression", "csv") for level, rates in (("low", (1, 2, 1)), ("high", (2, 3, 2)))}
    data = {"run": run, "trainDigest": train_digest, "calibrationDigest": cal_digest, "phase": signs.tolist()}
    if record is not None:
        assert all(record[key] == value for key, value in data.items())
    else:
        record = {**data, **measure(train, calibration, contrasts, signs, args.checkpoint)}
    verify_or_print({**record, "scores": summarize(cases, contrasts, signs, record)}, args.verify)


if __name__ == "__main__":
    main()
