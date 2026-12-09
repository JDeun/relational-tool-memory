import argparse
import gzip
import json
import platform
from statistics import mean

import torch
from torch.nn import functional as F

from qwen_bridge import LAYER, MODEL, PROJECTION_CAP, REVISION, QwenBridge, load_checkpoint


TRAIN = (
    "The archived tool result is hidden. Was the call successful? Reply yes or no. Answer:",
    "A verifier needs to recover a tool result. Did the call succeed? Reply yes or no. Answer:",
)
TEST = (
    "A workflow step invoked an unnamed utility. Did the invocation work? Reply yes or no. Answer:",
    "Decide whether the previous operation finished successfully. Reply yes or no. Answer:",
    "A system recorded an invocation but obscured its outcome. Did it succeed? Reply yes or no. Answer:",
    "Does the hidden result of the tool indicate success? Reply yes or no. Answer:",
)
PRESENCE_TEST = (
    "Review the outcome of the previous tool run. Was it a success? Reply yes or no. Answer:",
    "An automated step finished and recorded its result. Did the action work? Reply yes or no. Answer:",
    "The outcome field for a tool invocation is unavailable. Was the operation successful? Reply yes or no. Answer:",
    "We need the success status of an earlier command. Did the command succeed? Reply yes or no. Answer:",
)
STEPS = 16
LR = 0.002


def tool_results(group, requested):
    observed = []
    for trial in range(2):
        data = (f"qwen-memory-readout-{group}-{requested}-{trial}\n" * 17).encode()
        archive = gzip.compress(data, compresslevel=3, mtime=0)
        if trial >= requested:
            archive = archive[:-6]
        try:
            observed.append(int(gzip.decompress(archive) == data))
        except EOFError:
            observed.append(0)
    assert sum(observed) == requested
    return observed


def measure(model, tokenizer, templates, fixture_prefix, signal_scale, presence_scale):
    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    yes, no = tokens(" yes"), tokens(" no")
    assert yes.shape == no.shape == (1, 1) and yes.item() != no.item()
    answer_ids = [yes.item(), no.item()]
    bridge = QwenBridge()
    optimizer = torch.optim.Adam(bridge.parameters(), lr=LR)
    direction = torch.tensor([1., -1.] * 32)
    unrelated = torch.tensor([1., 1., -1., -1.] * 16)
    observed = torch.tensor([1., -1., -1., 1.] * 16)
    assert all((a @ b).item() == 0 for a, b in ((direction, unrelated), (direction, observed), (unrelated, observed)))

    def memories(counts):
        values = [direction * ((count - 1) * signal_scale) + observed * presence_scale for count in counts]
        assert all(value.abs().max().item() <= 1 for value in values)
        return torch.stack([*values, unrelated])

    def forward(input_ids, memory=None):
        if memory is None:
            return model(input_ids, use_cache=False, logits_to_keep=1).logits[:, -1]
        assert memory.shape == (4, 64)

        def inject(_layer, _args, hidden):
            final = hidden[:, -1]
            adjusted = final + bridge(final, memory)
            return torch.cat((hidden[:, :-1], adjusted.unsqueeze(1)), dim=1)

        hook = model.model.layers[LAYER].register_forward_hook(inject)
        try:
            return model(input_ids.repeat(len(memory), 1), use_cache=False, logits_to_keep=1).logits[:, -1]
        finally:
            hook.remove()

    with torch.no_grad():
        initial = [(tokens(prompt), [sum(tool_results(f"{fixture_prefix}train-support-{index}", k)) for k in range(3)])
                   for index, prompt in enumerate(TRAIN)]
        train = [(prompt, memories(counts), counts, forward(prompt).log_softmax(dim=-1)) for prompt, counts in initial]

    trajectory = []
    train_calls = 0
    for step in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        values = []
        for prompt, memory, counts, teacher in train:
            logits = forward(prompt, memory).log_softmax(dim=-1)
            probabilities = torch.tensor(counts, dtype=torch.float32) / 2
            nll = -(probabilities * logits[:3, answer_ids[0]] + (1 - probabilities) * logits[:3, answer_ids[1]]).mean()
            kl = F.kl_div(logits[3:], teacher, log_target=True, reduction="batchmean")
            ((nll + kl) / len(train)).backward()
            train_calls += 1
            values.append({"nll": nll.item(), "unrelated_kl": kl.item()})
        assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in bridge.parameters())
        optimizer.step()
        with torch.no_grad():
            # Keep the FP32 product just inside the cap when the FP64 norm is at the boundary.
            limit = PROJECTION_CAP * (1 - 4 * torch.finfo(bridge.projection.dtype).eps)
            norm = bridge.projection.double().norm().item()
            bridge.projection.mul_(limit / max(limit, norm))
            assert bridge.projection.double().norm().item() <= PROJECTION_CAP
        trajectory.append({"step": step + 1, **{key: mean(row[key] for row in values) for key in values[0]}})

    def probability(logits):
        selected = logits[answer_ids]
        return {"probability_yes": selected.softmax(dim=0)[0].item(),
                "answer_mass": (selected.logsumexp(dim=0) - logits.logsumexp(dim=0)).exp().item()}

    measured = []
    with torch.no_grad():
        for index, question in enumerate(templates):
            prefix = tokens(question)
            counts = [sum(tool_results(f"{fixture_prefix}test-support-{index}", k)) for k in range(3)]
            off = forward(prefix)[0]
            active = forward(prefix, memories(counts))
            kl = F.kl_div(active[3:].log_softmax(dim=-1), off.unsqueeze(0).log_softmax(dim=-1),
                          log_target=True, reduction="batchmean").item()
            for count in counts:
                supplied = f"Past observations for this situation: {count} successful calls out of 2. {question}"
                text = tokens(supplied)
                measured.append({
                    "template": index, "support_successes": count,
                    "truth": tool_results(f"{fixture_prefix}test-target-{index}", count),
                    "off": probability(off), "text": probability(forward(text)[0]), "bridge": probability(active[count]),
                    "direct": count / 2, "reversed_bridge": probability(active[2 - count])["probability_yes"],
                    "text_tokens": text.shape[1], "bridge_tokens": prefix.shape[1], "unrelated_kl": kl,
                })

    def score(prob, row):
        return mean(2 * (prob - label) ** 2 for label in row["truth"])

    policies = ("off", "text", "bridge")
    scores = {key: mean(score(row[key]["probability_yes"], row) for row in measured) for key in policies}
    scores["direct"] = mean(score(row["direct"], row) for row in measured)
    extremes = [row for row in measured if row["support_successes"] != 1]
    correction = mean(score(row["reversed_bridge"], row) - score(row["bridge"]["probability_yes"], row) for row in extremes)
    unrelated_kl = mean(row["unrelated_kl"] for row in measured)
    checks = {
        "beats_off": scores["off"] - scores["bridge"] >= 0.03,
        "matches_text": scores["bridge"] - scores["text"] < 0.02,
        "corrected_memory_helps": correction >= 0.03,
        "preserves_unrelated": unrelated_kl <= 0.01,
    }
    assert train_calls == 32 and len(measured) == 12
    assert all(param.grad is None for param in model.parameters())
    return {
        "run": "041", "model": MODEL, "revision": REVISION, "platform": f"{platform.system()} {platform.machine()}",
        "torch": torch.__version__, "adam_steps": STEPS, "adam_lr": LR,
        "train_forward_calls": train_calls, "train_backward_calls": train_calls,
        "frozen_teacher_forward_calls": len(train), "evaluation_forward_calls": len(templates) * 5,
        "projection_norm": bridge.projection.double().norm().item(), "training": trajectory,
        "mean_brier": scores, "mean_answer_mass": {key: mean(row[key]["answer_mass"] for row in measured) for key in policies},
        "correction_brier_gain": correction, "unrelated_kl": unrelated_kl,
        "total_evaluation_input_tokens": {key: sum(row[key + "_tokens"] for row in measured) for key in ("bridge", "text")},
        "checks": checks, "keep": all(checks.values()), "cases": measured,
    }


def compare_presence(model, tokenizer):
    encodings = {"centered": (1.0, 0.0), "half_centered": (0.5, 0.0), "presence": (0.5, 0.5)}
    measurements = {}
    summary = {}
    for name, scales in encodings.items():
        item = measure(model, tokenizer, PRESENCE_TEST, "042-", *scales)
        measurements[name] = item
        balanced = [row for row in item["cases"] if row["support_successes"] == 1]
        assert len(balanced) == 4 and all(sum(row["truth"]) == 1 for row in balanced)
        summary[name] = {
            "overall_brier": item["mean_brier"]["bridge"],
            "balanced_brier": mean(2 * (row["bridge"]["probability_yes"] - 0.5) ** 2 + 0.5 for row in balanced),
            "correction_gain": item["correction_brier_gain"],
            "unrelated_kl": item["unrelated_kl"],
        }
        del item["run"]
        del item["checks"]
        del item["keep"]

    candidate = summary["presence"]
    checks = {
        key: min(summary["centered"][key], summary["half_centered"][key]) - candidate[key] >= 0.01
        for key in ("overall_brier", "balanced_brier")
    }
    checks["correction_gain"] = candidate["correction_gain"] >= 0.03
    checks["unrelated_kl"] = candidate["unrelated_kl"] <= 0.01
    return {"run": "042", "test_templates": PRESENCE_TEST, "signal_and_presence_scales": encodings,
            "summary": summary, "checks": checks, "keep": all(checks.values()), "measurements": measurements}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-presence", action="store_true", help="Run the matched 042 comparison.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, tokenizer = load_checkpoint()
    if args.compare_presence:
        result = compare_presence(model, tokenizer)
    else:
        result = measure(model, tokenizer, TEST, "", 1.0, 0.0)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
