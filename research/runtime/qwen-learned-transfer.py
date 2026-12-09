import json
import platform
import sys
from statistics import mean

import torch
from torch.nn import functional as F

from qwen_bridge import MODEL, REVISION, QwenBridge, load_checkpoint


STEPS = 16
LR = 0.002


def prompt(a, b):
    return f"A tool invocation uses flags A={a} and B={b}. Will the call fail? Reply yes or no. Answer:"


def brier(p, target):
    return 2 * ((p - target) ** 2 + target * (1 - target))


def main():
    torch.set_num_threads(4)
    report = json.load(sys.stdin)
    source = report["bridge"]
    train, holdout = source["training"], source["holdout"]
    combos = report["trainingQueryCombinations"]
    assert len(train) == 48 and len(holdout) == 4 and set(tuple(row["features"]) for row in train) == {(0, 0), (0, 1), (1, 0)}
    assert [row["features"] for row in train[:3]] == combos
    assert all(row["features"] == combos[index % 3] for index, row in enumerate(train))
    assert sum(row["mass"] for row in holdout) == 1
    assert all(case["features"] == [1, 1] for sample in holdout for case in (sample["clean"], *sample["corrupted"]))

    model, tokenizer = load_checkpoint()

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    def off(ids):
        return model(ids, use_cache=False, logits_to_keep=1).logits[:, -1]

    def memory(rows, relational):
        result = torch.tensor([row["memory"] for row in rows])
        assert result.shape == (len(rows), 64) and torch.isfinite(result).all().item()
        if not relational:
            result[:, 32:] = 0
        return result

    answers = [tokens(text) for text in (" no", " yes")]
    assert all(token.shape == (1, 1) for token in answers)
    answer_ids = [token.item() for token in answers]
    assert answer_ids[0] != answer_ids[1]
    prefixes = [tokens(prompt(*combination)) for combination in combos]
    assert len({ids.shape[-1] for ids in prefixes}) == 1
    train_prefix = torch.cat(prefixes, dim=0)
    repeated_prefix = train_prefix.repeat(2, 1)
    with torch.no_grad():
        teacher = off(train_prefix).log_softmax(dim=-1)

    def measure(logits):
        selected = logits[..., answer_ids]
        p = selected.softmax(dim=-1)[..., 1]
        mass = (selected.logsumexp(dim=-1) - logits.logsumexp(dim=-1)).exp()
        return [{"p": prob, "answer_mass": fraction} for prob, fraction in zip(p.tolist(), mass.tolist())]

    tests = [row for sample in holdout for row in (sample["clean"], *sample["corrupted"])]
    test_prefix = tokens(prompt(1, 1))
    with torch.no_grad():
        frozen = measure(off(test_prefix))[0]
        text = []
        for row in tests:
            first, second = ("failed" if flag else "succeeded" for flag in row["history"])
            context = f"Earlier calls with the same tool: A=0 and B=0 {first}; A=0 and B=1 {second}. "
            text.append(measure(off(tokens(context + prompt(1, 1))))[0])

    output = {"off": [frozen] * len(tests), "text": text,
              "standalone": [{"p": row["standalone"]} for row in tests],
              "frequency": [{"p": row["frequency"]} for row in tests]}
    training = {}
    for name, relational in (("bridge_ER", True), ("bridge_E", False)):
        bridge = QwenBridge()
        optimizer = torch.optim.Adam(bridge.parameters(), lr=LR)
        trajectory = []
        for step in range(STEPS):
            relevant = train[step * 3:(step + 1) * 3]
            rotated = (step + 1) % STEPS
            unrelated = train[rotated * 3:(rotated + 1) * 3]
            optimizer.zero_grad(set_to_none=True)
            logits = bridge.logits(model, repeated_prefix, memory([*relevant, *unrelated], relational)).log_softmax(dim=-1)
            targets = torch.tensor([answer_ids[row["target"]] for row in relevant])
            nll = F.nll_loss(logits[:3], targets)
            kl = F.kl_div(logits[3:], teacher, log_target=True, reduction="batchmean")
            (nll + kl).backward()
            assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in bridge.parameters())
            optimizer.step()
            bridge.project()
            trajectory.append({"nll": nll.item(), "unrelated_kl": kl.item()})
        with torch.no_grad():
            output[name] = measure(bridge.logits(model, test_prefix.repeat(len(tests), 1), memory(tests, relational)))
        training[name] = {"forwards": STEPS, "backwards": STEPS,
                          "projection_norm": bridge.projection.double().norm().item(), "trajectory": trajectory}
    assert all(param.grad is None for param in model.parameters())

    scores = {}
    for name, values in output.items():
        correct = sum(sample["mass"] * brier(values[i * 3]["p"], sample["target"]) for i, sample in enumerate(holdout))
        corrupted = [sum(sample["mass"] * brier(values[i * 3 + j]["p"], sample["target"])
                         for i, sample in enumerate(holdout)) for j in (1, 2)]
        scores[name] = {"corrected_brier": correct, "corrupted_brier_by_record": corrupted,
                        "correction_gain": mean(corrupted) - correct}
        if "answer_mass" in values[0]:
            scores[name]["corrected_answer_mass"] = sum(sample["mass"] * values[i * 3]["answer_mass"]
                                                        for i, sample in enumerate(holdout))

    candidate = scores["bridge_ER"]
    checks = {"beats_E": scores["bridge_E"]["corrected_brier"] - candidate["corrected_brier"] >= 0.01,
              "beats_text": scores["text"]["corrected_brier"] - candidate["corrected_brier"] >= 0.01,
              "correction_helps": candidate["correction_gain"] >= 0.03,
              "beats_frequency": scores["frequency"]["corrected_brier"] - candidate["corrected_brier"] >= 0.01}
    print(json.dumps({"run": "044" if report["runs"][0]["seed"] == 11 else "045",
                      "model": MODEL, "revision": REVISION,
                      "platform": f"{platform.system()} {platform.machine()}", "torch": torch.__version__,
                      "training_digest": report["trainingDigest"], "readout_fit": report["runs"][0],
                      "frequency_mask": report["fittedCounts"]["normalizedPairLookup"]["selectedMask"],
                      "adam_lr": LR, "reference_teacher_forwards": 1, "training": training,
                      "cases": [{"mass": sample["mass"], "target": sample["target"],
                                 "history": sample["clean"]["history"]} for sample in holdout],
                      "scores": scores, "predictions": output, "checks": checks,
                      "transfer_signal": all(checks[key] for key in ("beats_E", "beats_text", "correction_helps"))},
                     indent=2))


if __name__ == "__main__":
    main()
