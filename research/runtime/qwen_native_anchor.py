import argparse
import json
import math
from pathlib import Path
import signal
from time import monotonic

import torch

from qwen_channel_interaction import HELD, PROMPT, calibrated, episodes, fixture, memory, phase
from qwen_physical_readout import physical_metrics, physical_rows
from two_mode_factorized import verify_or_print


PROMPTS = {
    "seen": PROMPT,
    "held-decoder": "Will this decoder fail? Answer:",
    "held-invalid": "Will this decoder return an invalid result? Answer:",
}
MASS_PROMPTS = {
    "seen": PROMPT,
    "held-reject": "Will the decoder reject the input? Answer:",
    "held-unsuccessful": "Is this decoding attempt unsuccessful? Answer:",
}
SPELLINGS = (" no", " No", " yes", " Yes")


def logsum(a, b):
    return max(a, b) + math.log1p(math.exp(-abs(a - b)))


def offset(anchor):
    values = anchor[0]
    return max(values[2:]) - max(values[:2])


def read_values(row, token_ids, values, length):
    _, other_id, other_max, other_sum = row
    scores = (*values, other_max)
    ids = (*token_ids, other_id)
    top = max(zip(scores, ids, strict=True), key=lambda row: (row[0], -row[1]))[1]
    no, yes = logsum(*values[:2]), logsum(*values[2:])
    answer_sum = logsum(no, yes)
    mass = math.exp(answer_sum - logsum(answer_sum, other_sum))
    return (yes - no, mass, length), top


def decode(row, token_ids, shift, length):
    values = row[0]
    adjusted = [v + shift / 2 for v in values[:2]] + [v - shift / 2 for v in values[2:]]
    return read_values(row, token_ids, adjusted, length)


def total_answer_mass(values):
    return logsum(logsum(*values[:2]), logsum(*values[2:]))


def case_weights(anchor):
    values = anchor[0]
    total = total_answer_mass(values)
    return [logsum(values[i], values[i + 2]) - total for i in range(2)]


def mass_adjusted(values, baseline, weights):
    relative = [value - prior + weights[i % 2] for i, (value, prior) in enumerate(zip(values, baseline, strict=True))]
    normalizer = total_answer_mass(values) - total_answer_mass(relative)
    return [v + normalizer for v in relative]


def decode_mass(row, token_ids, anchor, weights, length):
    return read_values(row, token_ids, mass_adjusted(row[0], anchor[0], weights), length)


def snapshot(logits, ids, shift, mass_prior=None):
    raw = logits.double()
    other = raw.clone()
    other[:, ids] = -torch.inf
    best, best_id = other.max(dim=1)
    rows = list(zip(raw[:, ids].tolist(), best_id.tolist(), best.tolist(), other.logsumexp(dim=1).tolist(), strict=True))
    assert [decode(row, ids, 0.0, 0)[1] for row in rows] == raw.argmax(dim=1).tolist()
    shifted = raw.clone()
    shifted[:, ids] += raw.new_tensor([shift / 2, shift / 2, -shift / 2, -shift / 2])
    assert [decode(row, ids, shift, 0)[1] for row in rows] == shifted.argmax(dim=1).tolist()
    if mass_prior is not None:
        anchor, weights = mass_prior
        answers = raw[:, ids]
        relative = answers - raw.new_tensor(anchor[0]) + raw.new_tensor(weights * 2)
        normalized = relative + answers.logsumexp(dim=1, keepdim=True) - relative.logsumexp(dim=1, keepdim=True)
        shifted[:, ids] = normalized
        assert [decode_mass(row, ids, anchor, weights, 0)[1] for row in rows] == shifted.argmax(dim=1).tolist()
        assert (answers.logsumexp(dim=1) - normalized.logsumexp(dim=1)).abs().max().item() < 1e-12
    return rows


def measure(train, calibration, contrasts, signs, preserve_mass=False):
    from qwen_bridge import MODEL, REVISION, fit_affine, fit_memory_bridge, load_checkpoint

    model, tokenizer = load_checkpoint()
    started = monotonic()
    signal.alarm(300)

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    ids = [tokens(text).item() for text in SPELLINGS]
    assert len(set(ids)) == 4
    tp, tq, ty = train.T
    cp, cq, cy = calibration.T
    train_prefix = tokens(PROMPT)
    assert train_prefix.numel() * len(train) == 960
    train_vectors = memory(contrasts[tp], signs[tq], True)
    bridge, fit = fit_memory_bridge(model, train_prefix, [ids[1], ids[3]], train_vectors, ty, batch_size=6, full_vocab=True)
    previous = Path(__file__).resolve().parents[1] / "results/rtm-autoresearch-128.json"
    old_fit = json.loads(previous.read_text())["fits"]["upper"]
    assert fit == {k: old_fit[k] for k in fit}, "128 training trajectory should replay exactly"
    fit["inputTokens"] = 960
    cal_vectors = memory(contrasts.repeat(2, 1), torch.tensor([-1., 1.]).repeat_interleave(16), True)
    cal_indexes = cp + (signs[cq] == 1) * 16
    test_vectors = memory(contrasts, signs[HELD].expand(16), True)
    forwards = 0

    def evaluate(prefix, vectors, prior, mass_prior):
        nonlocal forwards
        rows = []
        for batch in vectors.split(8):
            logits = bridge.logits(model, prefix.repeat(len(batch), 1), batch)
            forwards += 1
            rows.extend(snapshot(logits, ids, prior, mass_prior))
        return rows

    prompts, mappings = {}, {}
    questions = MASS_PROMPTS if preserve_mass else PROMPTS
    weights = None
    with torch.no_grad():
        for key, prompt in questions.items():
            prefix = tokens(prompt)
            length = prefix.numel()
            frozen = model(prefix, use_cache=False, logits_to_keep=1).logits[:, -1]
            zero = bridge.logits(model, prefix, torch.zeros((1, 64)))
            forwards += 2
            assert torch.equal(frozen, zero)
            anchor = snapshot(frozen, ids, 0.0)[0]
            prior = offset(anchor)
            if preserve_mass and key == "seen":
                weights = case_weights(anchor)
            mass_prior = (anchor, weights) if preserve_mass else None
            prompts[key] = {"prompt": prompt, "tokens": length, "zeroMemoryExact": True, "anchor": anchor,
                            "clean": evaluate(prefix, test_vectors, prior, mass_prior),
                            "restored": evaluate(prefix, test_vectors, prior, mass_prior)}
            if key == "seen":
                calibration_rows = evaluate(prefix, cal_vectors, prior, mass_prior)
                calibration_offsets = {"centered": prior} if preserve_mass else {"raw": 0.0, "centered": prior}
                calibration_odds = {arm: [decode(calibration_rows[i], ids, shift, length)[0][0] for i in cal_indexes.tolist()]
                                    for arm, shift in calibration_offsets.items()}
                if preserve_mass:
                    calibration_odds["massPreserving"] = [decode_mass(calibration_rows[i], ids, anchor, weights, length)[0][0]
                                                         for i in cal_indexes.tolist()]

    for arm, odds in calibration_odds.items():
        mappings[arm] = fit_affine(odds, cy.tolist())
    mappings["direct"] = fit_affine((signs[cq] * contrasts[cp].prod(dim=1)).tolist(), cy.tolist())
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert forwards == 22 and monotonic() - started <= 300
    signal.alarm(0)
    return {"model": MODEL, "revision": REVISION, "pytorch": torch.__version__, "answerIds": ids,
            "vocabSize": frozen.shape[1], "fit": fit, "evaluationForwards": forwards, "prompts": prompts, "calibration": mappings,
            **({"caseLogWeights": weights} if preserve_mass else {})}


def summarize(cases, contrasts, signs, record, preserve_mass=False):
    ids = record["answerIds"]
    labels = {i: j // 2 for j, i in enumerate(ids)}
    assert len(ids) == len(labels) == 4
    assert record["evaluationForwards"] == 22
    assert record["fit"]["inputTokens"] == 960 and record["fit"]["training_forwards"] == record["fit"]["backwards"] == 20
    questions = MASS_PROMPTS if preserve_mass else PROMPTS
    candidate, reference = ("massPreserving", "centered") if preserve_mass else ("centered", "raw")
    weights = record["caseLogWeights"] if preserve_mass else None
    if preserve_mass:
        assert weights == case_weights(record["prompts"]["seen"]["anchor"])
    assert list(record["prompts"]) == list(questions)
    direct = (signs[HELD] * contrasts.prod(dim=1)).tolist()
    direct_answer = (calibrated(direct, record["calibration"]["direct"])[:, 1] > 0.5).long()
    results = {}
    for i, (key, prompt) in enumerate(record["prompts"].items()):
        assert prompt["prompt"] == questions[key] and prompt["zeroMemoryExact"] and prompt["tokens"] > 0
        assert len(prompt["clean"]) == len(prompt["restored"]) == 16
        prior = offset(prompt["anchor"])
        readouts = {"direct": {"calibration": record["calibration"]["direct"]}}
        native, mass_errors = {}, []
        if preserve_mass:
            neutral = prompt["anchor"][0]
            equalized = mass_adjusted(neutral, neutral, weights)
            assert max(equalized[:2]) == max(equalized[2:])
            assert abs(logsum(*equalized[:2]) - logsum(*equalized[2:])) < 1e-12
            assert abs(total_answer_mass(equalized) - total_answer_mass(neutral)) < 1e-12
        for arm, name in (("adapter", candidate), ("text", reference)):
            readouts[arm] = {"calibration": record["calibration"][name]}
            native[name] = {}
            for state in ("clean", "restored"):
                if name == "massPreserving":
                    decoded = [decode_mass(row, ids, prompt["anchor"], weights, prompt["tokens"]) for row in prompt[state]]
                    mass_errors.extend(abs(result[0][1] - decode(row, ids, 0.0, 0)[0][1])
                                       for result, row in zip(decoded, prompt[state], strict=True))
                else:
                    shift = prior if name == "centered" else 0.0
                    decoded = [decode(row, ids, shift, prompt["tokens"]) for row in prompt[state]]
                observations, tokens = zip(*decoded, strict=True)
                readouts[arm][state] = observations
                native[name][state] = torch.tensor(tokens)
        evaluated = physical_metrics(cases, contrasts, signs, readouts, bootstrap_seed=(13011 if preserve_mass else 12911) + 4 * i)
        tools = []
        for row in evaluated["tools"]:
            clean, dirty, restored, target = cases[row["tool"]][0].T
            control = (direct_answer[clean] == target).double().mean().item()
            scores = {}
            for arm, outputs in native.items():
                pred = torch.tensor([labels.get(t, -1) for t in outputs["clean"].tolist()])
                scores[arm] = {"coverage": (pred[clean] >= 0).double().mean().item(),
                               "cleanAccuracy": (pred[clean] == target).double().mean().item(),
                               "dirtyAccuracy": (pred[dirty] == target).double().mean().item(),
                               "repairMismatches": int((outputs["clean"][clean] != outputs["restored"][restored]).sum().item())}
            active = scores[candidate]
            probs = row["metrics"]["adapter"]
            upper = row["upperBrierDifference"]["direct"]
            gain = active["cleanAccuracy"] - scores[reference]["cleanAccuracy"]
            compare = gain >= -0.03 and row["upperBrierDifference"]["text"] <= 0.02 if preserve_mass else gain >= 0.10
            keep = (active["coverage"] >= 0.95 and compare and active["cleanAccuracy"] >= control - 0.03 and upper <= 0.02
                    and active["repairMismatches"] == 0 and probs["repairError"] <= 1e-6
                    and probs["dirty"] - probs["restored"] >= 0.05)
            details = {k: row[k] for k in ("tool", "digest", "calls", "episodes", "noiseSixteenths")}
            tools.append({**details, "native": scores, "directAccuracy": control,
                          "metrics": {candidate: probs, reference: row["metrics"]["text"], "direct": row["metrics"]["direct"]},
                          "upperBrierDifference": {"direct": upper, reference: row["upperBrierDifference"]["text"]}, "keep": keep})
        results[key] = {"baselineLogOdds": prior, "tools": tools}
        if preserve_mass:
            mass_error = max(mass_errors)
            assert mass_error <= 1e-12
            mean_gain = sum(t["metrics"][reference]["clean"] - t["metrics"][candidate]["clean"] for t in tools) / len(tools)
            results[key].update({"maxAnswerMassError": mass_error, "meanBrierGain": mean_gain})
    held = [value for key, value in results.items() if key != "seen"]
    keep = all(t["keep"] for value in held for t in value["tools"])
    if preserve_mass:
        keep = keep and all(value["meanBrierGain"] >= 0.01 for value in held)
    return {"keep": keep, "prompts": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--preserve-mass", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, train_digest = episodes("train")
    calibration, cal_digest = episodes("calibration")
    _, contrasts, _ = fixture()
    signs = phase(train, contrasts)
    run_id = "130" if args.preserve_mass else "129"
    cases = {f"{tool}-{level}": physical_rows(tool, rates, f"rtm/two-mode/{run_id}/{level}")
             for tool in ("compression", "csv") for level, rates in (("low", (1, 2, 1)), ("high", (2, 3, 2)))}
    data = {"run": run_id, "trainDigest": train_digest, "calibrationDigest": cal_digest, "phase": signs.tolist()}
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in data.items())
    else:
        record = {**data, **measure(train, calibration, contrasts, signs, args.preserve_mass)}
    verify_or_print({**record, "scores": summarize(cases, contrasts, signs, record, args.preserve_mass)}, args.verify)


if __name__ == "__main__":
    main()
