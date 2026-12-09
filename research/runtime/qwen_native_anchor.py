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
SPELLINGS = (" no", " No", " yes", " Yes")


def logsum(a, b):
    return max(a, b) + math.log1p(math.exp(-abs(a - b)))


def offset(anchor):
    values = anchor[0]
    return max(values[2:]) - max(values[:2])


def decode(row, token_ids, shift, length):
    values, other_id, other_max, other_sum = row
    a, b = (v + shift / 2 for v in values[:2])
    c, d = (v - shift / 2 for v in values[2:])
    scores = (a, b, c, d, other_max)
    ids = (*token_ids, other_id)
    top = max(zip(scores, ids, strict=True), key=lambda row: (row[0], -row[1]))[1]
    no, yes = logsum(a, b), logsum(c, d)
    answer_sum = logsum(no, yes)
    mass = math.exp(answer_sum - logsum(answer_sum, other_sum))
    return (yes - no, mass, length), top


def snapshot(logits, ids, shift):
    raw = logits.double()
    other = raw.clone()
    other[:, ids] = -torch.inf
    best, best_id = other.max(dim=1)
    rows = list(zip(raw[:, ids].tolist(), best_id.tolist(), best.tolist(), other.logsumexp(dim=1).tolist(), strict=True))
    assert [decode(row, ids, 0.0, 0)[1] for row in rows] == raw.argmax(dim=1).tolist()
    shifted = raw.clone()
    shifted[:, ids] += raw.new_tensor([shift / 2, shift / 2, -shift / 2, -shift / 2])
    assert [decode(row, ids, shift, 0)[1] for row in rows] == shifted.argmax(dim=1).tolist()
    return rows


def measure(train, calibration, contrasts, signs):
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

    def evaluate(prefix, vectors, prior):
        nonlocal forwards
        rows = []
        for batch in vectors.split(8):
            logits = bridge.logits(model, prefix.repeat(len(batch), 1), batch)
            forwards += 1
            rows.extend(snapshot(logits, ids, prior))
        return rows

    prompts, mappings = {}, {}
    with torch.no_grad():
        for key, prompt in PROMPTS.items():
            prefix = tokens(prompt)
            length = prefix.numel()
            frozen = model(prefix, use_cache=False, logits_to_keep=1).logits[:, -1]
            zero = bridge.logits(model, prefix, torch.zeros((1, 64)))
            forwards += 2
            assert torch.equal(frozen, zero)
            anchor = snapshot(frozen, ids, 0.0)[0]
            prior = offset(anchor)
            prompts[key] = {"prompt": prompt, "tokens": length, "zeroMemoryExact": True, "anchor": anchor,
                            "clean": evaluate(prefix, test_vectors, prior), "restored": evaluate(prefix, test_vectors, prior)}
            if key == "seen":
                calibration_rows = evaluate(prefix, cal_vectors, prior)
                calibration_offsets = {"raw": 0.0, "centered": prior}
                calibration_odds = {arm: [decode(calibration_rows[i], ids, shift, length)[0][0] for i in cal_indexes.tolist()]
                                    for arm, shift in calibration_offsets.items()}

    for arm, odds in calibration_odds.items():
        mappings[arm] = fit_affine(odds, cy.tolist())
    mappings["direct"] = fit_affine((signs[cq] * contrasts[cp].prod(dim=1)).tolist(), cy.tolist())
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert forwards == 22 and monotonic() - started <= 300
    signal.alarm(0)
    return {"model": MODEL, "revision": REVISION, "pytorch": torch.__version__, "answerIds": ids,
            "vocabSize": frozen.shape[1], "fit": fit, "evaluationForwards": forwards, "prompts": prompts, "calibration": mappings}


def summarize(cases, contrasts, signs, record):
    ids = record["answerIds"]
    labels = {i: j // 2 for j, i in enumerate(ids)}
    assert len(ids) == len(labels) == 4
    assert record["evaluationForwards"] == 22
    assert record["fit"]["inputTokens"] == 960 and record["fit"]["training_forwards"] == record["fit"]["backwards"] == 20
    assert list(record["prompts"]) == list(PROMPTS)
    direct = (signs[HELD] * contrasts.prod(dim=1)).tolist()
    direct_answer = (calibrated(direct, record["calibration"]["direct"])[:, 1] > 0.5).long()
    results = {}
    for i, (key, prompt) in enumerate(record["prompts"].items()):
        assert prompt["prompt"] == PROMPTS[key] and prompt["zeroMemoryExact"] and prompt["tokens"] > 0
        assert len(prompt["clean"]) == len(prompt["restored"]) == 16
        prior = offset(prompt["anchor"])
        readouts = {"direct": {"calibration": record["calibration"]["direct"]}}
        native = {}
        for arm, shift in (("adapter", prior), ("text", 0.0)):
            name = "centered" if arm == "adapter" else "raw"
            readouts[arm] = {"calibration": record["calibration"][name]}
            native[name] = {}
            for state in ("clean", "restored"):
                observations, tokens = zip(*(decode(row, ids, shift, prompt["tokens"]) for row in prompt[state]), strict=True)
                readouts[arm][state] = observations
                native[name][state] = torch.tensor(tokens)
        evaluated = physical_metrics(cases, contrasts, signs, readouts, bootstrap_seed=12911 + 4 * i)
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
            centered = scores["centered"]
            probs = row["metrics"]["adapter"]
            upper = row["upperBrierDifference"]["direct"]
            keep = (centered["coverage"] >= 0.95 and centered["cleanAccuracy"] - scores["raw"]["cleanAccuracy"] >= 0.10
                    and centered["cleanAccuracy"] >= control - 0.03 and upper <= 0.02
                    and centered["repairMismatches"] == 0 and probs["repairError"] <= 1e-6
                    and probs["dirty"] - probs["restored"] >= 0.05)
            details = {k: row[k] for k in ("tool", "digest", "calls", "episodes", "noiseSixteenths")}
            tools.append({**details, "native": scores, "directAccuracy": control,
                          "metrics": {"centered": probs, "raw": row["metrics"]["text"], "direct": row["metrics"]["direct"]},
                          "upperBrierDifference": {"direct": upper, "raw": row["upperBrierDifference"]["text"]}, "keep": keep})
        results[key] = {"baselineLogOdds": prior, "tools": tools}
    return {"keep": all(t["keep"] for key, v in results.items() if key != "seen" for t in v["tools"]), "prompts": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, train_digest = episodes("train")
    calibration, cal_digest = episodes("calibration")
    _, contrasts, _ = fixture()
    signs = phase(train, contrasts)
    cases = {f"{tool}-{level}": physical_rows(tool, rates, f"rtm/two-mode/129/{level}")
             for tool in ("compression", "csv") for level, rates in (("low", (1, 2, 1)), ("high", (2, 3, 2)))}
    data = {"run": "129", "trainDigest": train_digest, "calibrationDigest": cal_digest, "phase": signs.tolist()}
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in data.items())
    else:
        record = {**data, **measure(train, calibration, contrasts, signs)}
    verify_or_print({**record, "scores": summarize(cases, contrasts, signs, record)}, args.verify)


if __name__ == "__main__":
    main()
