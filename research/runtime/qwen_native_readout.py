import argparse
import json
from pathlib import Path
import signal
from time import monotonic

import torch

from qwen_channel_interaction import HELD, PROMPT, calibrated, episodes, fixture, memory, phase
from qwen_physical_readout import physical_metrics, physical_rows
from two_mode_factorized import verify_or_print


def measure(train, calibration, contrasts, signs, compare_case=False):
    from qwen_bridge import MODEL, REVISION, fit_affine, fit_memory_bridge, load_checkpoint

    model, tokenizer = load_checkpoint()
    started = monotonic()
    signal.alarm(360)

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    prefix = tokens(PROMPT)
    answer_ids = [tokens(text).item() for text in (" no", " yes")]
    assert len(set(answer_ids)) == 2 and prefix.numel() * len(train) == 960
    arms = ("lower", "upper") if compare_case else ("pair", "full")
    training_ids = dict.fromkeys(arms, answer_ids)
    answer_groups = None
    if compare_case:
        upper_ids = [tokens(text).item() for text in (" No", " Yes")]
        assert len(set(answer_ids + upper_ids)) == 4
        training_ids["upper"] = upper_ids
        answer_groups = [list(group) for group in zip(answer_ids, upper_ids, strict=True)]
    tp, tq, ty = train.T
    cp, cq, cy = calibration.T
    train_vectors = memory(contrasts[tp], signs[tq], True)
    cal_vectors = memory(contrasts.repeat(2, 1), torch.tensor([-1., 1.]).repeat_interleave(16), True)
    cal_indexes = cp + (signs[cq] == 1) * 16
    test_vectors = memory(contrasts, signs[HELD].expand(16), True)

    with torch.no_grad():
        frozen = model(prefix, use_cache=False, logits_to_keep=1).logits[:, -1]

    def evaluate(bridge, vectors):
        values, native = [], []
        with torch.no_grad():
            for batch in vectors.split(8):
                logits = bridge.logits(model, prefix.repeat(len(batch), 1), batch).double()
                answers = logits[:, answer_ids] if answer_groups is None else logits[:, answer_groups].logsumexp(dim=-1)
                mass = (answers.logsumexp(dim=1) - logits.logsumexp(dim=1)).exp()
                values.extend((odds, weight, prefix.numel()) for odds, weight in
                              zip(answers.diff(dim=1).flatten().tolist(), mass.tolist(), strict=True))
                native.extend(logits.argmax(dim=1).tolist())
        return values, native

    fits, readouts = {}, {}
    for arm in arms:
        bridge, fit = fit_memory_bridge(model, prefix, training_ids[arm], train_vectors, ty, batch_size=6,
                                        full_vocab=compare_case or arm == "full")
        with torch.no_grad():
            assert torch.equal(bridge.logits(model, prefix, torch.zeros((1, 64))), frozen)
        observed, _ = evaluate(bridge, cal_vectors)
        mapping = fit_affine([observed[i][0] for i in cal_indexes.tolist()], cy.tolist())
        clean, clean_tokens = evaluate(bridge, test_vectors)
        restored, restored_tokens = evaluate(bridge, test_vectors)
        fits[arm] = {**fit, "inputTokens": prefix.numel() * len(train), "zeroMemoryExact": True}
        readouts[arm] = {"calibration": mapping, "clean": clean, "restored": restored,
                        "greedyClean": clean_tokens, "greedyRestored": restored_tokens}
    direct = signs[cq] * contrasts[cp].prod(dim=1)
    readouts["direct"] = {"calibration": fit_affine(direct.tolist(), cy.tolist())}
    used_tokens = {t for arm in arms for t in readouts[arm]["greedyClean"]} | set(answer_ids)
    spelling = {}
    if compare_case:
        base_probs = frozen[0].double().softmax(dim=0)
        base_token = int(base_probs.argmax().item())
        group_ids = [i for group in answer_groups for i in group]
        used_tokens.update(group_ids + [base_token])
        spelling = {"answerGroups": answer_groups, "frozenGreedy": base_token,
                    "frozenAnswerProbabilities": {str(i): base_probs[i].item() for i in group_ids}}
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert monotonic() - started <= 360
    signal.alarm(0)
    return {"model": MODEL, "revision": REVISION, "pytorch": torch.__version__, "answerIds": answer_ids,
            "vocabSize": frozen.shape[1], "tokenText": {str(i): tokenizer.decode([i]) for i in sorted(used_tokens)},
            "fits": fits, "readouts": readouts, **spelling}


def summarize(cases, contrasts, signs, record, compare_case=False):
    readouts = record["readouts"]
    reference, candidate = ("lower", "upper") if compare_case else ("pair", "full")
    answer_ids = record["answerIds"]
    assert len(set(answer_ids)) == len(answer_ids) == 2
    groups = record["answerGroups"] if compare_case else [[i] for i in answer_ids]
    labels = {i: label for label, group in enumerate(groups) for i in group}
    assert len(labels) == (4 if compare_case else 2)
    if compare_case:
        assert tuple(tuple(record["tokenText"][str(i)] for i in group) for group in groups) == ((" no", " No"), (" yes", " Yes"))
    for arm in (reference, candidate):
        fit = record["fits"][arm]
        assert fit["parameters"] == 66625 and fit["zeroMemoryExact"]
        assert fit["training_forwards"] == fit["backwards"] == len(fit["train_loss"]) == 20
        assert fit["inputTokens"] == 960 and 0 <= fit["projection_norm"] <= 0.125
        for field in ("greedyClean", "greedyRestored"):
            values = readouts[arm][field]
            assert len(values) == 16 and all(0 <= i < record["vocabSize"] for i in values)
    comparison = {"adapter": readouts[candidate], "text": readouts[reference], "direct": readouts["direct"]}
    evaluated = physical_metrics(cases, contrasts, signs, comparison, bootstrap_seed=12811 if compare_case else 12711)
    direct_odds = (signs[HELD] * contrasts.prod(dim=1)).tolist()
    direct_answer = (calibrated(direct_odds, readouts["direct"]["calibration"])[:, 1] > 0.5).long()
    results = []
    for row in evaluated["tools"]:
        clean, dirty, restored, target = cases[row["tool"]][0].T
        direct_accuracy = (direct_answer[clean] == target).double().mean().item()
        native, case_folded = {}, {}
        for arm in (reference, candidate):
            raw = readouts[arm]["greedyClean"]
            fixed = readouts[arm]["greedyRestored"]
            states = torch.tensor([labels.get(t, -1) for t in raw])
            corrected = torch.tensor([labels.get(t, -1) for t in fixed])
            native[arm] = {"validFraction": (states[clean] >= 0).double().mean().item(),
                           "cleanAccuracy": (states[clean] == target).double().mean().item(),
                           "dirtyAccuracy": (states[dirty] == target).double().mean().item(),
                           "restoredAccuracy": (corrected[restored] == target).double().mean().item(),
                           "restoredMismatches": int((torch.tensor(fixed)[restored] != torch.tensor(raw)[clean]).sum().item())}
            if not compare_case:
                semantics = {"no": 0, "yes": 1}
                folded = torch.tensor([semantics.get(record["tokenText"][str(t)].strip().casefold(), -1) for t in raw])
                case_folded[arm] = {"validFraction": (folded[clean] >= 0).double().mean().item(),
                                    "cleanAccuracy": (folded[clean] == target).double().mean().item()}
        active, control = row["metrics"]["adapter"], row["metrics"]["text"]
        upper = {reference: row["upperBrierDifference"]["text"], "direct": row["upperBrierDifference"]["direct"]}
        if compare_case:
            gain = native[candidate]["cleanAccuracy"] - native[reference]["cleanAccuracy"] >= 0.10
            base = labels.get(record["frozenGreedy"], -1)
            diagnostics = {"frozenNativeAccuracy": (target == base).double().mean().item()}
        else:
            gain = active["answerMass"] >= 0.50 and active["answerMass"] - control["answerMass"] >= 0.20
            diagnostics = {"postHocCaseFold": case_folded}
        keep = (gain and native[candidate]["validFraction"] >= 0.95
                and native[candidate]["cleanAccuracy"] >= direct_accuracy - 0.03
                and max(upper.values()) <= 0.02 and active["dirty"] - active["restored"] >= 0.05
                and active["repairError"] <= 1e-6 and native[candidate]["restoredMismatches"] == 0)
        details = {key: row[key] for key in ("tool", "digest", "calls", "episodes", "noiseSixteenths")}
        results.append({**details, "metrics": {candidate: active, reference: control, "direct": row["metrics"]["direct"]},
                        "native": native, **diagnostics, "directAccuracy": direct_accuracy,
                        "upperBrierDifference": upper, "keep": keep})
    return {"keep": all(row["keep"] for row in results), "tools": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--compare-case", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, train_digest = episodes("train")
    calibration, cal_digest = episodes("calibration")
    _, contrasts, _ = fixture()
    signs = phase(train, contrasts)
    run_id = "128" if args.compare_case else "127"
    cases = {f"{tool}-{level}": physical_rows(tool, rates, f"rtm/two-mode/{run_id}/{level}")
             for tool in ("compression", "csv") for level, rates in (("low", (1, 2, 1)), ("high", (2, 3, 2)))}
    data = {"run": run_id, "trainDigest": train_digest, "calibrationDigest": cal_digest, "phase": signs.tolist()}
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in data.items())
    else:
        record = {**data, **measure(train, calibration, contrasts, signs, args.compare_case)}
    verify_or_print({**record, "scores": summarize(cases, contrasts, signs, record, args.compare_case)}, args.verify)


if __name__ == "__main__":
    main()
