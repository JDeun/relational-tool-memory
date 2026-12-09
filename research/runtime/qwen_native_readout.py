import argparse
import json
from pathlib import Path
import signal
from time import monotonic

import torch

from qwen_channel_interaction import HELD, PROMPT, calibrated, episodes, fixture, memory, phase
from qwen_physical_readout import physical_metrics, physical_rows
from two_mode_factorized import verify_or_print


def measure(train, calibration, contrasts, signs):
    from qwen_bridge import MODEL, REVISION, fit_affine, fit_memory_bridge, load_checkpoint

    model, tokenizer = load_checkpoint()
    started = monotonic()
    signal.alarm(360)

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    prefix = tokens(PROMPT)
    answer_ids = [tokens(text).item() for text in (" no", " yes")]
    assert len(set(answer_ids)) == 2 and prefix.numel() * len(train) == 960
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
                answers = logits[:, answer_ids]
                mass = (answers.logsumexp(dim=1) - logits.logsumexp(dim=1)).exp()
                values.extend((odds, weight, prefix.numel()) for odds, weight in
                              zip(answers.diff(dim=1).flatten().tolist(), mass.tolist(), strict=True))
                native.extend(logits.argmax(dim=1).tolist())
        return values, native

    fits, readouts = {}, {}
    for arm in ("pair", "full"):
        bridge, fit = fit_memory_bridge(model, prefix, answer_ids, train_vectors, ty, batch_size=6, full_vocab=arm == "full")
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
    used_tokens = sorted({t for arm in ("pair", "full") for t in readouts[arm]["greedyClean"]} | set(answer_ids))
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert monotonic() - started <= 360
    signal.alarm(0)
    return {"model": MODEL, "revision": REVISION, "pytorch": torch.__version__, "answerIds": answer_ids,
            "vocabSize": frozen.shape[1], "tokenText": {str(i): tokenizer.decode([i]) for i in used_tokens},
            "fits": fits, "readouts": readouts}


def summarize(cases, contrasts, signs, record):
    readouts = record["readouts"]
    answer_ids = torch.tensor(record["answerIds"])
    assert len(set(answer_ids.tolist())) == len(answer_ids) == 2
    for arm in ("pair", "full"):
        fit = record["fits"][arm]
        assert fit["parameters"] == 66625 and fit["zeroMemoryExact"]
        assert fit["training_forwards"] == fit["backwards"] == len(fit["train_loss"]) == 20
        assert fit["inputTokens"] == 960 and 0 <= fit["projection_norm"] <= 0.125
        for field in ("greedyClean", "greedyRestored"):
            values = readouts[arm][field]
            assert len(values) == 16 and all(0 <= i < record["vocabSize"] for i in values)
    comparison = {"adapter": readouts["full"], "text": readouts["pair"], "direct": readouts["direct"]}
    evaluated = physical_metrics(cases, contrasts, signs, comparison, bootstrap_seed=12711)
    direct_odds = (signs[HELD] * contrasts.prod(dim=1)).tolist()
    direct_answer = (calibrated(direct_odds, readouts["direct"]["calibration"])[:, 1] > 0.5).long()
    results = []
    for row in evaluated["tools"]:
        clean, dirty, restored, target = cases[row["tool"]][0].T
        truths = answer_ids[target]
        direct_accuracy = (direct_answer[clean] == target).double().mean().item()
        native, case_folded = {}, {}
        for arm in ("pair", "full"):
            raw = torch.tensor(readouts[arm]["greedyClean"])
            fixed = torch.tensor(readouts[arm]["greedyRestored"])[restored]
            valid = (raw[clean, None] == answer_ids).any(dim=1)
            native[arm] = {"validFraction": valid.double().mean().item(),
                           "cleanAccuracy": (raw[clean] == truths).double().mean().item(),
                           "dirtyAccuracy": (raw[dirty] == truths).double().mean().item(),
                           "restoredAccuracy": (fixed == truths).double().mean().item(),
                           "restoredMismatches": int((fixed != raw[clean]).sum().item())}
            semantics = {"no": 0, "yes": 1}
            folded = torch.tensor([semantics.get(record["tokenText"][str(t)].strip().casefold(), -1) for t in raw.tolist()])
            case_folded[arm] = {"validFraction": (folded[clean] >= 0).double().mean().item(),
                                "cleanAccuracy": (folded[clean] == target).double().mean().item()}
        full, pair = row["metrics"]["adapter"], row["metrics"]["text"]
        upper = {"pair": row["upperBrierDifference"]["text"], "direct": row["upperBrierDifference"]["direct"]}
        keep = (native["full"]["validFraction"] >= 0.95 and full["answerMass"] >= 0.50
                and full["answerMass"] - pair["answerMass"] >= 0.20
                and native["full"]["cleanAccuracy"] >= direct_accuracy - 0.03
                and max(upper.values()) <= 0.02 and full["dirty"] - full["restored"] >= 0.05
                and full["repairError"] <= 1e-6 and native["full"]["restoredMismatches"] == 0)
        details = {key: row[key] for key in ("tool", "digest", "calls", "episodes", "noiseSixteenths")}
        results.append({**details, "metrics": {"full": full, "pair": pair, "direct": row["metrics"]["direct"]},
                        "native": native, "postHocCaseFold": case_folded, "directAccuracy": direct_accuracy,
                        "upperBrierDifference": upper, "keep": keep})
    return {"keep": all(row["keep"] for row in results), "tools": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, train_digest = episodes("train")
    calibration, cal_digest = episodes("calibration")
    _, contrasts, _ = fixture()
    signs = phase(train, contrasts)
    cases = {f"{tool}-{level}": physical_rows(tool, rates, f"rtm/two-mode/127/{level}")
             for tool in ("compression", "csv") for level, rates in (("low", (1, 2, 1)), ("high", (2, 3, 2)))}
    data = {"run": "127", "trainDigest": train_digest, "calibrationDigest": cal_digest, "phase": signs.tolist()}
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in data.items())
    else:
        record = {**data, **measure(train, calibration, contrasts, signs)}
    verify_or_print({**record, "scores": summarize(cases, contrasts, signs, record)}, args.verify)


if __name__ == "__main__":
    main()
