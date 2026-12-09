import argparse
import hashlib
import json
from pathlib import Path
import signal
from time import monotonic

import torch

from track_b_hidden_stage_revision import episode_data, stage_success
from track_b_moment_initialization import role_signals
from track_b_paired_hazard_calibration import CONDITIONS, calibration, readout_params
from track_b_role_readout import RESEARCH, slot_fixture
from two_mode_factorized import verify_or_print


DOMAIN = "rtm/hidden-stage-revision/110"
PROMPT = "A pipeline succeeds only when both stages succeed. Did the pipeline fail? Answer yes or no."
STATES = ("clean", "dirty", "restored")


def stage_inputs(rows, model, scale, stats, methods, states):
    inputs = {key: torch.tensor([row[key] for row in rows], dtype=torch.float64) * scale for key in ("old", *states)}
    query = torch.tensor([row["query"] for row in rows])
    idx = torch.arange(len(rows))
    outcome = torch.tensor([row["target"] for row in rows])
    result = {}
    for method in methods:
        first, hazard, last = readout_params(method, model, stats)
        result[method] = {
            state: (stage_success(first, hazard, inputs["old"], inputs[state], late_strength=last)[idx, query] * 1000).round().long()
            for state in states
        }
    return result, outcome


def dataset():
    archived = json.loads((RESEARCH / "results/rtm-autoresearch-107.json").read_text())
    fit = next(row for row in archived["fits"] if row["seed"] == 23 and row["method"] == "perStage")
    scale = -role_signals(slot_fixture())[23]["clean"][0]
    _, hazard, early, _, _ = CONDITIONS[0]
    late = (5, 5)
    support, meta = episode_data("train", 1024, early, hazard, domain=f"{DOMAIN}/train-moments", late_rates=late,
                                 paired=True, calibration=True)
    assert sum(meta["calls"].values()) == 6 * len(support)
    stats = calibration(support)
    ledger = {"trainMoments": meta}
    labeled = []
    for split in ("bridge", "affine"):
        rows, ledger[split] = episode_data("train", 120, early, hazard, domain=f"{DOMAIN}/{split}", late_rates=late, paired=True)
        assert [sum(row["query"] == q for row in rows) for q in range(4)] == [40, 40, 40, 0]
        features, target = stage_inputs(rows, fit, scale, stats, ("joint",), ("clean",))
        labeled.append((features["joint"]["clean"], target))

    cases = {}
    for split, hazard, early, late, shared in CONDITIONS:
        kwargs = {"domain": DOMAIN, "late_rates": late, "paired": True, "shared_current_error": shared}
        support, support_meta = episode_data(f"{split}-cal", 1024, early, hazard, calibration=True, **kwargs)
        assert sum(support_meta["calls"].values()) == 6 * len(support)
        rows, evaluation = episode_data(f"{split}-eval", 1024, early, hazard, **kwargs)
        assert all(row["query"] == 3 for row in rows)
        features, target = stage_inputs(rows, fit, scale, calibration(support), ("joint", "sharedNoise"), STATES)
        feature_digest = hashlib.sha256(json.dumps({name: {key: value.tolist() for key, value in views.items()}
                                                   for name, views in features.items()}, separators=(",", ":")).encode()).hexdigest()
        ledger[split] = {"support": support_meta, "evaluation": evaluation, "stageInputs": feature_digest}
        cases[split] = features, target
    return labeled, cases, ledger


def evidence_keys(affine, cases):
    joint = [values["joint"][state] for values, _ in cases.values() for state in STATES]
    equal_noise = [values["sharedNoise"][state] for values, _ in cases.values() for state in STATES]
    return {name: torch.cat((affine, *joint, *extra)).unique(dim=0).tolist()
            for name, extra in (("adapter", equal_noise), ("text", []))}


def memory(values):
    vectors = torch.zeros((len(values), 64))
    vectors[:, :2] = 8 * (torch.as_tensor(values).float() / 1000 - 0.5)
    return vectors


def measure(training, affine, keys):
    from qwen_bridge import MODEL, REVISION, fit_affine, fit_memory_bridge, load_checkpoint

    model, tokenizer = load_checkpoint()
    start = monotonic()
    signal.alarm(300)

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    prefix = tokens(PROMPT)
    answers = [tokens(answer).item() for answer in (" no", " yes")]
    assert len(set(answers)) == 2
    bridge, fit = fit_memory_bridge(model, prefix, answers, memory(training[0]), training[1], batch_size=6)
    assert fit["training_forwards"] == fit["backwards"] == 20
    records, forwards = {}, 0
    for name, pairs in keys.items():
        is_adapter = name == "adapter"
        seqs = [prefix] * len(pairs) if is_adapter else [
            tokens(f"Stage success probabilities in order: {a / 1000:.3f}, {b / 1000:.3f}. {PROMPT}") for a, b in pairs
        ]
        by_length = {}
        for idx, seq in enumerate(seqs):
            by_length.setdefault(seq.shape[1], []).append(idx)
        vectors = memory(pairs) if is_adapter else None
        output = [None] * len(pairs)
        calls = 0
        for length, matching in by_length.items():
            for offset in range(0, len(matching), 8):
                ids = matching[offset:offset + 8]
                batch = torch.cat([seqs[i] for i in ids])
                assert forwards < 240
                with torch.no_grad():
                    if is_adapter:
                        logits = bridge.logits(model, batch, vectors[ids]).double()
                    else:
                        logits = model(batch, use_cache=False, logits_to_keep=1).logits[:, -1].double()
                    chosen = logits[:, answers]
                    odds = chosen[:, 1] - chosen[:, 0]
                    mass = (chosen.logsumexp(dim=1) - logits.logsumexp(dim=1)).exp()
                calls += 1
                forwards += 1
                for i, score, probability in zip(ids, odds.tolist(), mass.tolist(), strict=True):
                    output[i] = (score, probability, length)
        table = {tuple(pair): row[0] for pair, row in zip(pairs, output, strict=True)}
        mapping = fit_affine([table[tuple(pair)] for pair in affine[0].tolist()], affine[1].tolist())
        records[name] = {"inputs": pairs, "outputs": output, "affine": mapping, "inferenceForwards": calls}
    assert all(not param.requires_grad and param.grad is None for param in model.parameters())
    assert monotonic() - start < 300
    signal.alarm(0)
    return {"model": MODEL, "revision": REVISION, "pytorch": torch.__version__, "adapterFit": fit, "readouts": records}


def score(cases, keys, readouts):
    for name, record in readouts.items():
        assert record["inputs"] == keys[name]
    assert sum(record["inferenceForwards"] for record in readouts.values()) <= 240
    tables = {}
    for name, record in readouts.items():
        values = torch.tensor(record["outputs"], dtype=torch.float64)
        assert torch.isfinite(values).all() and ((values[:, 1] >= 0) & (values[:, 1] <= 1)).all()
        assert (values[:, 2] > 0).all() and record["affine"]["scale"] > 0
        values[:, 0] = (values[:, 0] * record["affine"]["scale"] + record["affine"]["bias"]).sigmoid()
        tables[name] = {tuple(pair): value for pair, value in zip(keys[name], values.tolist(), strict=True)}
    reports = {}
    for split, (features, target) in cases.items():
        arms = {}
        for name, source, calibration_name in (("adapterJoint", "adapter", "joint"), ("adapterShared", "adapter", "sharedNoise"),
                                                ("textJoint", "text", "joint"), ("directJoint", None, "joint")):
            prediction, details = {}, {}
            for state, pairs in features[calibration_name].items():
                if source is None:
                    prediction[state] = 1 - (pairs.double() / 1000).prod(dim=1)
                else:
                    entries = torch.tensor([tables[source][tuple(pair)] for pair in pairs.tolist()], dtype=torch.float64)
                    prediction[state] = entries[:, 0]
                    if state == "clean":
                        details["answerMass"], details["inputTokens"] = entries[:, 1:].mean(dim=0).tolist()
            arms[name] = {**details, **{state: (2 * (p - target).square()).mean().item() for state, p in prediction.items()},
                          "repairError": (prediction["clean"] - prediction["restored"]).abs().max().item()}
        reports[split] = {"arms": arms, "tokenReduction": 1 - arms["adapterJoint"]["inputTokens"] / arms["textJoint"]["inputTokens"]}
    primary = [reports[split] for split in ("nominal", "unequal", "reversedUnequal")]
    nominal = primary[0]["arms"]
    repair = all(row["arms"]["adapterJoint"]["repairError"] <= 1e-6 for row in reports.values())
    transfer = nominal["adapterJoint"]["clean"] - nominal["adapterShared"]["clean"] <= 0.015
    transfer = transfer and all(row["arms"]["adapterShared"]["clean"] - row["arms"]["adapterJoint"]["clean"] >= 0.02
                                for row in primary[1:])
    passes_text = all(row["arms"]["adapterJoint"]["clean"] - row["arms"]["textJoint"]["clean"] <= 0.02 for row in primary)
    passes_direct = all(row["arms"]["adapterJoint"]["clean"] - row["arms"]["directJoint"]["clean"] <= 0.02 for row in primary)
    token_gate = all(row["tokenReduction"] >= 0.25 for row in primary)
    return {"keepTransfer": transfer and repair, "keepAdapter": passes_text and passes_direct and token_gate and repair,
            "passesText": passes_text, "passesDirect": passes_direct, "passesTokens": token_gate,
            "passesRepair": repair, "conditions": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    (training, affine), cases, ledger = dataset()
    keys = evidence_keys(affine[0], cases)
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert record["data"] == ledger
    else:
        record = {"run": "110", "data": ledger, **measure(training, affine, keys)}
    verify_or_print({**record, "scores": score(cases, keys, record["readouts"])}, args.verify)
