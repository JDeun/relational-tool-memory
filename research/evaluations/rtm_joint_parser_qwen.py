"""Read the full signed parser relation through the frozen product Qwen bridge."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from time import monotonic

import numpy as np
import rtm_approval_coverage as coverage
import rtm_effective_route_memory as routes
import rtm_grouped_memory_training as grouped
import rtm_inferred_parser_support as inferred
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import torch
from qwen_joint_triple_readout import QUESTIONS
from qwen_joint_pair_prefix import branch_cache, cache_tensors
from qwen_physical_lora import encode
from rtm_approval_support_audit import verified_parser

from rtm_model.memory import CAPABILITIES, FEATURES
from rtm_model.qwen import HYPOTHESIS_CONTEXTS, HYPOTHESIS_KNOTS, PersistentRTM, valid_hypothesis_anchors
from qwen35_checkpoint import MODEL, REVISION

RUN = 618
TOTAL = 16 / 16.25
RELATION = slice(16, 32)
TEXT_CONTROLS = ("The capital city of South Korea is", "Complete the series 2, 4, 6, 8,",
                 "대한민국의 수도는", "Un gato doméstico normalmente tiene cuatro")


class JointParserMemory(torch.nn.Module):
    def __init__(self, fitted):
        super().__init__()
        self.scopes = {scope: i for i, scope in enumerate(sorted(fitted))}
        matrices = [[lane[inferred.ESTIMATOR] for lane in fitted[scope]] for scope in self.scopes]
        self.register_buffer("tables", torch.as_tensor(np.asarray(matrices), dtype=torch.float64))
        self.register_buffer("masks", torch.arange(16, dtype=torch.long))
        permutation = []
        for target in range(4):
            order = (target, *(point for point in range(4) if point != target))
            permutation.append([sum(((mask >> j) & 1) << point for j, point in enumerate(order)) for mask in range(16)])
        self.register_buffer("addresses", torch.tensor(permutation, dtype=torch.long))

    def forward(self, rows):
        scope, route, gate, known, seen, query = rows.T
        assert not torch.any(known & (1 << query))
        assert torch.all(gate & (1 << query))
        weights = self.tables[scope, route, gate] * ((self.masks & known[:, None]) == seen[:, None])
        total = weights.sum(dim=-1, keepdim=True)
        assert torch.all(total > 0)
        return (weights / total).gather(1, self.addresses[query])


def expanded_bridge(original):
    bridge = deepcopy(original)
    hidden_size = original.projection.shape[0]
    columns = slice(hidden_size + RELATION.start, hidden_size + RELATION.stop)
    old = slice(hidden_size + 32, hidden_size + 34)
    with torch.no_grad():
        # The query is bit zero, so even and odd masks select the two calibrated memory columns.
        bridge.projection[:, RELATION] = original.projection[:, 32:34].repeat(1, 8) * (TOTAL / 2)
        bridge.projection[:, 32:34] = 0
        bridge.gate.weight[:, columns] = original.gate.weight[:, old].repeat(1, 8) * (TOTAL / 2)
        bridge.gate.weight[:, old] = 0
    return bridge.eval().requires_grad_(False)


def address_rows(archive, module):
    namespace = archive["namespace"]
    current, missing, restored, indexes = [], [], [], []
    for index, row in enumerate(archive["rows"]):
        route = row["effective"]["values"]["dispatch"]
        scope = module.scopes[row["effective"]["request"]["scope_id"]]
        target = row["query"]

        def state(diagnostic):
            by_route, _ = routes.states(row["initial"], diagnostic, include_pool=False)
            return (scope, route, *by_route[route], target)

        preview = row["preview"]
        current.append(state((preview,)))
        if "correction" in row:
            repeated = verified_parser(row["correction"], row["transport"], namespace)
            assert repeated["request"] == preview["request"] | {"sequence": 80}
            indexes.append(index)
            missing.append(state(()))
            restored.append(state((repeated,)))
    assert len(current) == 512 and len(indexes) == 64
    device = module.tables.device
    return tuple(torch.tensor(values, device=device) for values in (current, missing, restored, indexes))


def contexts(rows):
    return torch.stack((rows[:, 1], rows[:, 5] % 2), dim=1)


def vectors(joint, cue):
    state = torch.zeros((len(joint), 64), device=joint.device, dtype=torch.float32)
    state[:, 0], state[:, 1:5], state[:, 57] = cue, .5, TOTAL
    state[:, RELATION] = joint
    return state


def scalar_vectors(joint, cue):
    state = vectors(joint, cue)
    state[:, RELATION] = 0
    state[:, 32] = joint[:, ::2].sum(dim=1) * (TOTAL / 2)
    state[:, 33] = joint[:, 1::2].sum(dim=1) * (TOTAL / 2)
    return state


def model_log_odds(model, bridge, state, pairs, batch):
    output = []
    for current, group in zip(state.split(batch), pairs.split(batch), strict=True):
        prompts = [QUESTIONS[0].format(a=a, cue=b) for a, b in group.tolist()]
        encoded = encode(model.tokenizer, prompts).to(state.device)
        logits = bridge.logits(model.backbone, encoded.input_ids, current, attention_mask=encoded.attention_mask,
                               position_ids=encoded.position_ids)
        output.append((logits[:, model.answer_ids[1]] - logits[:, model.answer_ids[0]]).double())
    return torch.cat(output)


class ReusedPrompts:
    def __init__(self, model, device):
        self.model = model
        self.stems = {}
        self.snapshot = {}
        for a, b in HYPOTHESIS_CONTEXTS:
            prompt = QUESTIONS[0].format(a=a, cue=b)
            tokens = encode(model.tokenizer, [prompt]).input_ids.to(device)
            result = model.backbone(tokens[:, :-1], use_cache=True, logits_to_keep=1)
            self.stems[a, b] = (tokens, result.past_key_values)
            self.snapshot[a, b] = tuple(tensor.clone() for tensor in cache_tensors(result.past_key_values))

    def __call__(self, model, bridge, state, pairs, batch):
        assert model is self.model
        result = torch.empty(len(state), device=state.device, dtype=torch.float64)
        layer = model.backbone.get_submodule(bridge.layer_path)
        for key, (tokens, original) in self.stems.items():
            matching = ((pairs[:, 0] == key[0]) & (pairs[:, 1] == key[1])).nonzero().flatten()
            for indices in matching.split(batch):
                if not len(indices):
                    continue
                copies = branch_cache(original)
                copies.reorder_cache(indices.new_zeros(len(indices)))
                memory = state[indices]

                def inject(_layer, _args, hidden):
                    final = hidden[:, -1]
                    residual = bridge(final.to(bridge.projection.dtype), memory)
                    return torch.cat((hidden[:, :-1], (final + residual.to(final.dtype)).unsqueeze(1)), dim=1)

                with layer.register_forward_hook(inject):
                    last = tokens[:, -1:].expand(len(indices), -1)
                    logits = model.backbone(last, past_key_values=copies, use_cache=True, logits_to_keep=1).logits[:, -1]
                result[indices] = (logits[:, model.answer_ids[1]] - logits[:, model.answer_ids[0]]).double()
        return result

    def unchanged(self):
        return all(torch.equal(before, current) for key, (_, cache) in self.stems.items()
                   for before, current in zip(self.snapshot[key], cache_tensors(cache), strict=True))


def score_odds(model, odds, pairs, anchors):
    left, right = pairs.T
    calibrated = ((odds - model.centers[left, right]) * model.slopes[left, right]).sigmoid().tolist()
    forecasts = []
    for probability, pair in zip(calibrated, pairs.tolist(), strict=True):
        knots = anchors[tuple(pair)]
        assert knots[0] - 1e-4 <= probability <= knots[-1] + 1e-4
        forecasts.append(float(np.interp(probability, knots, HYPOTHESIS_KNOTS)))
    return forecasts


def general_logits(model, device):
    batch = encode(model.tokenizer, list(TEXT_CONTROLS)).to(device)
    return model(**batch, use_cache=False, logits_to_keep=1).logits.cpu()


def evaluate(archive, history, source, checkpoint, weights, device, batch, reuse_prompts):
    assert archive["run"] == coverage.REPLICATION_RUN
    started = monotonic()
    source_models = coverage.experiment.calibration_source(source)
    offered, prior, _ = inferred.candidates(stage.load_archive(history), source_models)
    fitted = inferred.fit_targets(archive, source_models, offered, prior)
    numeric_forecasts = inferred.predict(archive, fitted)
    return measure(archive, fitted, numeric_forecasts, checkpoint, weights, device, batch, started, reuse_prompts)


@torch.inference_mode()
def measure(archive, fitted, numeric_forecasts, checkpoint, weights, device, batch, started, reuse_prompts):
    joint_memory = JointParserMemory(fitted[coverage.FIXED]).to(device)
    model = PersistentRTM.load(checkpoint, weights, scope="r618-signed-parser", threads=4, warmup=False).to(device)
    bridge = expanded_bridge(model.bridge)
    observed, withdrawn, repaired, indexes = address_rows(archive, joint_memory)
    all_memory = joint_memory(observed)
    repair_memory = joint_memory(repaired)
    withdrawal_memory = joint_memory(withdrawn)
    assert torch.equal(all_memory[indexes], repair_memory)
    pairs = contexts(observed)
    scalar_reference = numeric_forecasts[coverage.FIXED]
    numeric = np.asarray([entry[inferred.ESTIMATOR] for entry in scalar_reference])
    marginal = all_memory[:, 1::2].sum(-1).cpu().numpy()
    in_tensor_error = float(np.max(np.abs(marginal - numeric)))
    assert in_tensor_error < 1e-12
    anchors = {}
    for pair in HYPOTHESIS_CONTEXTS:
        query = torch.zeros((len(HYPOTHESIS_KNOTS), FEATURES), device=device, dtype=torch.float32)
        query[:, CAPABILITIES:CAPABILITIES + 2] = query.new_tensor(pair)
        split = zip(query.split(batch), query.new_tensor(HYPOTHESIS_KNOTS).split(batch), strict=True)
        scores = torch.cat([model.read_qwen(desc, p) for desc, p in split]).tolist()
        assert valid_hypothesis_anchors(scores)
        anchors[pair] = scores
    general_before = general_logits(model, device)
    readout = ReusedPrompts(model, device) if reuse_prompts else model_log_odds
    odds = readout(model, bridge, vectors(all_memory, pairs[:, 1]), pairs, batch)
    forecasts = np.array(score_odds(model, odds, pairs, anchors))
    selected = pairs[indexes]
    new = vectors(repair_memory, selected[:, 1])
    if reuse_prompts and device.type == "cuda":
        torch.cuda.synchronize(device)
    cache_started = monotonic()
    restored = readout(model, bridge, new, selected, batch)
    if reuse_prompts and device.type == "cuda":
        torch.cuda.synchronize(device)
    cached_seconds = monotonic() - cache_started
    reference = readout(model, model.bridge, scalar_vectors(repair_memory, selected[:, 1]), selected, batch)
    intermediate = readout(model, bridge, vectors(withdrawal_memory, selected[:, 1]), selected, batch)
    # Check exact correction with the same row positions and batching as the re-execution.
    canonical = readout(model, bridge, vectors(all_memory[indexes], selected[:, 1]), selected, batch)
    cache_report = None
    if reuse_prompts:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        full_started = monotonic()
        uncached = model_log_odds(model, bridge, new, selected, batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        full_seconds = monotonic() - full_started
        cache_report = {"cases": len(indexes), "uncachedSeconds": full_seconds, "cachedSeconds": cached_seconds,
                        "maximumLogOddsDelta": float((uncached - restored).abs().max()), "prefixesUnchanged": readout.unchanged()}
    restored_p = np.array(score_odds(model, restored, selected, anchors))
    canonical_p = np.array(score_odds(model, canonical, selected, anchors))
    removed_p = np.array(score_odds(model, intermediate, selected, anchors))
    general_after = general_logits(model, device)
    restored_exact = int(np.count_nonzero(restored_p == canonical_p))
    changes = int(np.count_nonzero(np.abs(removed_p - canonical_p) >= .005))
    source_seal = grouped.seal({"qwen": forecasts.tolist(), "correction": restored_p.tolist(), "numeric": numeric.tolist()})
    truth, num_corrections = support.confirm_outcomes(archive, archive["namespace"], numeric_forecasts, fitted)
    assert num_corrections == 64 and source_seal == grouped.seal({"qwen": forecasts.tolist(), "correction": restored_p.tolist(),
                                                                "numeric": numeric.tolist()})
    brier = {key: float(np.mean((values - truth)**2)) for key, values in
             {"qwenJoint": forecasts, "numericLearned": numeric,
              "sameStructureDirect": np.asarray([entry["inferredDirect"] for entry in scalar_reference]),
              "previousLearned": np.asarray([entry["learnedSupport"] for entry in scalar_reference]), "uniform": .5}.items()}
    measured = {"numericVsQwenMaxProbability": float(np.max(np.abs(forecasts - numeric))),
                "scalarVsJointMaxLogOdds": float((restored - reference).abs().max()),
                "withdrawalProbabilityChanges": changes, "identicalReexecutedCorrections": restored_exact,
                "exactGeneralLogits": torch.equal(general_before, general_after), "inTensorMarginalError": in_tensor_error,
                "backboneAndBridgesFrozen": all(not p.requires_grad and p.grad is None for module in
                                               (model.backbone, model.bridge, bridge) for p in module.parameters())}
    gates = {"passThroughProbability": measured["numericVsQwenMaxProbability"] <= .02,
             "brierRetention": brier["qwenJoint"] - brier["numericLearned"] <= .005,
             "jointMatchesScalarOdds": measured["scalarVsJointMaxLogOdds"] <= .0002,
             "correctionReplay": restored_exact == 64 and changes >= 12,
             "generalQueries": measured["exactGeneralLogits"], "frozen": measured["backboneAndBridgesFrozen"]}
    result = {"run": RUN, "model": MODEL, "revision": REVISION, "device": str(device), "sourceRun": archive["run"],
            "physicalSeal": archive["forecastSeal"], "matchedPolicyCases": len(truth), "batch": batch,
            "timingSeconds": monotonic() - started, "brier": brier, "measurements": measured, "gates": gates,
            "forecasts": forecasts.tolist(), "correctionForecasts": restored_p.tolist(), "forecastSeal": source_seal}
    if cache_report is not None:
        gates.update(prefixesUnchanged=cache_report["prefixesUnchanged"],
                     reusedMatchesFull=cache_report["maximumLogOddsDelta"] <= .0002)
        result.update(run=620, prefixReuse=cache_report)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--reuse-prompts", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = evaluate(stage.load_archive(args.archive), args.history, args.source, args.checkpoint, args.weights,
                      torch.device(args.device), args.batch, args.reuse_prompts)
    print(json.dumps(result, sort_keys=True, indent=2))
