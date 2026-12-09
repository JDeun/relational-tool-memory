import hashlib
import json
import math
import sys
from pathlib import Path

from paired_exchangeability import joint_law, rounded
from paired_reliability import CONDITIONS, LAST_RESIDUAL, fitted_laws, generate_source, masses, posterior, score
from paired_type_evaluation import ARCHIVE, action, evaluation_grid, read_fixture


QUESTIONS = {
    "error_failure": "Will the recovered record contain an error? Answer:",
    "error_success": "Will the recovered record be free of errors? Answer:",
    "validity_failure": "Does restoration produce an invalid record? Answer:",
    "validity_success": "Does restoration produce a valid record? Answer:",
}


def sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1 + exp)


def consistency(failure, success, weights):
    # Both arrays have already been expressed as failure probabilities.
    pairs = [(p, q, w0 + w1) for p, q, (w0, w1) in zip(failure, success, weights, strict=True)]
    accepted = [(action(p), action(q), mass) for p, q, mass in pairs if action(p) is not None and action(q) is not None]
    coverage = math.fsum(mass for _, _, mass in accepted)
    return {"complement_gap": math.fsum(abs(p - q) * mass for p, q, mass in pairs),
            "joint_coverage": coverage,
            "same_answer_rate": math.fsum(mass for p, q, mass in accepted if p != q) / coverage if coverage else None}


def evaluate(raw, original_off, physical, archive):
    _, _, grid = evaluation_grid(physical)
    assert [list(hist) for hist in grid] == archive["grid"]
    mapping = archive["adapter"]["typed"]["calibration"]
    question_probs = {}
    canonical = archive["probabilities"]["typed"]
    for key in QUESTIONS:
        measured = raw[key]
        logits, off = measured["active"], measured["off"]
        assert len(logits) == len(grid) and all(math.isfinite(x) for x in [off, *logits])
        probs = {"native": [sigmoid(mapping["scale"] * value + mapping["bias"]) for value in logits],
                 "centered": [sigmoid(mapping["scale"] * (value - off + original_off) + mapping["bias"]) for value in logits],
                 "off": [sigmoid(off)] * len(grid)}
        if key.endswith("_success"):
            probs = {policy: [1 - p for p in values] for policy, values in probs.items()}
        question_probs[key] = {**probs, "routed_qwen": canonical}
    return score_questions(question_probs, physical, ("native", "centered"))


def score_questions(question_probs, physical, candidates):
    states, by_state, grid = evaluation_grid(physical)
    indices = {hist: i for i, hist in enumerate(grid)}
    policies = (*question_probs["error_failure"], "routed_direct")
    pair, _, last_rate = fitted_laws(generate_source())
    direct = posterior(masses(pair, last_rate, states))
    expanded = {key: {**{policy: [p[indices[h]] for h in by_state] for policy, p in values.items()},
                       "routed_direct": direct} for key, values in question_probs.items()}
    conditions = []
    passed = dict.fromkeys(candidates, True)
    for setting, local, residual in CONDITIONS:
        pair_law = [joint_law(setting, local, rate)[0] for rate in residual]
        last = joint_law(setting, local, LAST_RESIDUAL)[1]
        weights = masses(pair_law, last, states)
        question_scores = {key: {policy: score(p, weights) for policy, p in values.items()} for key, values in expanded.items()}
        pairs = {name: {policy: consistency(expanded[f"{name}_failure"][policy], expanded[f"{name}_success"][policy], weights)
                        for policy in policies} for name in ("error", "validity")}
        if residual[0] != residual[1]:
            for policy in passed:
                passed[policy] &= all(q[policy]["brier"] <= q["routed_qwen"]["brier"] + 0.02 for q in question_scores.values())
                passed[policy] &= all(p[policy]["complement_gap"] <= 0.10 for p in pairs.values())
        conditions.append({"setting": setting, "local": local, "residuals": residual, "questions": question_scores, "pairs": pairs})
    real = {}
    for family in ("word", "plain_csv"):
        rows = [(y, indices[before], indices[after]) for tool, y, before, after in physical if tool == family]
        assert len(rows) == 16
        weights = [(1 / 16, 0) if y == 0 else (0, 1 / 16) for y, _, _ in rows]
        real[family] = {key: {policy: {"before": score([p[before] for _, before, _ in rows], weights),
                                       "corrected": score([p[after] for _, _, after in rows], weights)}
                              for policy, p in values.items()} for key, values in question_probs.items()}
    return {"conditions": conditions, "physical": real, "keep_question_transfer": passed}


if __name__ == "__main__":
    payload = sys.stdin.buffer.read()
    artifact = json.loads(Path(sys.argv[1]).read_text())
    archived = (ARCHIVE / "rtm-autoresearch-084.json").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == artifact["fixture_sha256"]
    assert hashlib.sha256(archived).hexdigest() == artifact["archive_sha256"]
    assert artifact["prompts"] == QUESTIONS
    result = evaluate(artifact["readouts"], artifact["original_off"], read_fixture(payload), json.loads(archived))
    assert rounded(result) == rounded(artifact["analysis"])
