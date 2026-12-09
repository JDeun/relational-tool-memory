import hashlib
import json
import math
import sys
from pathlib import Path

from paired_exchangeability import rounded
from paired_question_evaluation import score_questions, sigmoid
from paired_type_evaluation import ARCHIVE, evaluation_grid, read_fixture


QUESTIONS = {
    "error_failure": "After recovery, would validation reject this record? Answer:",
    "error_success": "After recovery, would validation accept this record? Answer:",
    "validity_failure": "Is the decoded record incorrect? Answer:",
    "validity_success": "Is the decoded record correct? Answer:",
}
CANDIDATES = ("unsigned", "signed")


def evaluate(readouts, adapters, physical, archived):
    _, _, grid = evaluation_grid(physical)
    assert [list(hist) for hist in grid] == archived["grid"]
    predictions = {}
    for key in QUESTIONS:
        current = {"routed_qwen": archived["probabilities"]["typed"]}
        for name in CANDIDATES:
            mapping = adapters[name]["calibration"]
            logits = readouts[name][key]
            assert len(logits) == len(grid) and all(math.isfinite(value) for value in logits)
            current[name] = [sigmoid(mapping["scale"] * value + mapping["bias"]) for value in logits]
        predictions[key] = current
    report = score_questions(predictions, physical, CANDIDATES)
    direct_gates = dict.fromkeys(CANDIDATES, True)
    gains = []
    for condition in report["conditions"][:2]:
        questions = list(condition["questions"].values())
        worst = {name: max(q[name]["brier"] for q in questions) for name in (*CANDIDATES, "routed_qwen", "routed_direct")}
        condition["worst_brier"] = worst
        gains.append(worst["unsigned"] - worst["signed"])
        for name in direct_gates:
            direct_gates[name] &= all(q[name]["brier"] <= q["routed_direct"]["brier"] + 0.02 and
                                      q[name]["coverage"] >= 0.25 and q[name]["risk"] <= 0.10 for q in questions)
    keep = report["keep_question_transfer"]["signed"] and all(gain >= 0.05 for gain in gains)
    return {**report, "worst_question_brier_gains": gains, "direct_gates": direct_gates, "keep_signed": keep}


if __name__ == "__main__":
    payload = sys.stdin.buffer.read()
    artifact = json.loads(Path(sys.argv[1]).read_text())
    archived = (ARCHIVE / "rtm-autoresearch-084.json").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == artifact["fixture_sha256"]
    assert hashlib.sha256(archived).hexdigest() == artifact["archive_sha256"]
    assert artifact["test_prompts"] == QUESTIONS
    result = evaluate(artifact["readouts"], artifact["adapter"], read_fixture(payload), json.loads(archived))
    assert rounded(result) == rounded(artifact["analysis"])
