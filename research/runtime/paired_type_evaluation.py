import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

from paired_exchangeability import STATES, joint_law, pair_codes
from paired_reliability import (
    CONDITIONS, LAST_RESIDUAL, TYPES, fitted_laws, generate_source, marginalize, masses, posterior, score, untyped_groups,
)


ARCHIVE = Path(__file__).resolve().parents[1] / "results"


def histogram(codes, last, kinds=TYPES):
    counts = Counter(4 * kind + code for kind, code in zip(kinds, codes, strict=True))
    assert sum(counts.values()) == 5 and all(0 <= index < 8 for index in counts) and last in (0, 1)
    return (*(counts[i] for i in range(8)), last)


def pooled(hist):
    return (*(hist[i] + hist[i + 4] for i in range(4)), hist[-1])


def read_fixture(payload):
    data = json.loads(payload)
    assert data["report"] == json.loads((ARCHIVE / "rtm-autoresearch-083.json").read_text())
    cases = data["evidence"]
    assert len(cases) == 32 and len({row["batch"] for row in cases}) == 32
    physical = []
    for case in cases:
        old, corrected = case["previous"], case["corrected"]
        codes = tuple(entry["code"] for entry in corrected["pairs"])
        kinds = tuple(entry["kind"] for entry in corrected["pairs"])
        assert kinds == TYPES and codes == tuple(entry["code"] for entry in old["pairs"])
        assert all(old["pairs"][i]["kind"] == (kind ^ 1) for i, kind in enumerate(kinds))
        assert corrected["last"] == old["last"]
        before = histogram(codes, old["last"], tuple(kind ^ 1 for kind in kinds))
        after = histogram(codes, corrected["last"], kinds)
        assert pooled(before) == pooled(after)
        physical.append((case["family"], case["outcome"], before, after))
    return physical


def evaluation_grid(physical):
    states = [(pair_codes(bits), bits[-1]) for bits in STATES]
    by_state = [histogram(codes, last) for codes, last in states]
    assert len(set(by_state)) == 400
    grid = sorted(set(by_state) | {hist for _, _, before, after in physical for hist in (before, after)})
    return states, by_state, grid


def action(probability):
    return 0 if probability <= 0.1 else 1 if probability >= 0.9 else None


def evaluate(grid, estimates, physical):
    states, by_state, expected_grid = evaluation_grid(physical)
    assert grid == expected_grid
    assert all(len(values) == len(grid) and all(0 <= p <= 1 for p in values) for values in estimates.values())
    p_typed = dict(zip(grid, estimates["typed"], strict=True))
    p_pooled = {}
    for hist, p in zip(grid, estimates["pooled"], strict=True):
        key = pooled(hist)
        assert math.isclose(p_pooled.setdefault(key, p), p, rel_tol=0, abs_tol=1e-6)
    assert len(p_pooled) == 112
    source = generate_source()
    pair, _, last_rate = fitted_laws(source)
    direct = masses(pair, last_rate, states)
    policies = {"qwen_typed": [p_typed[h] for h in by_state], "qwen_pooled": [p_pooled[pooled(h)] for h in by_state],
                "direct_typed": posterior(direct), "direct_pooled": marginalize(direct, untyped_groups(states))}
    conditions = []
    for setting, local, residual in CONDITIONS:
        actual = [joint_law(setting, local, d)[0] for d in residual]
        last = joint_law(setting, local, LAST_RESIDUAL)[1]
        weights = masses(actual, last, states)
        scores = {name: score(p, weights) for name, p in policies.items()}
        candidate = scores["qwen_typed"]
        conditions.append({"setting": setting, "local": local, "residuals": residual, "scores": scores,
                           "type_gain": scores["qwen_pooled"]["brier"] - candidate["brier"],
                           "gap_to_direct": candidate["brier"] - scores["direct_typed"]["brier"]})
    keep_type = all(row["type_gain"] >= 0.02 for row in conditions[:2])
    keep_decision = keep_type and all(row["gap_to_direct"] <= 0.02 and row["scores"]["qwen_typed"]["coverage"] >= 0.25 and
                                     row["scores"]["qwen_typed"]["risk"] <= 0.10 for row in conditions[:2])
    real = {}
    for family in ("word", "plain_csv"):
        rows = [(y, before, after) for tool, y, before, after in physical if tool == family]
        assert len(rows) == 16
        weights = [(1 / 16, 0) if y == 0 else (0, 1 / 16) for y, _, _ in rows]
        before = [p_typed[hist] for _, hist, _ in rows]
        after = [p_typed[hist] for _, _, hist in rows]
        blind = [p_pooled[pooled(hist)] for _, hist, _ in rows]
        assert blind == [p_pooled[pooled(hist)] for _, _, hist in rows]
        real[family] = {"rows": len(rows), "before": score(before, weights), "corrected": score(after, weights),
                        "pooled": score(blind, weights), "actions_changed": sum(action(p) != action(q) for p, q in zip(before, after)),
                        "max_probability_change": max(abs(p - q) for p, q in zip(before, after))}
    return {"conditions": conditions, "physical": real, "keep_type": keep_type, "keep_decision_path": keep_decision}


if __name__ == "__main__":
    payload = sys.stdin.buffer.read()
    artifact = json.loads(Path(sys.argv[1]).read_text())
    assert hashlib.sha256(payload).hexdigest() == artifact["fixture_sha256"]
    result = evaluate([tuple(row) for row in artifact["grid"]], artifact["probabilities"], read_fixture(payload))
    assert json.loads(json.dumps(result)) == artifact["analysis"]
