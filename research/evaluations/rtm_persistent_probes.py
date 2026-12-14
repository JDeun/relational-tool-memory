import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import signal
from time import monotonic

from rtm_model.memory import Observation
from rtm_model.probes import ProbeStudy
from rtm_model.qwen import PersistentRTM
from rtm_function_worlds import World, capability, descriptor
from rtm_persistent_transfer import score


def rejection(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("Expected the unsafe or mismatched receipt to be rejected.")


def run_probes(model, world):
    baseline = [record for record in world.observations if record.descriptor[4:] == (0, 0, 1)]
    defaults = {capability(record.descriptor): record.rejected for record in baseline}
    for record in baseline:
        model.observe(record)
    inputs = (descriptor(0, 1, 0, 1), descriptor(1, 0, 1, 1))
    alternatives = tuple((f"{a}{b}", (defaults[0] ^ a, defaults[1] ^ b)) for a, b in product((0, 1), repeat=2))
    study = ProbeStudy(inputs, alternatives)
    target_queries = [descriptor(kind, 1, 1, 1) for kind in (2, 3)]
    without = model.predict(target_queries)
    assert without == [None, None] and model.probe_conclusion(study) is None
    last = None
    for index in range(2):
        plan = model.plan_probe(study)
        assert len(plan.hypotheses) == 4 // (2 ** index)
        result = world.result(plan.descriptor, f"physical-probe-{index}")
        last = Observation(f"probe-{index}", f"intervention-{index}", plan.descriptor, result, "intervention")
        rejection(lambda: model.record_probe(plan, replace(last, group=baseline[0].group)))
        model.record_probe(plan, last)
        rejection(lambda: model.record_probe(plan, last))
    found = model.probe_conclusion(study)
    assert found == "".join(map(str, world.effects)) and model.plan_probe(study) is None
    return study, target_queries, without, last, found


def trial(model, world):
    study, target_queries, without, last, found = run_probes(model, world)
    with_probes = model.predict(target_queries)
    changed = replace(last, rejected=1 - last.rejected)
    model.correct(changed)
    assert model.probe_conclusion(study) != found
    assert model.predict(target_queries) != with_probes
    model.correct(last)
    assert model.probe_conclusion(study) == found and model.predict(target_queries) == with_probes
    snapshot = model.snapshot()
    rejection(lambda: model.restore({**snapshot, "scope": "other"}))
    expected = [world.result(row, f"unseen-{i}", target=True) for i, row in enumerate(target_queries)]
    for record in snapshot["observations"]:
        model.retract(record["identity"])
    return without, with_probes, expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    signal.alarm(420)
    started = monotonic()
    model = PersistentRTM.load(args.checkpoint, args.weights, scope="evaluation-210")
    before, after, outcomes = [], [], []
    for index in range(8):
        a, b, y = trial(model, World("probe-holdout", index))
        before.extend(a)
        after.extend(b)
        outcomes.extend(y)
    control, adapted = score(before, outcomes), score(after, outcomes)
    passed = control["brier"] - adapted["brier"] >= 0.05
    print(json.dumps({"run": 210, "seconds": monotonic() - started, "weightsSha256": model.weights_digest,
                      "confirmedWithinBudget": 8, "worlds": 8, "realSourceInterventions": 16, "targetQueries": 16,
                      "securityScopeMismatchRejected": True, "reuseAndStaleRejected": True, "exactCorrection": True,
                      "before": control, "after": adapted, "decision": "keep" if passed else "discard"}, indent=2))


if __name__ == "__main__":
    main()
