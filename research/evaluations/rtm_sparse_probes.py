import argparse
from dataclasses import replace
import json
from pathlib import Path
import signal
import sys
from time import monotonic

from safetensors.torch import load_file
import torch

from rtm_model.memory import RelationMemory
from rtm_model.qwen import PersistentRTM
from rtm_function_worlds import World
from rtm_persistent_probes import run_probes
from rtm_persistent_transfer import score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    args = parser.parse_args()
    signal.alarm(420)
    started = monotonic()
    model = PersistentRTM.load(args.checkpoint, args.weights, scope="evaluation-215")
    original = RelationMemory().eval().requires_grad_(False)
    original.load_state_dict(load_file(args.baseline), strict=True)
    forecasts = {name: [] for name in ("beforeProbes", "original", "augmented", "originalMemory", "augmentedMemory")}
    expected = []
    for index in range(12):
        world = World("probe-sparse-confirmation", index)
        study, queries, without, last, hypothesis = run_probes(model, world)
        records = model.memory.observations
        original.replace_observations(records)
        with torch.inference_mode():
            x, augmented, usable = model.memory.scores(queries)
            _, control, control_usable = original.scores(queries)
            assert usable.all() and control_usable.all()
            estimates = model.read_qwen(x.repeat(2, 1), torch.cat((augmented, control))).tolist()
        forecasts["beforeProbes"].extend(without)
        forecasts["augmented"].extend(estimates[:2])
        forecasts["original"].extend(estimates[2:])
        forecasts["augmentedMemory"].extend(augmented.tolist())
        forecasts["originalMemory"].extend(control.tolist())
        if index < 2:
            confirmed = model.predict(queries)
            model.correct(replace(last, rejected=1 - last.rejected))
            assert model.probe_conclusion(study) != hypothesis and model.predict(queries) != confirmed
            model.correct(last)
            assert model.probe_conclusion(study) == hypothesis and model.predict(queries) == confirmed
        expected.extend(world.result(row, f"target-{i}", target=True) for i, row in enumerate(queries))
        for record in records:
            model.retract(record.identity)
        print(f"215: completed world {index + 1}/12", file=sys.stderr, flush=True)
    arms = {name: score(values, expected) for name, values in forecasts.items()}
    delta = arms["original"]["brier"] - arms["augmented"]["brier"]
    passed = delta >= 0.03 and arms["beforeProbes"]["brier"] - arms["augmented"]["brier"] >= 0.05
    print(json.dumps({"run": 215, "seconds": monotonic() - started, "weightsSha256": model.weights_digest,
                      "worlds": 12, "confirmed": 12, "physicalSourceInterventions": 24, "targetQueries": 24,
                      "exactCorrectionAudits": 2, "arms": arms, "matchedQwenGain": delta,
                      "decision": "keep" if passed else "discard"}, indent=2))


if __name__ == "__main__":
    main()
