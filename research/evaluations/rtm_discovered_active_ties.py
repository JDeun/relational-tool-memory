"""Compare learned and direct tie-breaks for the same bounded physical interventions."""

import argparse
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
from time import monotonic

from safetensors.torch import load_file

from rtm_discovered_learned_memory import PROFILES, measures, policy_source
from rtm_function_worlds import descriptor
from rtm_gated_discovered_memory import native_variant
from rtm_model.memory import Observation
from rtm_model.probes import ProbeStudy
from rtm_model.qwen import PersistentRTM
from rtm_persistent_probes import rejection
from rtm_train_discovered_memory import CONTROLS, episode, exact_probability
from rtm_unlogged_conditions import brier


def plan_study(kind, baseline):
    predictors = tuple(descriptor(kind, *bits, 1) for bits in CONTROLS[1:])
    candidates = tuple((f"{u}{v}", tuple(baseline ^ (a & u) ^ (b & v) for a, b in CONTROLS[1:])) for u, v in CONTROLS)
    return ProbeStudy(predictors, candidates)


def trial(model, db, index):
    defaults, effects, visible, common = episode("active-probes-333", index)
    seed, observed = [], {}
    for kind, profile, malformed in sorted(row for row in visible if row[0] < 2 or row[1] == 0):
        identifier = f"seed-{kind}-{profile}-{malformed}"
        a, b = measures(db, PROFILES[profile])
        outcome = native_variant(db, kind, PROFILES[profile], malformed, defaults, effects, identifier)
        observed[kind, a, b, malformed] = outcome
        seed.append(Observation(identifier, identifier, descriptor(kind, a, b, malformed), outcome,
                                "intervention" if profile else "observation"))
    origin = observed[0, 1, 0, 1] ^ observed[0, 0, 0, 1], observed[1, 0, 1, 1] ^ observed[1, 0, 0, 1]
    rows = []
    for kind in (2, 3):
        baseline = observed[kind, 0, 0, 1]
        study = plan_study(kind, baseline)
        posteriors, actions = {}, {}
        for arm in ("direct", "learned"):
            model.memory.replace_observations(seed)
            before = model.memory.revision
            priors = [exact_probability((), baseline, origin, a, b, sharing=True) for a, b in CONTROLS[1:]]
            plan = model.plan_probe(study) if arm == "learned" else study.plan(before, study.survivors(seed), priors, epoch=model._probe_epoch)
            assert plan is not None and len(plan.hypotheses) == 4
            a, b = plan.descriptor[4:6]
            idx = CONTROLS.index((a, b))
            identifier = f"checked-{index}-{kind}-{idx}"
            outcome = native_variant(db, kind, PROFILES[idx], 1, defaults, effects, identifier)
            receipt = Observation(identifier, identifier, plan.descriptor, outcome, "intervention")
            rejection(lambda: model.record_probe(plan, replace(receipt, descriptor=descriptor(kind, 0, 0, 1))))
            model.record_probe(plan, receipt)
            rejection(lambda: model.record_probe(plan, receipt))
            assert len(study.survivors(model.memory.observations)) == 2
            posteriors[arm] = [exact_probability(((a, b, outcome),), baseline, origin, c, d, sharing=True) for c, d in CONTROLS[1:]]
            actions[arm] = {"profile": PROFILES[idx], "outcome": outcome}
        gold = [native_variant(db, kind, profile, 1, defaults, effects, f"heldout-{index}-{kind}-{profile}") for profile in PROFILES[1:]]
        rows.append({"world": index, "kind": kind, "shared_policy": common, "tools_received": actions,
                     "different_action": actions["direct"]["profile"] != actions["learned"]["profile"], "gold": gold,
                     "posteriors": posteriors, "brier": {arm: brier(values, gold)["brier"] for arm, values in posteriors.items()}})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    args = parser.parse_args()
    start = monotonic()
    model = PersistentRTM.load(args.checkpoint, args.candidate, scope="active-ties-333", warmup=False)
    with closing(policy_source()) as db:
        rows = [row for i in range(32) for row in trial(model, db, i)]
    groups = {name: {arm: mean(row["brier"][arm] for row in cohort) for arm in ("direct", "learned")}
              for name, cohort in (("all", rows), ("shared", [row for row in rows if row["shared_policy"]]),
                                   ("different", [row for row in rows if not row["shared_policy"]]))}
    choices = sum(row["different_action"] for row in rows)
    passed = (choices >= 6 and groups["all"]["direct"] - groups["all"]["learned"] >= .01
              and all(groups[key]["learned"] - groups[key]["direct"] <= .02 for key in ("shared", "different")))
    print(json.dumps({"run": 333, "decision": "keep" if passed else "discard", "seconds": monotonic()-start,
                      "candidate_sha256": model.weights_digest, "reports": groups, "different_actions": choices,
                      "interventions_per_arm": len(rows), "heldout_per_arm": sum(len(row["gold"]) for row in rows),
                      "approved_customer_cases": 0, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
