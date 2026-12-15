"""Value approved interventions from sealed support without reading held outcomes."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
import rtm_cross_tool_field_alignment as study
import rtm_held_relation_topologies as held
import rtm_six_field_acquisition as base
import rtm_spectral_relation_memory as spectral
import rtm_spectral_tool_transfer as trial

RUN = 585


def joint_measure(memory, state, actions, queries):
    observed, joint = np.zeros(len(actions)), np.zeros((len(actions), len(queries)))
    for projection, part in zip(spectral.PROJECTIONS, state, strict=True):
        if part is None:
            continue
        mask, ones = part
        local_actions, action_groups = np.unique(projection[list(actions)], return_inverse=True)
        local_queries, query_groups = np.unique(projection[list(queries)], return_inverse=True)
        local_mass = np.zeros(len(local_actions))
        local_joint = np.zeros((len(local_actions), len(local_queries)))
        for i, local_action in enumerate(local_actions):
            action_bit = 1 << int(local_action)
            if mask & action_bit and not ones & action_bit:
                continue
            branch, branch_ones = mask | action_bit, ones | action_bit
            local_mass[i] = memory.local_mass(branch, branch_ones)
            for j, local_query in enumerate(local_queries):
                query_bit = 1 << int(local_query)
                if branch & query_bit and not branch_ones & query_bit:
                    continue
                local_joint[i, j] = memory.local_mass(branch | query_bit, branch_ones | query_bit)
        observed += local_mass[action_groups]
        joint += local_joint[np.ix_(action_groups, query_groups)]
    return observed / len(spectral.AXES), joint / len(spectral.AXES)


def point_sets(support, queries):
    excluded = {*queries, *(point for point, _ in support)}
    return tuple(point for point in range(64) if point not in excluded)


def sufficient_statistics(memory, source, target, queries, candidates):
    source_state, target_state = memory.state(source), memory.state(target)
    source_mass = memory.measure(source_state)
    target_mass, target_probability = memory.read(target_state, queries)
    independence = held.MODE_PRIOR[-1]
    total = independence * source_mass * target_mass
    target_joint = total * target_probability
    source_event = joint_measure(memory, source_state, candidates["source"], ())[0]
    target_event, target_both = joint_measure(memory, target_state, candidates["target"], queries)
    events = {"source": independence * target_mass * source_event, "target": independence * source_mass * target_event}
    joint = {"source": events["source"][:, None] * target_probability,
             "target": independence * source_mass * target_both}
    for mode, mapping in enumerate(study.TABLES):
        weight = held.MODE_PRIOR[mode]
        mapped = (*source, *((int(mapping[point]), result) for point, result in target))
        mapped_queries = tuple(int(mapping[point]) for point in queries)
        state = memory.state(mapped)
        mass, probability = memory.read(state, mapped_queries)
        if mass:
            total += weight * mass
            target_joint += weight * mass * probability
            for role in study.ROLES:
                actions = candidates[role] if role == "source" else tuple(int(mapping[point]) for point in candidates[role])
                branch, coexist = joint_measure(memory, state, actions, mapped_queries)
                events[role] += weight * branch
                joint[role] += weight * coexist
    assert total > 0.
    return (total, target_joint / total, {role: values / total for role, values in events.items()},
            {role: values / total for role, values in joint.items()})


def plan(memory, source, target, queries):
    candidates = {"source": point_sets(source, queries), "target": point_sets(target, queries)}
    total, before, events, joint = sufficient_statistics(memory, source, target, queries, candidates)
    current = float(np.mean(before * (1 - before)))
    groups = {"single": {}, "allApproved": {}}
    for role in study.ROLES:
        p = np.clip(events[role], 0., 1.)
        residual = p * (1 - p)
        covariance = joint[role] - p[:, None] * before
        value = np.divide(np.mean(covariance ** 2, axis=1), residual, where=residual > 1e-12,
                          out=np.zeros(len(p)))
        assert np.max(value) <= current + 1e-12
        scores = dict(zip(candidates[role], value.tolist(), strict=True))
        for group, options in groups.items():
            usable = scores if group == "allApproved" else tuple(point for point in scores if point in base.PROBES)
            action = max(usable, key=lambda point: (round(scores[point], 10), -point))
            picked = candidates[role].index(action)
            options[role] = {"point": action, "expectedGain": scores[action], "newFields": (action >> 2).bit_count(),
                             "yesMass": float(p[picked])}
    for choices in groups.values():
        choices["chosen"] = max(study.ROLES, key=lambda role: (round(choices[role]["expectedGain"], 10), role))
    return {"before": current, "likelihood": total, "options": groups}, before, events, joint


def verify_branches(memory, source, target, queries, entry, before, joint_yes):
    role = entry["chosen"]
    point = entry[role]["point"]
    masses, weighted = [], []
    for outcome in (0, 1):
        datum = (point, outcome)
        updated_source = (*source, datum) if role == "source" else source
        updated_target = (*target, datum) if role == "target" else target
        total, prediction, _, _ = sufficient_statistics(memory, updated_source, updated_target, queries,
                                                         {"source": (), "target": ()})
        masses.append(total)
        weighted.append(total * prediction)
    total = sum(masses)
    np.testing.assert_allclose((weighted[0] + weighted[1]) / total, before, atol=2e-12, rtol=0.)
    np.testing.assert_allclose(weighted[1] / total, joint_yes, atol=2e-12, rtol=0.)
    np.testing.assert_allclose(masses[1] / total, entry[role]["yesMass"], atol=2e-12, rtol=0.)


def summarize(rows):
    report = {}
    for group in ("single", "allApproved"):
        designs = [row["options"][group] for row in rows]
        selected = [row[row["chosen"]] for row in designs]
        report[group] = {"policies": len(selected), "sourceSelections": sum(row["chosen"] == "source" for row in designs),
                         "multiFieldSelections": sum(pick["newFields"] >= 2 for pick in selected),
                         "expectedGain": mean(pick["expectedGain"] for pick in selected),
                         "roleGains": {role: mean(row[role]["expectedGain"] for row in designs) for role in study.ROLES}}
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--prior", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.archive, "rt", encoding="utf-8") as handle:
        original = json.load(handle)
    assert original["run"] == trial.RUN and original["reader"] == sha256(args.prior.read_bytes()).hexdigest()
    memory, _, _ = trial.prior_memories(args.prior)
    results = []
    for row in original["rows"]:
        source = base.evidence(row["source"])
        target = base.evidence([*row["targetInitial"], *(entry["execution"] for entry in row["plans"])])
        queries = row["queries"]
        entry, before, _, joint = plan(memory, source, target, queries)
        np.testing.assert_allclose(before, row["predictions"]["spectral"], atol=2e-12, rtol=0.)
        selected = entry["options"]["allApproved"]
        role = selected["chosen"]
        index = point_sets(source if role == "source" else target, queries).index(selected[role]["point"])
        if row["episode"] % 8 == 0:
            verify_branches(memory, source, target, queries, selected, before, joint[role][index])
        results.append({"episode": row["episode"], **entry})
    print(json.dumps({"run": RUN, "evidenceRelease": original["release"], "evidenceSeal": original["forecastSeal"],
                      "summary": summarize(results), "rows": results}, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
