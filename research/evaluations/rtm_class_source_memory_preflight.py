"""Development comparisons for balancing evidence from the same source."""

import argparse
import json
from dataclasses import replace
from statistics import mean

import torch

import rtm_grouped_memory_training as grouped
from rtm_query_local_experience_preflight import ConditionedExperience


class ClassNormalizedExperience(ConditionedExperience):
    def write_state(self, descriptors, outcomes, mass, groups):
        input_class = descriptors[..., -1]
        peers = ((groups[:, :, None] == groups[:, None, :])
                 & (input_class[:, :, None] == input_class[:, None, :]))
        mass_per_class = (peers * mass[:, None, :]).sum(dim=-1)
        normalized = mass / mass_per_class.clamp_min(torch.finfo(mass.dtype).eps)
        return super().write_state(descriptors, outcomes, normalized, groups)


class DeduplicatedExperience(ConditionedExperience):
    def write_state(self, descriptors, outcomes, mass, groups):
        same_group = groups[:, :, None] == groups[:, None, :]
        same_descriptor = (descriptors[:, :, None, :] == descriptors[:, None, :, :]).all(dim=-1)
        same_result = outcomes[:, :, None] == outcomes[:, None, :]
        duplicates = (same_group & same_descriptor & same_result & (mass[:, None, :] > 0)).sum(dim=-1)
        adjusted = mass / duplicates.clamp_min(1)
        source_mass = (same_group * adjusted[:, None, :]).sum(dim=-1)
        normalized = adjusted / source_mass.clamp_min(torch.finfo(mass.dtype).eps)
        return super().write_state(descriptors, outcomes, normalized, groups)


def duplicate_normal_inputs(models, development):
    deviations = {name: [] for name in models}
    for site in range(32):
        kind, mask, hidden, _, _ = grouped.world_policy(development, site)
        support = [grouped.row_for(kind, i, cell, defect, group, provenance,
                                   grouped.native(kind, bool(mask & (1 << cell)), bool(defect), i))
                   for i, (cell, defect, group, provenance) in enumerate(grouped.layout(development, site, hidden))]
        normal = next(row for row in support if row.descriptor[-1] == 0)
        augmented = [*support, *(replace(normal, identity=f"extra-normal-{i}") for i in range(16))]
        query = [grouped.context(kind, hidden, 1)]
        for name, model in models.items():
            model.restore(support, 1)
            probability, = model.predict(query)
            model.restore(augmented, 1)
            repeated, = model.predict(query)
            deviations[name].append(abs(probability - repeated))
    return {name: {"maxAbsoluteChange": max(delta), "meanAbsoluteChange": mean(delta)} for name, delta in deviations.items()}


def summarize(trained, histogram, development, control, candidate):
    models = {name: run[0] for name, run in trained.items()}

    def native_provider(payload):
        return grouped.resolve(development, **payload)

    calls = dict.fromkeys(("openapi", "mcp"), native_provider)
    rows, seal = grouped.collect(models, histogram, calls, development, 256, correction_arm=candidate)
    panels = {}
    for i, panel in enumerate(("unseen", "seenContext", "normal")):
        panels[panel] = {name: grouped.score([row["predictions"][name][i] for row in rows], [row["labels"][i] for row in rows])
                         for name in rows[0]["predictions"]}
    shifts = [(row["predictions"][control][0] - row["labels"][0])**2
              - (row["predictions"][candidate][0] - row["labels"][0])**2 for row in rows]
    return {"development": development, "sites": len(rows), "forecastSeal": seal, "gain": mean(shifts),
            "pairedInterval": grouped.confidence_interval(shifts), "panels": panels,
            "training": {name: run[1] for name, run in trained.items()},
            "duplicateNormalSameSource": duplicate_normal_inputs(models, development),
            "changedOnCorrection": sum(r["correction"]["changed"] for r in rows)}


def main():
    trials = {"class": ("rtm/534/input-class-source-development", "massByInputClassAndSource", ClassNormalizedExperience),
              "duplicates": ("rtm/535/source-duplicate-development", "sameSourceDuplicateWeight", DeduplicatedExperience)}
    parser = argparse.ArgumentParser()
    parser.add_argument("comparison", choices=trials)
    options = parser.parse_args()
    development, candidate, writer = trials[options.comparison]
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    *data, histogram = grouped.training()
    control = "sameInputClass"
    comparison = {control: ConditionedExperience, candidate: writer}
    trained = {name: grouped.train("grouped", data, torch.device("cuda"), architecture=kind)
               for name, kind in comparison.items()}
    print(json.dumps(summarize(trained, histogram, development, control, candidate), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
