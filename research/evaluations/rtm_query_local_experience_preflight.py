"""R532 development only. Compare like-trained writers on native developer policies."""

import json
from statistics import mean

import torch
import rtm_grouped_memory_training as grouped
from rtm_model.memory import CAPABILITIES, RelationMemory

DEVELOPMENT = "rtm/532/input-class-development"

class ConditionedExperience(RelationMemory):
    def read_state(self, state, query):
        affinity = self.key(query).tanh() @ state.keys.transpose(-1, -2) / 4
        affinity = affinity + 3 * (query[..., :CAPABILITIES] @ state.descriptors[..., :CAPABILITIES].transpose(-1, -2))
        same_input_class = query[..., -1, None] == state.descriptors[:, None, :, -1]
        weights = affinity.exp() * state.weights.unsqueeze(1) * same_input_class
        experience = weights @ state.values / (weights.sum(-1, keepdim=True) + 0.05)
        relations = self.select(query).softmax(dim=-1) @ state.relations
        return self.read(torch.cat((query, experience, relations), dim=-1)).squeeze(-1)

def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    *data, histogram = grouped.training()
    controls = {"grouped": RelationMemory, "sameInputClass": ConditionedExperience}
    trained = {name: grouped.train("grouped", data, torch.device("cuda"), architecture=model)
               for name, model in controls.items()}
    models = {name: result[0] for name, result in trained.items()}
    def native_provider(payload):
        return grouped.resolve(DEVELOPMENT, **payload)

    calls = dict.fromkeys(("openapi", "mcp"), native_provider)
    rows, seal = grouped.collect(models, histogram, calls, DEVELOPMENT, 256, correction_arm="sameInputClass")
    panels = {}
    for index, panel in enumerate(("unseen", "seenContext", "normal")):
        panels[panel]={arm: grouped.score([row["predictions"][arm][index] for row in rows],
                                         [row["labels"][index] for row in rows])
                       for arm in rows[0]["predictions"]}
    shifts = []
    for row in rows:
        label = row["labels"][0]
        old = row["predictions"]["grouped"][0]
        new = row["predictions"]["sameInputClass"][0]
        shifts.append((old - label)**2 - (new - label)**2)
    print(json.dumps({"namespace": DEVELOPMENT, "developmentSites": len(rows), "forecastSeal": seal,
                      "training": {name: result[1] for name, result in trained.items()},
                      "brierGain": mean(shifts), "pairedInterval": grouped.confidence_interval(shifts),
                      "panels": panels, "correctionsChanged": sum(row["correction"]["changed"] for row in rows)},
                     sort_keys=True, indent=2))

if __name__ == "__main__":
    main()
