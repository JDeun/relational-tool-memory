import json
import signal
from time import monotonic

import torch

from rtm_model.memory import RelationMemory, SLOTS, WIDTH
from rtm_function_worlds import World
from rtm_persistent_transfer import SEED, evaluate, fit, training


class IndependentWriter(RelationMemory):
    def __init__(self):
        super().__init__(relational=False)

    def write_state(self, descriptors, outcomes, mass, groups):
        state = super().write_state(descriptors, outcomes, mass, groups)
        y = outcomes.unsqueeze(-1)
        individual = torch.cat((descriptors, 1 - descriptors, y, 1 - y), dim=-1)
        addresses, content = self.write(individual).split((SLOTS, WIDTH), dim=-1)
        amounts = addresses.softmax(dim=-1) * mass.unsqueeze(-1)
        return state._replace(relations=amounts.transpose(1, 2) @ content / (amounts.sum(dim=1).unsqueeze(-1) + 0.05))


def main():
    signal.alarm(300)
    started = monotonic()
    torch.set_num_threads(2)
    data = training([World("training", i) for i in range(384)])
    candidate, candidate_log = fit(data, relational=True)
    control, control_log = fit(data, relational=True, architecture=IndependentWriter)
    assert candidate_log["parameters"] == control_log["parameters"]
    assert candidate_log["writerMaximumGradient"] > 0 and control_log["writerMaximumGradient"] > 0
    final = evaluate({"pairedWriter": candidate, "individualWriter": control}, "capacity-holdout", 96, target=True)
    delta = final["arms"]["individualWriter"]["brier"] - final["arms"]["pairedWriter"]["brier"]
    print(json.dumps({"run": 211, "seed": SEED, "seconds": monotonic() - started,
                      "training": {"pairedWriter": candidate_log, "individualWriter": control_log}, "holdout": final,
                      "gain": delta, "decision": "keep" if delta >= 0.01 else "discard"}, indent=2))


if __name__ == "__main__":
    main()
