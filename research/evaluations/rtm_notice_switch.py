"""R793. Marginalize reliability over persistent, occasionally reset states."""

import numpy as np
import rtm_notice_reliability as trial
import torch


def switching(evidence):
    states = np.array([0.1, 0.5, 0.9])
    prob = np.full((len(evidence), 3), 1 / 3)
    values = []
    for u in evidence.T:
        values.append(prob @ states)
        prob *= states * u[:, None] + (1 - states) * (1 - u[:, None])
        prob = (7 / 8) * prob / prob.sum(1, keepdims=True) + 1 / 24
    return np.stack(values, axis=1)


def learn(evidence):
    return {"adaptive": switching(evidence), "stationary": trial.pop.starting_trust(evidence)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial.cue.b.decoder.print_report(trial.report(trial.cue.symmetric.cohorts(), 793, learn))
