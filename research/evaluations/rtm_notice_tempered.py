"""R794. Leave a quarter of the shift from neutral unused until better evidence arrives."""

import rtm_notice_switch as switch
import torch

trial = switch.trial


def learn(evidence):
    base = switch.learn(evidence)
    h = base.pop("adaptive")
    return {**base, "switching": h, "adaptive": 0.5 + 0.75 * (h - 0.5)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial.cue.b.decoder.print_report(trial.report(trial.cue.symmetric.cohorts(), 794, learn))
