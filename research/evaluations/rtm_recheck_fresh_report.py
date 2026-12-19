"""R923–926. Resolve the phase label namespace without changing the sealed trial."""

from unittest.mock import patch

import rtm_recheck_fresh_trial as trial
import torch


def report():
    score = trial.inputs.learn.score
    assert not hasattr(score, "phases")
    with patch.object(score, "phases", score.check.phases, create=True):
        return trial.report()


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial.b.decoder.print_report(report())
