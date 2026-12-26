"""R995. Compare constrained and original mimicry using the same forecasts and targets."""

import rtm_constrained_imitation as task
import torch

DIGEST = "f0b928d8fae1800439322882e021d1ae3955bd78612f22b6e259d27e78549b3e"


def report():
    doc = task.task.b.fresh.read(task.PATH)
    assert task.task.trial.digest(doc) == DIGEST
    result = task.prior.evaluate(doc, task.task.build(normalize=True))
    return result | {"diagnostics": task.diagnostics(doc)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    task.task.b.decoder.print_report(report())
