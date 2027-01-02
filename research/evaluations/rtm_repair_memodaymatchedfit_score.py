"""R9709. Evaluate the precommitted matched retraining on identical episodes."""

import numpy as np
import rtm_repair_memodayfocuspair_data as focus
import rtm_repair_memodaymatchedfit_data as m
from rtm_repair_memodayhinge_score import evaluate
from rtm_repair_memodaytwinnative_score import contrasts


def assess(panel, bank, seal):
    labels = focus.labels(panel["index"]).reshape(16, 16, 2)
    return evaluate(
        seal["scores"], seal["indices"], seal["prior"], bank["truth"], labels
    )


def compare(context, old):
    data = np.concatenate([context[:, :, :1], old], axis=2)
    gain, ci = contrasts(data)
    trained = ((gain[:, :2, 1] >= 1) & (ci[:, :2, 1, 0] > 0)).all(1) & (
        gain[:, 2, 1] >= -1
    )
    return {"crossGain": gain, "crossCi": ci, "trained": trained}


def report():
    result = assess(m.prev.read(9693), m.prev.read(9694), m.read(9708))
    result.update(compare(result["context"], m.prev.read(9699)["context"]))
    return m.meta(
        9709,
        [9693, 9694, 9699, 9708],
        "Same 512 histories and 16 contexts. Positive for matched merge. Cross gains compare matched merge with original R9698 paths, indices 1..15.",
        seed=946101,
        arms=m.ARMS,
        crossArms=["new", *m.prev.ARMS],
    ), result


if __name__ == "__main__":
    m.io.save(m.file(9709, "score"), *report())
