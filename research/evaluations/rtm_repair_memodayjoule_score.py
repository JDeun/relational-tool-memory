"""R8612. Compare GPU energy per correct response, wall time and accuracy."""

import numpy as np
import rtm_repair_memodayjoule_data as data
from rtm_repair_memodayjoule_cost import summarize
from rtm_repair_memodayscope_score import stack


def decision(row):
    """Compare to each control separately. Ties in a block do not win."""
    h = row["blockHits"]
    j = row["blockJ"]
    valid = row["valid"]
    energy = row["joulesPerCorrect"]
    wall = row["wallSum"]
    enough = (h[:, 0:1] > 0) & (h[:, 1:] > 0)
    better = enough & (j[:, 0:1] * h[:, 1:] < j[:, 1:] * h[:, 0:1])
    return {
        "deltaPercent": 100
        * (np.stack([wall[0] / wall[1:], energy[0] / energy[1:]]) - 1),
        "lowerByBlock": better,
        "eligible": valid[0]
        & valid[1:]
        & better.all(0)
        & (row["hits"][0] >= row["hits"][1:])
        & (wall[0] <= 0.95 * wall[1:])
        & (energy[0] <= 0.95 * energy[1:]),
    }


def report():
    target = data.prior.read(8605)["target"]
    valid = data.read(8611)["valid"]
    results = []
    for j in range(2):
        row = summarize(data.read(8609 + j), target, valid[j])
        results.append({**row, **decision(row)})
    return {
        "run": 8612,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8605, 8609, 8610, 8611)],
        "models": data.MODELS,
        "columns": data.COLUMNS,
        "arms": data.ARMS,
        "layout": "Each 64-request same-arm interval uses measured total GPU energy. Delta percent is RTM relative to each comparator for summed batch time and joules per correct response respectively. Unusable paths require valid=false.",
    }, stack(results)


if __name__ == "__main__":
    data.io.save(data.file(8612, "score"), *report())
