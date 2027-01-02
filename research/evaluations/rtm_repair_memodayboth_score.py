"""R8646. Accuracy under shared and opposing policies and matched GB10 costs."""

import numpy as np
import rtm_repair_memodayboth_data as data
from rtm_repair_memodayboth_cost import summarize
from rtm_repair_memodayboth_grade import SEED, grade
from rtm_repair_memodayscope_score import stack


def criteria(out):
    lower = out["interval"][..., 0]
    win = (out["delta"] >= 0.02) & (lower > 0)
    improved = win[:, :2, 0].all(1) & (lower[:, 2, 0] > -0.02)
    above = win[:, :, 1:7].all((1, 2))
    lex = win[:, :, 7].all(1)
    efficient = (lower[:, :, 1] > -0.02).all(1)
    for k in ("cost_wallSum", "cost_joulesPerCorrect"):
        efficient &= out[k][:, 0] <= 0.95 * out[k][:, 2]
    return {
        "wins": win,
        "improved": improved,
        "unique": above,
        "lexical": lex,
        "efficient": efficient,
    }


def report():
    ep, locked = data.read(8642), data.read(8645)
    order = data.permutation()
    pred = locked["prediction"]
    out = grade(pred[:, :, :, order.argsort()], ep["test"])
    target = out["target"][order]
    stats = []
    rows = []
    for i in range(2):
        raw = data.read(8643 + i)
        main = pred[i, :, 0]
        receipt = raw["receipt"].argmax(-1)
        general = raw["general"]
        if general.shape != (3, 120, 4) or np.any(general[:, :, 1] < 0):
            raise ValueError("Invalid general probes")
        scores = locked["score"][i]
        alt = pred[i, :, 2]
        truth = ep["test"].T[(raw["margin"] < 0).astype(int)]
        first = pred[i, :, 0]
        rows.append(
            {
                "changed": np.count_nonzero(receipt[:, 0] != main, axis=(1, 2)),
                "restoration": np.count_nonzero(receipt[:, 1] != main, axis=(1, 2)),
                "disabled": general[:, :, 0].max(axis=1),
                "forced": (general[:, :, 2] != general[:, :, 3]).mean(1),
                "flips": np.count_nonzero(
                    (scores[:, 0] < 0) != (scores[:, 2] < 0), axis=1
                ),
                "writes": np.count_nonzero(main != truth, axis=(1, 2)),
                "fixed": ((first == target) & (alt != target)).sum((1, 2)),
                "broken": ((first != target) & (alt == target)).sum((1, 2)),
                "ties": np.count_nonzero(scores == 0, axis=2),
            }
        )
        stats.append(summarize(raw, target[:256], locked["timedChanges"][i] == 0))
    out.update(stack(rows))
    out.update({"cost_" + k: v for k, v in stack(stats).items()})
    out.update(criteria(out))
    return {
        "run": 8646,
        "registration": data.REG,
        "sources": [data.PINS[i] for i in range(8641, 8646)],
        "arms": data.ARMS,
        "seed": SEED,
        "layout": "Rates in canonical order. Same and different require both destination dates. Costs for first 256 shuffled arrivals only.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8646, "score"), *report())
