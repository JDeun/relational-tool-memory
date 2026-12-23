"""R8796. Evaluate both interventions and actual orders from frozen choices."""

import numpy as np
import rtm_repair_memodayneutral_data as data


def grade(pred, repair, future, choice, target):
    match = pred == future.transpose(0, 2, 1)[None, None, :, None]
    joint = match.all(axis=4).sum((2, 4))
    follow = match.sum((2, 5))
    selected = np.where(choice[:, None, None], pred[:, :, :, :, 1], pred[:, :, :, :, 0])
    hits = (selected == target[:, None, :]).sum((2, 4))
    active = pred[:, 1, :, 0]
    original = np.where(choice[:, None], active[:, :, 1], active[:, :, 0])
    other = np.where(choice[:, None], active[:, :, 0], active[:, :, 1])
    restored = (repair == np.stack([other, original], axis=2)).sum((1, 3))
    gain = (100 * (joint[:, 1, 0] - joint[:, 0, 0]) >= 5 * 256) & (
        hits[:, 1, 0] >= hits[:, 0, 0]
    )
    retained = 100 * (joint[:, 2, 0] - joint[:, 1, 0]) <= 2 * 256
    return {
        "joint": joint,
        "follow": follow,
        "hits": hits,
        "restored": restored,
        "gain": gain,
        "retained": retained,
    }


def report():
    lock = data.read(8795)
    rows = []
    sources = [data.PINS[8795]]
    for i, (study, n) in enumerate(data.STUDIES):
        rows.append(
            grade(
                lock["pred"][i],
                lock["repair"][i],
                study.read(n)["future"],
                study.read(n + 1)["choice"],
                study.read(n + 5)["target"],
            )
        )
        sources.extend(data.PINS[n + k] for k in (0, 1, 5))
    return {
        "run": 8796,
        "registration": data.REG,
        "sources": sources,
        "layout": "Task, model, reference, method. Gain tests neutral vs native. Retained tests the two-point margin vs opposite.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8796, "score"), *report())
