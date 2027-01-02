"""R8795. Candidate decisions using a native, neutral or opposite reference."""

import numpy as np
import rtm_repair_memodayneutral_data as data


def decode(logits, allowed):
    pair = np.take_along_axis(logits, allowed, axis=-1)
    return np.where(pair[..., 1] > pair[..., 0], allowed[..., 1], allowed[..., 0])


def neutral(selected, off, allowed):
    return decode(selected.astype(np.float64) - off, allowed)


def compare(raw, future):
    s = raw[:, :, :4].astype(np.float64)
    allowed = np.sort(future, axis=-1)
    single = s[:, 1:5].reshape(64, 2, 2, 4, 8)
    base = s[:, None, None, 0]
    options = allowed[:, None, None]
    decisions = np.stack(
        (
            decode(single, options),
            neutral(single, base, options),
            decode(single - single[:, :, ::-1], options),
        ),
        axis=0,
    )
    return decisions, neutral(s[:, 5:7], s[:, None, 0], allowed[:, None])


def report():
    pred = []
    repair = []
    sources = []
    for study, n in data.STUDIES:
        offers = study.read(n)["future"]
        trials = [compare(study.read(n + k)["scores"], offers) for k in (2, 3)]
        pred.append(np.stack([v[0] for v in trials]))
        repair.append(np.stack([v[1] for v in trials]))
        sources.extend(data.PINS[n + k] for k in (0, 2, 3))
    return {
        "run": 8795,
        "registration": data.REG,
        "sources": sources,
        "layout": "Task, model, native/neutral/opposite, policy, copied/explicit, instruction, order. Repair holds independent damaged and restored choices.",
    }, {"pred": np.stack(pred), "repair": np.stack(repair)}


if __name__ == "__main__":
    data.io.save(data.file(8795, "policy"), *report())
