"""R9264. Decide whether to separate two responses without consulting evaluation labels."""

import numpy as np
import rtm_repair_memodaypairselect_fit as d


def predict(fit, raw):
    test = d.features(raw)
    kernel = np.square(test @ fit["unit"].swapaxes(-1, -2))
    y = (kernel @ fit["alpha"][..., None])[..., 0]
    return y.reshape(2, 2, 32, 4).transpose(0, 2, 1, 3).reshape(2, 64, 4)


def select(values, conflict):
    a, b = values
    return np.where(conflict & (a != b), values > values[::-1], a + b > 0)


def report():
    model = d.read(9263)
    score = []
    pred = np.empty((3, 3, 3, 5, 2, 64, 4), np.int8)
    panels = (d.limit.center.prev.gate, d.limit.center.prev, d.limit.center)
    for i, (panel, n) in enumerate(zip(panels, d.limit.PANELS, strict=True)):
        raw = panel.read(n - 1)
        y = predict(model, raw)
        score.append(y)
        prior = panel.read(n)["scores"]
        for j, key in enumerate(d.limit.ARMS):
            for phase, values in enumerate(prior[:, panel.ARMS.index(key)]):
                pred[i, phase, j] = np.stack(
                    [
                        select(values, y[0] > 0),
                        select(values, y[1] > 0),
                        values > 0,
                        select(values, False),
                        select(values, True),
                    ]
                )
    return {
        "run": 9264,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9226, 9227, 9238, 9239, 9252, 9253, 9263)],
        "arms": d.limit.ARMS,
        "modes": d.MODES,
        "layout": "Selector scores from report pairs alone, followed by choices over the two source-specific endpoint scores for every phase. Test targets and true disagreement are absent.",
    }, {"score": np.stack(score), "pred": pred}


if __name__ == "__main__":
    d.io.save(d.file(9264, "policy"), *report())
