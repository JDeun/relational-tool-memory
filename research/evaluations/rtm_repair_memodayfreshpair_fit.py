"""R9317. Weight differences between reports of the same question fourfold."""

import numpy as np
import rtm_repair_memodayfreshpair_data as m
from rtm_repair_memodayfocuspair_fit import features


def transform(a):
    if a.shape[0] != 256:
        raise ValueError("Expected both sources of 32 questions and four edges")
    paired = a.reshape(2, 32, 4, -1)
    return (2 * paired - paired.mean(axis=(0, 2), keepdims=True)).reshape(a.shape)


def fit(x, labels, reader):
    rows = []
    for lang in range(2):
        a = x[:, lang::2].reshape(256, -1).astype(float)
        y = labels[lang::2].transpose(2, 0, 1).reshape(256).astype(float) * 2 - 1
        loc, sd = a.mean(0), a.std(0)
        sd[sd < 1e-9] = 1
        centered = transform((a - loc) / sd)
        b = y.mean()
        target = transform(y - b)
        gram = centered @ centered.T + 0.2 * a.shape[-1] * np.eye(len(a))
        w = centered.T @ np.linalg.solve(gram, target)
        rows.append((loc, sd, w, b))
    return {
        reader + "_" + name: np.stack(values)
        for name, values in zip(
            ("loc", "sd", "w", "bias"), zip(*rows, strict=True), strict=True
        )
    }


def report():
    labels = m.focus.labels(m.focus.read(9267)["train_index"])
    heads = {}
    for model in m.MODELS:
        for name, x in features(m.training(model)).items():
            heads.update(fit(x, labels, model + "_" + name))
    return {
        "run": 9317,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9267, 9268, 9310)],
        "layout": "Two frozen language-specific heads per reader and backbone. Apply twice the residual minus the within-question mean to both standardized features and centered targets. No test inputs.",
    }, heads


if __name__ == "__main__":
    m.io.save(m.file(9317, "fit"), *report())
