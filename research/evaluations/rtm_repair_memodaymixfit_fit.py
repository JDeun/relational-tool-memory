"""R9389. Train four matched bilingual ridge heads with nine fractional targets."""

import numpy as np
import rtm_repair_memodaymixfit_data as m


def blend(pair):
    p = np.arange(9, dtype=np.float64) / 8
    weight = p.reshape((9,) + (1,) * (pair.ndim - 1))
    return weight * pair[0] + (1 - weight) * pair[1]


def states(train, combined):
    yield "inside", combined[0].astype(np.float64)
    yield "avgX", blend(train["x"])
    yield "avgZ", blend(train["z"])
    yield "avgProduct", combined[1].astype(np.float64)


def fit(name, features, labels):
    rows = []
    width = features.shape[-1]
    for lang in (0, 1):
        x = features[:, lang::2].reshape(-1, width)
        y = labels[:, lang::2].reshape(-1)
        mu, sd = x.mean(0), x.std(0)
        sd[sd < 1e-9] = 1.0
        z = (x - mu) / sd
        b = y.mean()
        matrix = z @ z.T
        matrix.flat[:: len(matrix) + 1] += 0.1 * width * 9
        w = z.T @ np.linalg.solve(matrix, y - b)
        rows.append((mu, sd, w, b))
    return {
        f"{name}_{k}": np.stack(a)
        for k, a in zip(
            ("loc", "sd", "w", "bias"), zip(*rows, strict=True), strict=True
        )
    }


def heads(saved, i):
    return {k[2:]: v for k, v in saved.items() if k.startswith("qg"[i] + "_")}


def report():
    index = m.pair.focus.read(9267)["train_index"]
    labels = m.pair.focus.labels(index)
    target = blend(np.moveaxis(labels, -1, 0) * 2.0 - 1.0)
    all_heads = []
    for i, which in enumerate("qg"):
        train = m.pair.transfer.fresh.training(which)
        data = m.read(9387 + i)
        raw = data["combined"]
        if (
            max(
                abs(data["error"]).max(),
                abs(raw[:, 0] - train["z"][1]).max(),
                abs(raw[:, 8] - train["z"][0]).max(),
            )
            > 1e-4
        ):
            raise ValueError("Training endpoints or covariance failed")
        result = {}
        for k, x in states(train, raw):
            result.update(fit(k, x, target))
        all_heads.append(result)
    # Widths differ by model. Store each set separately without padding.
    out = {
        prefix + "_" + k: a
        for prefix, data in zip("qg", all_heads, strict=True)
        for k, a in data.items()
    }
    return {
        "run": 9389,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9267, 9268, 9310, 9387, 9388)],
        "layout": "FP64 matched ridge heads. Each pair has total weight one over nine trust values. Two languages, four bases and two separately trained backbones.",
    }, out


if __name__ == "__main__":
    m.io.save(m.file(9389, "fit"), *report())
