"""R9071. Fixed ridge probability proxy. Only earlier memory links are supervised."""

import numpy as np
import rtm_repair_memodayproofbudget_data as data


def fit(table):
    chosen = table["ids"] >= 0
    x = table["features"][chosen]
    y = table["wrong"][chosen].astype(float)
    if x.shape != (len(y), 5) or len(y) == 0 or not np.isfinite(x).all():
        raise ValueError("Need finite training examples")
    mu = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-8] = 1
    z = (x - mu) / sd
    b = y.mean()
    w = np.linalg.solve(z.T @ z + len(y) * 0.05 * np.eye(5), z.T @ (y - b))
    return {"mu": mu, "sd": sd, "w": w, "b": np.asarray(b), "n": np.array(len(y))}


def risk(model, ids, x):
    z = (x - model["mu"]) / model["sd"]
    return np.where(ids >= 0, np.clip(z @ model["w"] + model["b"], 0, 1), 0)


def report():
    return {
        "run": 9071,
        "registration": data.REG,
        "sources": [data.PINS[9070]],
        "layout": "Mean, population scales, coefficients, unpenalized intercept, sample count. Clipped at inference.",
    }, fit(data.read(9070))


if __name__ == "__main__":
    data.io.save(data.file(9071, "fit"), *report())
