"""R1397. Certify attainable Brier margins without consulting tool outcomes."""

import argparse
import json

import numpy as np
import rtm_trust_unique_trial as trial

CASES = {
    "internal": ("tangent", "linear", "off"),
    "interaction": ("quadratic", "bilinear", "off"),
    "teacher_interaction": ("teacher_quadratic", "teacher_bilinear", "off"),
}
WEIGHTS = np.array([(i, j, 32 - i - j) for i in range(33) for j in range(33 - i)]) / 32
GATE = 0.0005


def ceilings(p, c):
    p, c = np.asarray(p, float), np.asarray(c, float)
    assert c.shape == (3, p.size) and p.shape == (p.size,) and p.size
    assert min(c.min(), p.min()) >= 0 and max(c.max(), p.max()) <= 1
    zero = (c - p) * (c + p)
    one = (c - p) * (c + p - 2)
    single = np.maximum(zero, one).mean(1)
    # Split the matrix product to limit peak working memory.
    upper = np.concatenate(
        [np.maximum(w @ zero, w @ one).mean(1) for w in np.array_split(WEIGHTS, 18)]
    )
    i = int(upper.argmin())
    assert upper[i] <= single.min() + 1e-12
    w = WEIGHTS[i]
    chosen = (w @ one > w @ zero).astype(float)
    witness = ((c - chosen) ** 2 - (p - chosen) ** 2).mean(1)
    assert abs(w @ witness - upper[i]) < 1e-12
    return {
        "single": single.tolist(),
        "bound": float(upper[i]),
        "weights": w.tolist(),
        "witness": witness.tolist(),
        "excluded": bool(upper[i] + 1e-12 < GATE),
    }


def old():
    frozen = trial.model.frozen()
    net = frozen["basic"]
    cross = frozen["cross"]
    teacher = frozen["teacher"]
    for d in (net, cross, teacher["network"]):
        assert d["valid"]
    arms = {k: net["controls"][k] for k in ("off", "tangent")}
    arms.update(
        {
            k: v["pred"]
            for k, v in (net["outputs"] | frozen["direct"]["outputs"]).items()
        }
    )
    for prefix, source in (("", cross), ("teacher_", teacher["network"])):
        arms[prefix + "interaction"] = source["outputs"]["interaction"]["pred"]
        arms[prefix + "quadratic"] = source["controls"]["quadratic"]
    arms["teacher_bilinear"] = teacher["arithmetic"]["bilinear"]["pred"]
    return {k: trial.digest(v) for k, v in frozen.items()}, {
        k: np.array(x).reshape(2, 1, 4, 2048) for k, x in arms.items()
    }


def fresh():
    lock = json.loads(trial.SEAL.read_bytes())
    assert lock["files"] == trial.hashes()
    trial.verify.publication([trial.SEAL, *trial.files()])
    doc = trial.b.fresh.read(trial.model.PATH)
    assert trial.digest(doc) == lock["models"] and doc["valid"]
    return trial.digest(lock), {
        k: np.asarray(x).reshape(2, 2, 4, 1024) for k, x in doc["predictions"].items()
    }


def evaluate(which):
    parent, arms = (old if which == 1347 else fresh)()
    groups = {"all": np.s_[:, :, :, :]}
    for i, k in enumerate(("usual", "shifted")):
        groups[k] = np.s_[i, :, :, :]
        for j in range(4):
            groups[f"{k}_{j}"] = np.s_[i, :, j, :]
    results = {}
    for candidate, refs in CASES.items():
        panels = {}
        for k, sl in groups.items():
            p = arms[candidate][sl].ravel()
            c = np.stack([arms[name][sl].ravel() for name in refs])
            panels[k] = ceilings(p, c)
        results[candidate] = {"controls": list(refs), "panels": panels}
    return {
        "run": 1397,
        "trial": which,
        "parent": parent,
        "grid": len(WEIGHTS),
        "threshold": GATE,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trial", choices=(1347, 1381), type=int)
    print(
        json.dumps(
            evaluate(parser.parse_args().trial),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
