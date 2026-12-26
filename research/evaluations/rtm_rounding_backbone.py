"""R5775/76. Evaluate locked experience/relation writes in two frozen language models."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

REG = "4212ec482ae36fe2fee08fcb0270d8e29fa0f539"
INPUT = "6cef61b6991ce8094cf0e58f6a24407fc669208e8ba256fbf2470055a6bec6a5"
RUN = {"qwen": 5775, "gemma": 5776}
KINDS = ("hidden", "preMLP", "coefficients", "write")
ARMS = (*KINDS, "product", "logit")
NTRAIN = 8192
NTEST = 2048
NROWS = NTRAIN + 3 * NTEST


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    if digest(path) != INPUT:
        raise ValueError("Unregistered inputs")
    dims = {
        "states": (3, NROWS, 16),
        "logits": (3, NROWS, 3),
        "y": (NTRAIN,),
        "costs": (2, 3),
    }
    with np.load(path, allow_pickle=False) as a:
        keys = {
            "run",
            "registration",
            "previous",
            "seeds",
            "sizes",
            "x",
            "direct",
            *dims,
        }
        if (
            set(a.files) != keys
            or a["registration"].item() != REG
            or int(a["run"]) != 5774
        ):
            raise ValueError("Unexpected field or registration")
        result = {k: a[k] for k in dims}
    for k, shape in dims.items():
        x = result[k]
        if x.shape != shape or x.dtype != np.float64 or not np.isfinite(x).all():
            raise ValueError("Invalid " + k)
    if not np.isin(result["y"], (0, 1)).all():
        raise ValueError("Invalid development label")
    return result


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def fit(matrix, base, y):
    design = np.column_stack([np.ones(len(y)), matrix])
    penalty = np.full(17, 0.001)
    penalty[0] = 0
    beta = np.zeros(17)

    def loss(v):
        score = base + design @ v
        return (np.logaddexp(0.0, score) - y * score).mean() + 0.5 * (
            penalty * v**2
        ).sum()

    history = [loss(beta)]
    for _ in range(12):
        p = sigmoid(base + design @ beta)
        g = design.T @ (p - y) / len(y) + penalty * beta
        h = design.T @ ((p * (1 - p))[:, None] * design) / len(y) + np.diag(penalty)
        direction = np.linalg.solve(h, g)
        for j in range(21):
            proposed = beta - (2.0**-j) * direction
            value = loss(proposed)
            if value <= history[-1]:
                beta = proposed
                break
        history.append(loss(beta))
    if not np.isfinite(history).all():
        raise ArithmeticError("Nonfinite fit")
    return beta, history


def decide(p, costs):
    return (p[..., None] * costs[0] + (1 - p[..., None]) * costs[1]).argmin(-1)


def correct(features, base, y, costs):
    n = len(y)
    logit_feature = np.zeros((len(base), 1, 16))
    logit_feature[:, 0, 0] = base
    all_features = np.concatenate([features, logit_feature], axis=1)
    center = all_features[:n].mean(axis=0)
    scale = all_features[:n].std(axis=0).clip(min=1e-12)
    z = (all_features - center) / scale
    fitted = [fit(z[:n, i], base[:n], y) for i in range(len(ARMS))]
    coef, trace = map(np.stack, zip(*fitted, strict=True))
    calibrated = base[:, None] + coef[:, 0] + (z * coef[:, 1:]).sum(-1)
    p = sigmoid(calibrated)
    # With one memory channel silenced the mixed difference is identically zero.
    silent = sigmoid(base + coef[0, 0] - (center[0] / scale[0]) @ coef[0, 1:])
    return {
        "trainCenter": center,
        "trainScale": scale,
        "coef": coef,
        "lossTrace": trace,
        "calibratedLogits": calibrated,
        "probabilities": p,
        "choices": decide(p, costs),
        "silent": silent,
        "silentChoices": decide(silent, costs),
    }


def writes(states):
    return 0.15 * np.tanh(np.stack(np.split(states, 2, axis=-1), axis=-1))


@torch.no_grad()
def extract(reader, z):
    both = torch.from_numpy(z)
    values = [
        torch.cat([reader.features(block, kind) for block in both.split(128)]).numpy()
        for kind in KINDS
    ]
    prod = z[:, :, 0] * z[:, :, 1]
    return np.stack([*values, np.column_stack([prod, prod**2])], axis=1)


def run(name, model, data, out):
    from rtm_carry_online_budget_confirmation_source_live import Live
    from rtm_rounding_backbone_verify import verify

    inputs = read(data)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"rtm-autoresearch-{RUN[name]}-rounding-{name}.json"
    raw = dest.with_suffix(".npz")
    if dest.exists() or raw.exists():
        raise FileExistsError("Existing prediction archive")
    reader = Live(name, model, out)
    results = []
    times = []
    for i, states in enumerate(inputs["states"]):
        start = perf_counter()
        z = writes(states)
        features = extract(reader, z)
        mid = perf_counter()
        row = correct(features, inputs["logits"][i, :, 0], inputs["y"], inputs["costs"])
        results.append({**row, "features": features})
        times.append((mid - start, perf_counter() - mid))
        print(name, i, "features / fit seconds", times[-1], flush=True)
    a = {k: np.stack([row[k] for row in results]) for k in results[0]}
    a["rms"] = np.array([reader.rms[k] for k in KINDS])
    audit = reader.finish(
        torch.from_numpy(z[[0, 8191, 8192, 8704, 9216, 9728, 10240, 12288]])
    )
    check = verify(inputs, a)
    if audit["hiddenBlockRows"] != 3 * 3 * NROWS:
        raise ValueError("Wrong compute budget")
    common = {
        "run": RUN[name],
        "registration": REG,
        "inputs": INPUT,
        "name": name,
        "arms": ARMS,
    }
    with raw.open("xb") as f:
        np.savez_compressed(f, **common, **a)
    with np.load(raw, allow_pickle=False) as f:
        for k, v in a.items():
            np.testing.assert_array_equal(f[k], v)
    doc = {
        **common,
        "live": audit,
        "verify": check,
        "times": times,
        "raw": digest(raw),
        "axes": "features=seed,row,first five arms,coordinate; probabilities / choices=seed,row,arm; silent=calibrated with zero interaction; times=seed,[feature seconds,fit seconds]",
    }
    with dest.open("x") as f:
        f.write(
            json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        )
    print(digest(dest), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=RUN)
    for argument in ("model", "data", "out"):
        parser.add_argument(argument, type=Path)
    run(**vars(parser.parse_args()))
