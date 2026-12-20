"""R5790/91. Three conditional internal readouts with no access to future test evidence."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_rounding_backbone as net
import torch
from rtm_regex_backbone_verify import verify

REG = "ca6d7fa509361910152cd8b4b0956c09e4e45f80"
INPUT = "a434062dce986f64a459e1fe4c75636b72cc396485328db327a816e15a5ae0fb"
RUN = {"qwen": 5790, "gemma": 5791}
ARMS = (*net.ARMS, "silent", "prefix", "joint", "known49", "hmm")
RULES = ("skip", "always", "selective", "ignoreBudgetChange")
WEIGHTS = ("estimated", "equal")
HORIZON = 16
FEE = 0.02


def read(path):
    if net.digest(path) != INPUT:
        raise ValueError("Unregistered input archive")
    n = net.NROWS
    dims = {
        "states": (3, n, 16),
        "base": (3, n, 3),
        "labels": (net.NTRAIN, 2),
        "controls": (3, 4, n, 3),
        "c2": (2, 3),
        "c3": (2, 3),
    }
    with np.load(path, allow_pickle=False) as v:
        allowed = {
            "run",
            "registration",
            "source",
            "seeds",
            "tool",
            "policy",
            "sizes",
            "times",
            "x",
            "reports",
            "expected",
            "query",
            "questions",
            *dims,
        }
        if set(v.files) != allowed or v["registration"] != REG or int(v["run"]) != 5789:
            raise ValueError("Unexpected metadata")
        a = {k: v[k] for k in dims}
    for k, shape in dims.items():
        x = a[k]
        dtype = np.uint8 if k == "labels" else np.float64
        if x.shape != shape or x.dtype != dtype or not np.isfinite(x).all():
            raise ValueError("Invalid " + k)
    if (
        not np.isin(a["labels"], (0, 1)).all()
        or not ((a["base"] > 0) & (a["base"] < 1)).all()
    ):
        raise ValueError("Expected binary training labels and interior priors")
    np.testing.assert_allclose(a["controls"][:, 0], a["base"], rtol=0, atol=1e-12)
    return a


def fit_one(features, base, labels):
    # Each condition sees only its own development rows for standardization and fitting.
    n = len(labels)
    if len(features) != len(base) or n > len(features):
        raise ValueError("Unexpected split")
    fits = []
    p = []
    for j in range(3):
        keep = np.zeros(len(base), bool)
        keep[:n] = True if j == 0 else labels[:, 0] == j - 1
        use = np.flatnonzero(keep)
        order = np.concatenate((use, np.flatnonzero(~keep)))
        x = base[order, j]
        logits = np.log(x) - np.log1p(-x)
        y = labels[use, int(j > 0)].astype(float)
        if len(np.unique(y)) < 2:
            raise ValueError("Missing conditional label")
        # R5774's solver also reports single-head decisions, unused here.
        result = net.correct(features[order], logits, y, np.zeros((2, 3)))
        values = np.column_stack([result["probabilities"], result["silent"]])
        p.append(values[np.argsort(order)])
        fits.append(result)
    keys = ("coef", "trainCenter", "trainScale", "lossTrace")
    return {
        "probabilities": np.stack(p, axis=-1),
        **{k: np.stack([f[k] for f in fits]) for k in keys},
    }


def decide(values, c2, c3, horizon=HORIZON):
    """Return check, first[0,1], later[0,1], preserving both possible reports."""

    def select(p, cost):
        r = cost[0] * p[..., None] + cost[1] * (1 - p[..., None])
        return r.min(-1), r.argmin(-1)

    w, p0, p1 = np.moveaxis(values, -1, 0)
    w = np.stack([w, np.full_like(w, 0.5)], axis=-2)
    combined = (1 - w) * p0[..., None, :] + w * p1[..., None, :]
    skip, ignore = select(combined, c3)
    partial, first = select(values[..., 1:], c2)
    full, later = select(values[..., 1:], c3)

    def conditional(r):
        return (1 - w) * r[..., None, :, 0] + w * r[..., None, :, 1]

    gain = horizon * (skip - conditional(full))
    opportunity = conditional(partial - full)
    if np.min(opportunity) < -1e-12:
        raise ArithmeticError("Unexpected budget gain")
    use = np.stack(
        [
            np.zeros_like(w, bool),
            np.ones_like(w, bool),
            gain - opportunity > FEE + 1e-12,
            gain > FEE + 1e-12,
        ],
        axis=-2,
    )

    def branch(policy):
        return np.where(
            use[..., None], policy[..., None, None, :, :], ignore[..., None, :, None]
        )

    return np.concatenate(
        [use[..., None], branch(first), branch(later)], axis=-1
    ).astype(np.uint8)


def decisions(inputs, probabilities):
    values = np.concatenate(
        [probabilities.transpose(0, 2, 1, 3), inputs["controls"]], axis=1
    )
    trials = []
    for x in np.split(values[:, :, net.NTRAIN :], 3, axis=2):
        trials.append(decide(x, inputs["c2"], inputs["c3"]))
    np.testing.assert_array_equal(trials[0], trials[2])
    return np.stack(trials, axis=4)


def run(name, model, data, out):
    from rtm_carry_online_budget_confirmation_source_live import Live

    inputs = read(data)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"rtm-autoresearch-{RUN[name]}-regex-{name}.json"
    raw = dest.with_suffix(".npz")
    if dest.exists() or raw.exists():
        raise FileExistsError("Existing predictions")
    reader = Live(name, model, out)
    rows = []
    times = []
    for i, states in enumerate(inputs["states"]):
        start = perf_counter()
        z = net.writes(states)
        features = net.extract(reader, z)
        middle = perf_counter()
        row = fit_one(features, inputs["base"][i], inputs["labels"])
        rows.append({"features": features, **row})
        times.append([middle - start, perf_counter() - middle])
        print(name, i, "features / fit seconds", times[-1], flush=True)
    results = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    results["rms"] = np.array([reader.rms[k] for k in net.KINDS])
    results["decisions"] = decisions(inputs, results["probabilities"])
    audit = reader.finish(
        torch.from_numpy(z[[0, 8191, 8192, 8704, 9216, 9728, 10240, 12288]])
    )
    check = verify(inputs, results)
    if audit["hiddenBlockRows"] != 9 * net.NROWS:
        raise ValueError("Unexpected budget")
    common = {
        "run": RUN[name],
        "registration": REG,
        "inputs": INPUT,
        "name": name,
        "arms": ARMS,
        "rules": RULES,
        "weights": WEIGHTS,
        "horizon": HORIZON,
        "fee": FEE,
    }
    with raw.open("xb") as f:
        np.savez_compressed(f, **common, **results)
    with np.load(raw, allow_pickle=False) as f:
        for k, v in results.items():
            np.testing.assert_array_equal(f[k], v)
    doc = {
        **common,
        "live": audit,
        "verify": check,
        "times": times,
        "raw": net.digest(raw),
        "axes": "decisions=seed,arm,weight,rule,version,history,[check,first if 0,first if 1,later if 0,later if 1]; probabilities=seed,row,first 7 arms,[match,changed followup,retained followup]; coef=seed,conditional,first 6 arms,parameter",
    }
    with dest.open("x") as f:
        f.write(
            json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":"))
            + "\n"
        )
    print(net.digest(dest), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=RUN)
    for key in ("model", "data", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
