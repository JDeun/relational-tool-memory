"""A-only ordered fits, signed physical prefix verification, and proxy screening."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_corroborate import SEAL, row_order
from rtm_repair_memodaydory_site_fit import _unit
from rtm_repair_memodaydory_slope_prepare import design, targets
from rtm_repair_memodaydory_sprout_collect import ARMS, REG, expected
from rtm_repair_memodaydory_sprout_cost import summarize
from rtm_repair_memodaydory_sprout_fit import fit, move

PRIOR = "d138f07c3f4de4833d0012fd3fd1def4e1975b752e6f11aff3292a352827eb10"
TOL = 0.0002


def _exact(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _ordered(x, rows):
    return x.reshape(64, *x.shape[2:])[rows]


def _screen(a, b):
    err = np.abs(a.astype(float) - b.astype(float)) / (1 + np.abs(b.astype(float)))
    return float(err.max())


def _raw(folder, seal, parent):
    name = expected(parent)
    path = folder / (name["stage"] + ".json")
    data = io.load(path, seal)
    meta = json.loads(path.read_text())
    version = meta.pop("torch")
    if not version or meta != {**name, "raw": io.sha(path.with_suffix(".npz"))}:
        raise ValueError("Unexpected stage")
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Nonfinite sample")
    specs = {"lengths": ("int64", (8, 8)), "briefLengths": ("int64", (8, 8))}
    if parent is None:
        specs.update(
            {k: ("float32", (8, 8, 3072)) for k in ("h0", "h1", "pair0", "pair1")}
        )
        specs.update({k: ("float64", (8, 8, 3072)) for k in ("record", "question")})
        specs.update(preHash=("uint8", (8, 32)), norm=("float64", (8, 8)))
    else:
        specs.update(
            {k: ("uint8", (8, 5, 32)) for k in ("preHash", "deltaHash", "movedHash")}
        )
        specs.update({k: ("float32", (8, 5, 8, 3072)) for k in ("h0", "h1")})
    if set(data) != set(specs) or any(
        data[k].shape != s or data[k].dtype != np.dtype(t)
        for k, (t, s) in specs.items()
    ):
        raise ValueError("Unexpected recording")
    return data, version


def derive(raw, ref, layout, y):
    rows = row_order(layout)
    if any(not _exact(raw[k], ref[k][:8]) for k in ("lengths", "briefLengths")):
        raise ValueError("Changed token schedule")
    if (raw["norm"] <= 0).any():
        raise ValueError("Invalid endpoint length")
    h = ref["states"][:8]
    train = fit(
        *[_ordered(x, rows) for x in (raw["record"], raw["question"], h[:, 1])],
        y.ravel()[rows],
    )
    norm = _ordered(raw["norm"], rows)
    proposal = move(
        train["level"], train["relation"], train["weight"], train["scales"], norm
    )
    order = np.empty_like(raw["h1"])
    order.reshape(64, -1)[rows] = proposal["delta"].astype(np.float32)
    pair_late = read(_ordered(raw["pair1"], rows), train["weight"])
    err = [_screen(raw[f"pair{i}"], h[:, i]) for i in (0, 1)]
    same = [_exact(raw[f"h{i}"], h[:, i]) for i in (0, 1)]
    n = np.linalg.norm(proposal["delta"], axis=2)
    ratio = n / np.minimum(norm, norm[:, np.arange(8) ^ 1])
    mismatch = int(((pair_late > 0) != (train["late"] > 0)).sum())
    features = int(raw["briefLengths"].sum())
    padded = int(raw["briefLengths"].max(axis=1).sum()) * 8
    checks = {
        "fullMatches": same,
        "pairScaledErrors": err,
        "pairSignMismatches": mismatch,
        "tokens": features,
        "padded": padded,
        "maxRatio": float(ratio.max()),
        "passed": bool(
            all(same)
            and max(err) <= TOL
            and mismatch == 0
            and ratio.max() <= 0.05
            and (features, padded) == (3418, 3848)
        ),
    }
    return {**train, **proposal, "rows": rows, "physical": order}, checks


def read(x, weights):
    return np.einsum("ijd,id->ij", _unit(x.astype(float)), weights)


def inputs(folder, seal):
    raw, version = _raw(folder, seal, None)
    ref = io.load(folder.parent / "rtm-dory2-sites-0e6fc0483" / "sites.json", SEAL)
    layout = design(984101)[1]
    y = targets(984101)[0].reshape(8, 8)
    data, checks = derive(raw, ref, layout, y)
    return raw, version, ref, layout, y, data, checks


def train(folder, seal):
    _, _, _, _, _, data, _ = inputs(folder, seal)
    path = folder / "delta.npz"
    if path.exists():
        raise FileExistsError(path)
    with path.open("xb") as stream:
        np.savez_compressed(stream, delta=data["physical"])
    io.save(
        folder / "fit.json",
        {"registration": REG, "features": seal, "export": io.sha(path)},
        data,
    )


def inspect(folder, seal, fitted):
    data = inputs(folder, seal)
    path = folder / "fit.json"
    archive = io.load(path, fitted)
    params = folder / "delta.npz"
    meta = {
        "registration": REG,
        "features": seal,
        "export": io.sha(params),
        "raw": io.sha(path.with_suffix(".npz")),
    }
    if (
        json.loads(path.read_text()) != meta
        or set(archive) != set(data[5])
        or any(not _exact(archive[k], v) for k, v in data[5].items())
    ):
        raise ValueError("Training reproduction failed")
    with np.load(params, allow_pickle=False) as f:
        if f.files != ["delta"] or not _exact(f["delta"], archive["physical"]):
            raise ValueError("Physical deployment order changed")
    receipt = {"features": seal, "fit": fitted, "delta": meta["export"], **data[6]}
    return receipt, data


def _hash(x):
    return hashlib.sha256(x.tobytes()).digest()


def parity(first, later, delta):
    zeros = np.zeros_like(delta)
    checks = {}
    for k in ("lengths", "briefLengths"):
        checks[k] = _exact(first[k], later[k])
    for i, d in enumerate((zeros, delta, -delta, zeros, delta)):
        checks[ARMS[i] + "Pre"] = _exact(later["preHash"][:, i], first["preHash"])
        checks[ARMS[i] + "Delta"] = all(
            _hash(d[b]) == later["deltaHash"][b, i].tobytes() for b in range(8)
        )
    checks["unmodified"] = _exact(later["movedHash"][:, 0], first["preHash"])
    for j in (0, 1):
        checks[f"base{j}"] = _exact(first[f"pair{j}"], later[f"h{j}"][:, 0])
    for i, j in ((0, 3), (1, 4)):
        for k in ("movedHash", "h0", "h1"):
            checks[ARMS[j] + k] = _exact(later[k][:, i], later[k][:, j])
    changed = {}
    for k in ("h0", "h1"):
        changed[k] = int((later[k][:, 1] != later[k][:, 0]).any(axis=-1).sum())
    return {"checks": checks, "changedRows": changed, "passed": all(checks.values())}


def score(folder, seal, fitted, response):
    receipt, context = inspect(folder, seal, fitted)
    if (
        receipt != json.loads((folder / "ready.json").read_text())
        or not receipt["passed"]
    ):
        raise ValueError("Verify the first two stages before scoring")
    raw, version, ref, layout, y, data, _ = context
    z, new_version = _raw(folder, response, receipt["delta"])
    if new_version != version:
        raise ValueError("Runtime mismatch")
    check = parity(raw, z, data["physical"])
    p = folder.parent / "rtm-dory2-field-pass-60b025b4a" / "scores.json"
    if io.sha(p) != PRIOR:
        raise ValueError("Previous scores changed")
    past = {}
    for name, t in json.loads(p.read_text())["plans"].items():
        m = t["metrics"]
        for key in m["direct"]:
            past[name + "-" + key] = m["scores"][key]
    if len(past) != 18:
        raise ValueError("Missing older control")
    rows = data["rows"]
    late = {
        k: read(_ordered(z["h1"][:, i], rows), data["weight"])
        for i, k in enumerate(ARMS[:3])
    }
    shifted = z["h1"][:, 0].astype(float) + data["physical"].astype(float)
    late["virtual"] = read(_ordered(shifted, rows), data["weight"])
    early = {k: (data["joint"], value) for k, value in late.items()}
    metrics = summarize(
        early, _ordered(ref["margin"][:8], rows), y.ravel()[rows], past, layout
    )
    actual = late["write"]
    impact = {
        k: {
            "signChanges": int(((actual > 0) != (a > 0)).sum()),
            "maxGap": float(abs(actual - a).max()),
        }
        for k, a in late.items()
    }
    return {
        "response": response,
        "ready": receipt,
        "trainingOnly": True,
        "replay": "archived",
        "parity": check,
        "metrics": metrics,
        "impact": impact,
        "advance": check["passed"] and metrics["passed"],
    }


if __name__ == "__main__":
    mode, folder, *seals = sys.argv[1:]
    folder = Path(folder)
    if mode == "fit":
        train(folder, *seals)
    else:
        if mode == "ready":
            result = inspect(folder, *seals)[0]
        elif mode == "score":
            result = score(folder, *seals)
        else:
            raise ValueError("Unknown stage")
        print(json.dumps(result, sort_keys=True, allow_nan=False))
