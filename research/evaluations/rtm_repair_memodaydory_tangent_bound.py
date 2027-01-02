"""Bound single-token suffix exits from every 5%-limited perturbation at layer 42."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_tangent_gdp as gdp
import rtm_repair_memodaydory_tangent_mlp as block
import rtm_repair_memodaydory_tangent_suffix as suffix
import torch

REG = "be962902c243f6fde7da2271dca810d105bc2f9d"
FOLDER = "rtm-dory2-tangent-920440ca6"
SOURCE = "6ced56fa242c5e4a07d5a1945c3f3c6210295a790e102ca1e466987e0147a494"
META = {
    "registration": REG,
    "prior": SOURCE,
    "radius": 0.05,
    "margin": 1e-8,
    "cut": 0.25,
    "bases": 2,
    "sides": [-1, 1],
    "supports": ["zero", "radial", "tangent"],
    "samples": 32,
    "seed": 981601,
    "scope": "stable, one-token toy only",
}


def length(x):
    return np.linalg.norm(x, axis=-1)


def normal(x):
    return x / np.maximum(length(x)[..., None], 1e-12)


def supports(c, w, t):
    """Candidate directions of supporting planes of the late-exit cone."""
    if t <= 0 or not np.isfinite(t) or length(w) <= 1e-12:
        raise ValueError("Uncertifiable threshold or linear head")
    q = normal(w)
    alpha = min(t / length(w), 1.0)
    tangent = normal(c - (c @ q)[:, None] * q)
    plane = alpha * q + np.sqrt(max(0, 1 - alpha**2)) * tangent
    u = np.stack((np.zeros_like(c), normal(c), normal(plane)))
    # Stay strictly in the unit ball despite FP64 roundoff.
    return u * (1 - 1e-12)


def certificate(h, theta):
    if (
        h.ndim != 2
        or h.shape[1] != 8
        or theta.shape != (9,)
        or not np.isfinite(theta).all()
    ):
        raise ValueError("Expected toy endpoints and 46 head")
    budget = 0.05 * length(h)
    centers, radii = block.enclose(h, budget)
    c, r = centers[:, -1], radii[:, -1]
    slopes, terms, projections, norms = [], [], [], []
    for s in (-1.0, 1.0):
        t = 0.25 - s * theta[-1]
        u = supports(c, s * theta[:-1], t)
        d = s * theta[:-1] - t * u
        p, z = zip(*(gdp.bound(c, r, row) for row in d), strict=True)
        projected, zn = np.stack(p), np.stack(z)
        if np.any(projected < 0) or np.any(zn < 0):
            raise ValueError("Invalid absolute projection bound")
        upper = (d * c).sum(axis=-1) + length(d) * r + projected
        slopes.append(u)
        terms.append(upper)
        projections.append(projected)
        norms.append(zn)
    return {
        "centers": centers,
        "radii": radii,
        "supports": np.stack(slopes),
        "bounds": np.stack(terms),
        "projection": np.stack(projections),
        "norms": np.stack(norms),
    }


def prior():
    path = io.ROOT / FOLDER / "tangent.json"
    raw = io.load(path, SOURCE)
    info = json.loads(path.read_text())
    if (
        info["arms"][0] != "plain"
        or info["arms"][6] != "inflate"
        or info["reliability"][0] != 0.9
    ):
        raise ValueError("Unexpected reference")
    return raw


def inputs(data, i):
    pick = data["a"][i, 0].flatten() != 0
    scores = data["signals"][i, 0].reshape(len(data["signals"][i, 0]), -1, 3)
    if not np.all(abs(scores[:, pick, 0]) < 0.25) or not np.all(
        scores[:, ~pick] == scores[:1, ~pick]
    ):
        raise ValueError("Unexpected intervention support")
    h = data["h"][i, 0].reshape(-1, 8)[pick]
    theta = data["heads"][i, 1]
    return pick, scores, h, theta


def capture():
    data = prior()
    traces = {}
    for i in range(2):
        pick, _, h, theta = inputs(data, i)
        row = certificate(h, theta)
        traces.update(
            {
                f"basis{i}_{k}": v
                for k, v in {**row, "rows": np.flatnonzero(pick)}.items()
            }
        )
    if any(not np.isfinite(v).all() for v in traces.values()):
        raise ArithmeticError("Expected finite numerical bounds")
    return traces


def count_work(signals):
    return int(
        np.where(
            abs(signals[:, 0]) >= 0.25, 0, np.where(abs(signals[:, 1]) >= 0.25, 4, 9)
        ).sum()
    )


def summarize(upper, signals, pick):
    if upper.shape != (2, 3, int(pick.sum())) or not np.isfinite(upper).all():
        raise ValueError("Invalid support values")
    blocked = upper.min(axis=1) < -1e-8
    forced = blocked.all(0)
    leaving = abs(signals[6, pick, 1]) < 0.25
    fixed = count_work(signals[0, ~pick])
    floor = fixed + 4 * int(pick.sum()) + 5 * int(forced.sum())
    direct = count_work(signals[6])
    if direct != fixed + 4 * pick.sum() + 5 * leaving.sum():
        raise ArithmeticError("Budget mismatch")
    return {
        "rows": int(pick.sum()),
        "blockedMinusPlus": blocked.sum(1).tolist(),
        "forced": int(forced.sum()),
        "directRemaining": int(leaving.sum()),
        "fixedWork": fixed,
        "workFloor": floor,
        "directWork": direct,
        "cannotBeat": floor >= direct,
        "blockedBySupport": (upper < -1e-8).all(axis=0).sum(1).tolist(),
    }


def verifyplanes(row, theta):
    """Independent dot products and Euclidean norms per row and support."""
    from math import fsum, hypot

    results = np.empty_like(row["bounds"])
    for i, s in enumerate((-1.0, 1.0)):
        t = 0.25 - s * theta[-1]
        for j, plane in enumerate(row["supports"][i]):
            for k, u in enumerate(plane):
                if hypot(*u) > 1 or not t > 0:
                    raise ArithmeticError("Outside the dual ball")
                d = [s * w - t * v for w, v in zip(theta[:-1], u, strict=True)]
                products = [
                    v * z for v, z in zip(d, row["centers"][k, -1], strict=True)
                ]
                results[i, j, k] = fsum(
                    [
                        *products,
                        hypot(*d) * row["radii"][k, -1],
                        row["projection"][i, j, k],
                    ]
                )
    np.testing.assert_allclose(results, row["bounds"], rtol=1e-12, atol=1e-12)
    if not np.array_equal(results < -1e-8, row["bounds"] < -1e-8):
        raise ArithmeticError("Unstable numerical margin")
    return results


@torch.no_grad()
def verify_samples(h, theta, record, i, observed):
    net, cond = suffix._fixture(True)
    centers, radii = record["centers"], record["radii"]
    signed = np.array([-1.0, 1.0])[:, None, None, None]
    d = signed * theta[:-1] - (0.25 - signed * theta[-1]) * record["supports"]
    rng = np.random.default_rng(META["seed"] + i)
    rng_vectors = rng.standard_normal((META["samples"], *h.shape))
    fraction = np.ones((len(rng_vectors), len(h)))
    fraction[1::2] = rng.random(fraction[1::2].shape)
    trial = h + 0.05 * length(h)[:, None] * fraction[..., None] * normal(rng_vectors)
    test = np.concatenate((h[None], trial))
    x = torch.from_numpy(test.reshape(-1, 1, 8))
    ratios = []
    for layer in range(43, 46):
        x = net.layer(x, layer, cond)
        states = x.numpy().reshape(test.shape)
        center = centers[:, layer - 43]
        np.testing.assert_allclose(states[0], center, rtol=1e-11, atol=1e-11)
        ratios.append(float((length(states - center) / radii[:, layer - 43]).max()))
    outcome = net.layer(x, 46, cond).numpy().reshape(test.shape)
    z = outcome - states
    projs = np.abs(np.einsum("snj,abnj->sabn", z, d))
    toler = 1e-10
    if (
        max(ratios) > 1 + toler
        or np.any(projs > record["projection"] + toler)
        or np.any(length(z)[:, None, None, :] > record["norms"] + toler)
    ):
        raise ArithmeticError("Invalid propagation bound")
    late = normal(outcome) @ theta[:-1] + theta[-1]
    np.testing.assert_allclose(late[0], observed, atol=1e-10, rtol=1e-10)
    lhs = np.maximum(length(outcome), 1e-12)[:, None, None, :] * (
        signed[..., 0] * late[:, None, None, :] - 0.25
    )
    if np.any(lhs > record["bounds"] + toler):
        raise ArithmeticError("Sign violation")
    return {"maxRadiusFraction": ratios, "samples": int(len(h) * len(test))}


def score(path, seal):
    data = io.load(path, seal)
    info = json.loads(path.read_text())
    if any(info.get(k) != v for k, v in META.items()):
        raise ValueError("Protocol drift")
    regenerated = capture()
    if data.keys() != regenerated.keys() or any(
        x.shape != data[k].shape
        or x.dtype != data[k].dtype
        or x.tobytes() != data[k].tobytes()
        for k, x in regenerated.items()
    ):
        raise ValueError("Different bounds")
    base = prior()
    report = []
    for i in range(2):
        prefix = f"basis{i}_"
        row = {k[len(prefix) :]: v for k, v in data.items() if k.startswith(prefix)}
        pick, signals, h, theta = inputs(base, i)
        if not np.array_equal(row["rows"], np.flatnonzero(pick)):
            raise ArithmeticError("Changed row order")
        bounds = verifyplanes(row, theta)
        check = verify_samples(h, theta, row, i, signals[0, pick, 1])
        summary = summarize(bounds, signals, pick)
        report.append({**summary, **check})
    return {
        "registration": REG,
        "source": SOURCE,
        "seal": seal,
        "reproduced": True,
        "bases": report,
        "both": all(b["cannotBeat"] for b in report),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("collect", "score"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--seal")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "collect" and not args.seal:
        if args.path.exists() or args.path.with_suffix(".npz").exists():
            raise FileExistsError(args.path)
        args.path.parent.mkdir(parents=True, exist_ok=True)
        io.save(args.path, META, capture())
    elif args.stage == "score" and args.seal:
        print(json.dumps(score(args.path, args.seal), sort_keys=True, allow_nan=False))
    else:
        parser.error("Seal only for scoring")
