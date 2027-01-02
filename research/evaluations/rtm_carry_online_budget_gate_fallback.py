"""R5188. Move masked policies toward odds subject to a training margin floor."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_maskfit as study
import torch

REG = "46f0365921c0f857f3d4e870c578b791d647c535"
LOCK = "9d9bb93a7c044f60d980a2cfc04ae9ac7659eaeb9953f7e14e1099bad6bab5d1"
fit, cross, basis = study.fit, study.cross, study.basis
factory = partial(study.MaskedPhaseTrust, mask=6)


def mix(x, t):
    y = (1 - t) * x
    y[..., 4] += t
    return y


def boundary(start, half, end):
    """Interpolate concave margins. Search their common feasible interval."""
    bend = 4 * (half - (start + end) / 2)
    assert torch.isfinite(bend).all() and bend.min() >= -1e-14
    low = float(start.min())
    if low <= 0:
        return 0.0

    def feasible(t):
        return bool(((1 - t) * start + t * end + t * (1 - t) * bend >= low / 2).all())

    if feasible(1):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(52):
        mid = (lo + hi) / 2
        if feasible(mid):
            lo = mid
        else:
            hi = mid
    return lo


def train(x, groups, target, lower):
    b, c = (
        torch.cat(items)
        for items in zip(*(cross.support.aggregate(g) for g in groups), strict=True)
    )

    def margins(t):
        z = mix(x, t).reshape(216, 5)
        return ((b - (c @ z[..., None]).squeeze(-1)) * z).sum((-1, -2)) - target

    start, half, end = map(margins, (0.0, 0.5, 1.0))
    assert start.shape == (48,) and abs(float(start.min()) - lower) < 1e-12
    t = boundary(start, half, end)
    got = margins(t)
    if lower > 0:
        assert float(got.min()) >= lower / 2 - 1e-14
        if t < 1:
            assert abs(float(got.min()) - lower / 2) < 1e-14
    else:
        assert t == 0
    return {
        "fraction": t,
        "start": lower,
        "min": float(got.min()),
        "half": float(half.min()),
        "margins": got.tolist(),
    }


def report(folder):
    path = basis.t.path("5186-gate-maskfit.json")
    assert basis.t.sha(path) == LOCK
    source = json.loads(path.read_text())
    meta, panels, expanded = cross.load(folder)
    keys = [f"R{v}/{k}" for v in meta["series"] for k in meta["keys"]]
    assert keys == source["keys"] and source["registration"] == study.REG
    main = np.array([k.endswith("/all") for k in keys])
    targets = [fit.witness.targets(panels[j : j + 4], meta["keys"]) for j in (0, 4, 8)]
    training = {}
    results = {}
    for a, arm in enumerate(cross.ARMS):
        prev = source["results"][arm]
        entries = prev["records"]["after"]
        records = {}
        scores = {"constrained": {}, "half": {}}
        for mode in cross.MODES:
            reads = study.masked(panels, a, mode, 6)
            records[mode] = []
            for h, r in enumerate(entries[mode]):
                tx = [j for j in range(3) if j != h]
                assert r["fit"] == [4 * j + i for j in tx for i in range(4)]
                assert r["test"] == list(range(h * 4, h * 4 + 4))
                key = r["certificate"]
                cert = source["certificates"][key]
                x = fit.witness.point(cert["point"], 24, 9)
                cuts = x.new_tensor(r["cuts"])

                def part(i, reads=reads, cuts=cuts):
                    return cross.support.cells(expanded[i], reads[i], cuts)

                if mode == "off":
                    assert (
                        key == entries["internal"][h]["certificate"]
                        and r["cuts"] == entries["internal"][h]["cuts"]
                    )
                    assert key in training
                if key not in training:
                    groups = [[part(4 * j + i) for i in range(4)] for j in tx]
                    training[key] = train(
                        x, groups, torch.cat([targets[j] for j in tx]), cert["lower"]
                    )
                t = training[key]["fraction"]
                held = [part(i) for i in r["test"]]
                raw = {}
                error = 0.0
                for label, ratio in (("constrained", t), ("half", 0.5)):
                    z = mix(x, ratio)
                    val = torch.stack([4 * fit.witness.evaluate([g], z) for g in held])
                    if mode in ("internal", "direct", "off"):
                        rt = torch.stack(
                            [
                                fit.runtime(
                                    expanded[i], a, mode, cuts, z, True, factory
                                )
                                for i in r["test"]
                            ]
                        )
                        error = max(error, float((val - rt).abs().max()))
                    raw[label] = val.tolist()
                assert error < 1e-12
                records[mode].append(
                    {"certificate": key, "fraction": t, "error": error, "scores": raw}
                )
            for name, d in scores.items():
                d[mode] = np.concatenate([e["scores"][name] for e in records[mode]])
        stats = {}
        for name, d in scores.items():
            for key in ("fixed", "odds", "internal"):
                d["original" if key == "internal" else key] = (
                    np.array(prev["after"]["means"][key])
                    .reshape(3, 24)
                    .repeat(4, axis=0)
                )
            stats[name] = cross.fit.previous.summarize(d, main)
        results[arm] = {"records": records, **stats}
    return {
        "run": 5188,
        "registration": REG,
        "source": LOCK,
        "keys": keys,
        "training": training,
        "results": results,
        "controls": source["controls"],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(report(parser.parse_args().folder), sort_keys=True, allow_nan=False)
    )
