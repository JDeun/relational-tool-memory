"""R1188–89. Continuous robustness of fixed audit choices to damage frequency."""

import argparse
import json

import numpy as np
import rtm_link_rates as study
import rtm_link_window_score as prev
import torch

test = study.test
poly = np.polynomial.polynomial


def roots(c):
    return [
        float(z.real)
        for z in poly.polyroots(c)
        if abs(z.imag) < 1e-8 and 0 <= z.real <= 1
    ]


def limits(c):
    r = np.array([0.0, 1.0, *roots(poly.polyder(c))])
    v = poly.polyval(r, c)
    return {
        "min": float(v.min()),
        "max": float(v.max()),
        "minRate": float(r[v.argmin()]),
        "maxRate": float(r[v.argmax()]),
        "crossings": roots(c),
    }


def wins(matrix):
    z = matrix.copy()
    z[:, 0] -= 1e-12
    cuts = np.unique(
        [0.0, 1.0, *(r for c in z for r in roots(c) + roots(poly.polyder(c)))]
    )
    interior = (cuts[1:] + cuts[:-1]) / 2
    grid = np.concatenate([cuts[1:], interior])
    vals = poly.polyval(grid, z.T)
    # Treat numerical residuals at a root as ties.
    tol = 32 * np.finfo(float).eps * np.sum(abs(z), axis=1)
    counts = (vals > tol[:, None]).sum(0)
    return {
        "min": int(counts.min()),
        "max": int(counts.max()),
        "minRate": float(grid[counts.argmin()]),
        "regions": len(interior),
    }


def collect(m, key):
    doc = test.b.fresh.read(study.path(m))
    assert test.digest(doc) == key and doc["model"] == m
    rows = list(study.stream(m))
    assert [v[0] for v in rows] == doc["blocks"]
    return rows


def run(base, y, m=None, extra=None):
    prior = json.loads(
        (
            test.root
            / (
                f"rtm-autoresearch-1187-{m}.json"
                if m
                else "rtm-autoresearch-1186-direct.json"
            )
        ).read_bytes()
    )
    results = {"pairs": [], "mixed": []}
    for i, (meta, coeffs) in enumerate(base):
        if m:
            b, more = extra[i]
            assert meta["seed"] == b["seed"] and meta["ids"] == b["ids"]
            coeffs = coeffs | more
        ids = np.array(meta["ids"])
        t = np.moveaxis(y[ids], 2, 0)[:, None, :, :]
        dp = {
            n: (2 * t * c[:, :, 0] - c[:, :, 1]).mean((0, 2, 3))
            for n, c in coeffs.items()
        }
        results["pairs" if ids.max() < 128 else "mixed"].append(dp)
    out = {}
    for panel, blocks in results.items():
        assert len(blocks) == 32
        summary = {}
        for name in blocks[0]:
            rows = np.stack([b[name] for b in blocks])
            full = rows[:, 0]
            coef = rows[:, 1:]
            old = np.array(prior[panel]["methods"][name]["byOrder"])
            np.testing.assert_allclose(
                full / 2, old[:, 0] - old[:, 1], rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                poly.polyval(0.5, coef.T) / 2, old[:, 0] - old[:, 3], rtol=0, atol=1e-12
            )
            avg = coef.mean(0)
            assert full.mean() > 0
            gain = coef.copy()
            gain[:, 0] -= 0.25 * full
            summary[name] = {
                "polynomial": avg.tolist(),
                "perOrder": rows.tolist(),
                "retained": limits(avg / full.mean()),
                "vsRandom": limits(gain.mean(0)),
                "wins": wins(gain),
                "absolute": limits(np.r_[0.0, avg]),
            }
        key = (m or "codebook") + "_value"
        main = summary[key]
        refs = ["no_bit"] + (["off_value", "codebook_value"] if m else [])
        delta = {
            n: limits(np.asarray(main["polynomial"]) - summary[n]["polynomial"])
            for n in refs
        }
        ok = (
            main["retained"]["min"] >= 0.5
            and main["wins"]["min"] >= 24
            and min(x["min"] for x in delta.values()) > 0
        )
        out[panel] = {
            "primary": key,
            "robust": ok,
            "contrasts": delta,
            "methods": summary,
        }
    return {
        "run": 1189 if m else 1188,
        "model": m,
        "newTargets": 0,
        "robust": all(v["robust"] for v in out.values()),
        **out,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--direct", required=True)
    parser.add_argument("--model", choices=test.prior.MODELS)
    parser.add_argument("--digest")
    args = parser.parse_args()
    assert bool(args.model) == bool(args.digest)
    base = collect(None, args.direct)
    extra = collect(args.model, args.digest) if args.model else None
    doc = run(base, prev.labels(), args.model, extra)
    test.b.decoder.print_report(doc | {"direct": args.direct, "choices": args.digest})
