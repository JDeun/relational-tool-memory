"""R752. Learn a common prior from completed non-target traces without seeing provenance or labels."""

from pathlib import Path

import numpy as np
import rtm_trust_regions as regions
import torch

from rtm_model.revision_evidence import digest

b, trial = regions.b, regions.trial
RATES = (0.0, 0.25, 0.5, 0.75, 1.0)


def starting_trust(last, points=17):
    # With a uniform prior, each completed scope contributes one linear factor.
    # last = L1/(L1+L0), so the normalization that is independent of r cancels.
    x, w = np.polynomial.legendre.leggauss(points)
    x = (x + 1) / 2
    mass = np.broadcast_to(w / 2, (len(last), points)).copy()
    starts = []
    for p in last.T:
        starts.append((mass * x).sum(1))
        mass *= x * p[:, None] + (1 - x) * (1 - p[:, None])
        mass /= mass.sum(1, keepdims=True)
    return np.stack(starts, axis=1)


def estimate(trace, start):
    old, ignore, _, p = np.moveaxis(trace, -1, 0)
    if np.isscalar(start) and start in (0, 1):
        return old if start == 1 else ignore
    a = np.asarray(start)[..., None]
    posterior = a * p / (a * p + (1 - a) * (1 - p))
    return ignore + (old - ignore) * posterior


def observed(archive):
    out = []
    data = archive["sealed"]["data"]
    for run in b.RETRIEVAL:
        trial.select_fixture(run)
        for scope in data["groups"][str(run)]:
            meta = scope["meta"]
            packets = archive["outcomes"][meta["name"]]
            out.append(
                [
                    trial.verified_outcome(meta, row, packet, archive["seal"], scope["split"])
                    for row, packet in zip(scope["rows"], packets, strict=True)
                ]
            )
    return np.asarray(out)


def study(archive, records):
    rows = np.asarray(records)
    assert rows.shape == (32, 2, 64, 4)
    np.testing.assert_allclose(estimate(rows, 0.5), rows[..., 2], atol=1e-10, rtol=0)
    rng = np.random.default_rng(75201)
    order = np.stack([rng.permutation(32) for _ in range(512)])
    uniforms = rng.random(order.shape)
    labels = observed(archive)[order]
    results = []
    for r in RATES:
        swapped = (uniforms >= r).astype(int)
        panel = rows[order, swapped]
        final = panel[:, :, -1, 3]
        starts = starting_trust(final)
        np.testing.assert_allclose(starts, starting_trust(final, 34), atol=1e-12, rtol=0)
        estimates = {"half": 0.5, "high": 0.9, "known": r, "adaptive": starts}
        loss = {k: float(np.mean((estimate(panel, v) - labels) ** 2)) for k, v in estimates.items()}
        gain = loss["half"] - loss["adaptive"]
        results.append(
            {
                "probabilityOriginal": r,
                "fractionOriginal": float(1 - swapped.mean()),
                "brier": loss,
                "meanLastEight": float(starts[:, -8:].mean()),
                "gain": gain,
                "pass": gain >= (0.001 if r in (0.0, 1.0) else -0.0005),
            }
        )
    return {
        "run": 752,
        "seal": archive["seal"],
        "scopes": 32,
        "cases": 2048,
        "rearrangements": 512,
        "results": results,
        "advance": all(row["pass"] for row in results),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    archive = b.fresh.read(Path("research/results/rtm-autoresearch-747-budget-evidence.json.gz"))
    assert digest(archive["sealed"]) == archive["seal"]
    data = archive["sealed"]["data"]
    records = regions.paths(data)
    assert regions.seal(data, records) == regions.json.loads(regions.commitment.read_bytes())
    b.decoder.print_report(study(archive, records))
