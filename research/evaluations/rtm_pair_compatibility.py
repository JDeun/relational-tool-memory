"""R815. Account for prior agreement of historical experiences."""

import argparse
from pathlib import Path

import numpy as np
import rtm_pair_trust as pair

b, ROOT = pair.b, pair.ROOT


def update(z, c):
    assert c.shape == z.shape[:2] and np.all(c > 0) and np.isfinite(c).all()
    new = z.copy()
    new[..., 3] += np.log(c)[..., None]
    return new


def encode(p, z, c):
    raw = []
    for logw in (z, update(z, c)):
        _, w = pair.mix(p, logw)
        raw.append(np.stack([w * (1 - p), w * p], -1).reshape(*p.shape[:-1], 8))
    x = np.concatenate(raw, -1) / 2
    assert x.min() >= 0 and np.isfinite(x).all()
    np.testing.assert_allclose(x.sum(-1), 1, atol=1e-12, rtol=0)
    return x


def rows(sets):
    output = []
    for v in pair.VERSIONS:
        data = sets[str(v)]
        p, z, _, _ = pair.panel(data)
        mass = encode(p[:, :, :16], z[:, :, :16], np.array(data["compatibility"]))
        output.extend([[0, x, 0.5] for x in mass.reshape(-1, 16).tolist()])
    assert len(output) == 4096
    return output


def evaluate(data):
    p, z, y, novel = pair.panel(data)
    c = np.array(data["compatibility"])
    original = pair.score(data)
    changed = update(z, c)
    np.testing.assert_array_equal(changed[..., :3], z[..., :3])
    errors, w = pair.losses(p, changed, y)
    a = errors["dynamic"]
    before = original["brier"]["dynamic"]
    new = {
        "early": float(a[:, :, :8].mean()),
        "all": float(a.mean()),
        "novelEarly": float(a[novel, :, :8].mean()),
        "wrong": float(a[:, 3, :8].mean()),
    }
    old = {k: before[k] for k in new if k != "wrong"}
    old["wrong"] = before["byPair"][3]
    gain = {k: old[k] - val for k, val in new.items()}
    return {
        "brier": new,
        "gain": gain,
        "medianCompatibility": np.median(c, 0).tolist(),
        "bothWeight": w[:, :, :8, 3].mean((0, 2)).tolist(),
        "advance": gain["early"] >= 0.001 and min(gain.values()) >= 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sets = pair.read()
    b.fresh.write(args.output, {"rows": rows(sets)})
    stats = {k: evaluate(d) for k, d in sets.items()}
    b.decoder.print_report(
        {
            "run": 815,
            "sets": stats,
            "advance": all(x["advance"] for x in stats.values()),
            "inputs816": b.decoder.sha256_file(args.output),
        }
    )
