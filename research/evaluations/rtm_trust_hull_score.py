"""R1288. Restrict shared-mixture ceilings to the observed signed outcomes."""

import argparse
import json

import numpy as np
import rtm_trust_approx_score as previous
import rtm_trust_hull as h
import torch


def report(key):
    doc = h.b.fresh.read(h.PATH)
    assert h.digest(doc) == key
    data = h.inputs()
    assert doc == h.prepare(data)
    items = data[0]
    y = previous.outcomes(items)
    assert np.isin(y, (0, 1)).all()
    matched = np.array([e["matched"] for e in items], bool)
    old = json.loads(
        (h.study.carry.root / "rtm-autoresearch-1286-approx.json").read_bytes()
    )
    assert old["source"] == h.LOCK
    out = {}
    for i, (k, sl) in enumerate((("usual", slice(4)), ("shifted", slice(4, None)))):
        results = {}
        for m, rows in doc["outputs"].items():
            results[m] = {}
            for n, r in rows.items():
                z = np.array(r["limits"])
                best = np.where(y == 0, z[0], z[1])
                vals = best[sl][matched[sl]].reshape(4, 2, 8, 64)
                limit = float(vals.mean())
                assert 0 <= limit <= r["upper"][i] + 1e-12
                assert all(
                    stat["gain"] <= limit + 1e-12
                    for stat in old["panels"][k][m][n].values()
                )
                results[m][n] = {
                    "n": vals.size,
                    "upper": limit,
                    "anyLabels": r["upper"][i],
                    "families": vals.mean(axis=(1, 2, 3)).tolist(),
                    "excluded": limit + 1e-12 < 0.0005,
                }
        out[k] = results
    exclude = {
        m: all(
            any(v[m][mode]["excluded"] for mode in ("bilinear", "quadratic"))
            for v in out.values()
        )
        for m in h.seal.MODELS
    }
    return {
        "run": 1288,
        "source": key,
        "eligible": False,
        "newTargets": 0,
        "panels": out,
        "excluded": exclude,
        "allExcluded": all(exclude.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    h.b.decoder.print_report(report(parser.parse_args().predictions))
