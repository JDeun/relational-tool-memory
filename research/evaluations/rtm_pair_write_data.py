"""R840. Fixed stratified assignment for learned internal writes."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_update as update
import torch

study, b, ROOT = update.study, update.b, update.ROOT


def datasets():
    for v, x, y, novel in study.veto.panels():
        family, data = study.check.sources(v)
        yield int(v), x[:, :, :8], y[:, :8], novel, study.check.receipts(family, data), study.digest(data)
    arc = update.read(825)
    s = arc["sealed"]
    with study.probe.fresh_domains():
        weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
        raw = study.probe.pilot.build(weights, s["data"]["groups"])[0, :, :, :8]
        y = study.run.outcomes(arc)
    flags = study.check.receipts(study.probe, s)
    np.testing.assert_array_equal(flags, s["flags"])
    yield 825, raw, y[:, :8], np.asarray(s["data"]["novel"], bool), flags, arc["seal"]
    path = ROOT / "rtm-autoresearch-837-streams.json.gz"
    assert b.decoder.sha256_file(path) == json.loads((ROOT / "rtm-autoresearch-837-delay.json").read_bytes())["sha256"]
    sets = b.fresh.read(path)
    for v in update.TEST:
        d = sets[str(v)]
        arc = update.read(v)
        assert d["seal"] == arc["seal"]
        with update.second.audit.rep.activate(v):
            y = study.run.outcomes(arc)
        np.testing.assert_array_equal(y[:, :8], d["y"])
        np.testing.assert_array_equal(d["flags"], arc["sealed"]["flags"])
        yield v, np.array(d["x"]), y[:, :8], np.array(d["novel"], bool), np.array(d["flags"], bool), d["seal"]


def prepare():
    result = []
    g = np.arange(32)
    for i, (v, x, y, novel, flags, seal) in enumerate(datasets()):
        h = (g + i) % 4
        a = (g // 4 + i) % 2
        subset = x[g, h]
        origin = flags[g, h]
        features = update.encode(subset, origin[:, None, :])[g, :, a, 1, :]
        assert features.shape == (32, 8, 16)
        pred = np.stack([update.second.conditional(subset[:, j], origin)[0][g, a] for j in range(8)], 1)
        np.testing.assert_allclose(2 * features[..., 9::2].sum(-1), pred, rtol=0, atol=1e-12)
        assert all((h == k).sum() == 8 for k in range(4))
        result.append({"version": v, "seal": seal, "x": features.tolist(), "y": y.tolist(), "novel": novel.tolist()})
    assert tuple(d["version"] for d in result) == update.TRAIN + update.TEST
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = prepare()
    b.fresh.write(args.output, {"sets": rows})
    print(study.digest(rows))
