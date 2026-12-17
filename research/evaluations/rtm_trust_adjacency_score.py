"""R1271–72. Test adjacency, cross-family transfer and order variance."""

import argparse
import json

import numpy as np
import rtm_trust_adjacency as study
import torch

prev, carry, b, seal = study.prev, study.carry, study.b, study.seal


def components(a, c, y):
    # Block order benefit vs random order is random loss minus block loss.
    mse = (c[..., 0] - y) ** 2 - (a[..., 0] - y) ** 2
    dispersion = c[..., 1] - c[..., 0] ** 2 - (a[..., 1] - a[..., 0] ** 2)
    total = prev.loss(c, y) - prev.loss(a, y)
    np.testing.assert_allclose(total, mse + dispersion, atol=1e-12, rtol=0)
    return {"mean": mse, "variance": dispersion, "total": total}


def scores(items, truth, phase, raw, templates, prior, packed, statistics, sl, counts):
    original = {
        k: (np.array([e["predictions"][k] for e in items]) - truth) ** 2
        for k in items[0]["predictions"]
    }
    add = {k: (v[sl] - truth) ** 2 for k, v in templates.items()}
    old = {k: (v[sl] - truth) ** 2 for k, v in raw.items()}
    costs = {
        n: {k: prev.loss(np.array(v)[sl], truth) for k, v in r["outputs"].items()}
        for n, r in prior["rows"].items()
    }
    w = {n: np.array(v["weights"])[sl] for n, v in prior["rows"].items()}
    for label in (
        "random_all",
        "random_same",
        "random_other",
        "block_same",
        "block_other",
    ):
        costs[label] = {k: prev.loss(v[sl], truth) for k, v in packed[label].items()}
        w[label] = np.array(statistics[label]["avg"])[sl]
    result = prev.compare_policies(items, phase, original, add, old, costs, w, counts)
    valid = np.array([e["matched"] for e in items], bool)

    def compare(d):
        z = d[valid].reshape(4, 2, 8, 64)
        return prev.score.compare(z, np.ones_like(z, bool), counts)

    assert len(result["direct"]) == 65
    for k in seal.MODELS:
        block = packed["block_all"][k][sl]
        random = packed["random_all"][k][sl]
        attrib = components(block, random, truth)
        result["rows"]["partial"]["models"][k]["attribution"] = {
            j: compare(d) for j, d in attrib.items()
        }
        for m in ("all", "same", "other"):
            name = "partial" if m == "all" else "block_" + m
            shuffled = costs["random_" + m][k]
            result["rows"][name]["models"][k]["vsShuffled"] = compare(
                shuffled - costs[name][k]
            )
        result["rows"]["block_other"]["models"][k]["vsAll"] = compare(
            costs["partial"][k] - costs["block_other"][k]
        )
    return result


def report(key):
    data = b.fresh.read(study.PATH)
    assert carry.digest(data) == key
    inputs = study.inputs()
    prior, items, raw, templates, _ = inputs
    assert data == study.prepare(*inputs)
    packed = {}
    for n, row in data["rows"].items():
        pairs = {
            k: study.predictions(row, v, study.endpoints(templates, k))
            for k, v in raw.items()
        }
        assert {k: carry.digest(v.tolist()) for k, v in pairs.items()} == row["hashes"]
        packed[n] = pairs
    original = json.loads(
        (carry.root / "rtm-autoresearch-1044-trial.json").read_bytes()
    )
    parent = json.loads((carry.root / "rtm-autoresearch-1269-carry.json").read_bytes())
    assert original["commitment"] == prev.bounds.LOCK and parent["source"] == study.LOCK
    observations = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        arc = b.fresh.read(path)
        proof = original["outcomes"][str(v)]
        assert arc["publication"] == proof["publication"] == prev.bounds.HEAD
        assert seal.sha(path) == proof["sha256"]
        observations.append(prev.parent.trial.decode(v, item, arc, prev.bounds.LOCK))
    counts = prev.score.draws()
    panels = {}
    for name, i in (("usual", 0), ("shifted", 4)):
        sl = slice(i, i + 4)
        y, phase = map(np.stack, zip(*observations[sl], strict=True))
        result = scores(
            items[sl], y, phase, raw, templates, prior, packed, data["rows"], sl, counts
        )
        ref = parent["panels"][name]
        assert {k: result["direct"][k] for k in ref["direct"]} == ref["direct"]
        for n, row in ref["rows"].items():
            for k, model in row["models"].items():
                new = result["rows"][n]["models"][k]
                assert model["brier"] == new["brier"]
                assert model["vs"] == {a: new["vs"][a] for a in model["vs"]}
        panels[name] = result
    passed = all(
        p["rows"]["block_other"]["models"][k]["pass"]
        for k in seal.MODELS
        for p in panels.values()
    )
    return {
        "runs": [1271, 1272],
        "source": key,
        "newTargets": 0,
        "eligible": False,
        "panels": panels,
        "primary": "block_other_olmo-1b",
        "pass": passed,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    b.decoder.print_report(report(parser.parse_args().predictions))
