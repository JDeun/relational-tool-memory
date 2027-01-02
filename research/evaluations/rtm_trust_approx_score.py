"""R1286. Label-free ceilings and conditional paired gains against frozen surrogates."""

import argparse
import json

import numpy as np
import rtm_trust_approx as study
import torch

seal, carry, b = study.seal, study.carry, study.b
score, loss = study.old.prev.score, study.old.prev.loss


def outcomes(items):
    ref = json.loads((carry.root / "rtm-autoresearch-1044-trial.json").read_bytes())
    bounds = study.mix.bounds
    assert ref["commitment"] == bounds.LOCK
    rows = []
    for e in items:
        v = e["version"]
        path = seal.target(v)
        arc = b.fresh.read(path)
        assert ref["outcomes"][str(v)]["sha256"] == seal.sha(path)
        assert arc["publication"] == bounds.HEAD
        rows.append(bounds.trial.decode(v, e, arc, bounds.LOCK)[0])
    return np.stack(rows)


def report(key):
    doc = b.fresh.read(study.PATH)
    assert study.digest(doc) == key
    items, x, stats = study.inputs()
    assert doc["source"] == study.mix.bounds.LOCK and doc["orders"] == study.parent.LOCK
    assert doc["train"] == seal.transfer.TRAINING
    for mode, info in study.fit().items():
        frozen = doc["fits"][mode]
        assert info["rank"] == frozen["rank"]
        np.testing.assert_allclose(info["coef"], frozen["coef"], atol=1e-8, rtol=1e-8)
    signals = study.predict(x, doc["fits"])
    d = np.asarray(doc["D"])
    valid = np.asarray([e["matched"] for e in items], bool)
    forecasts = {}
    for i, m in enumerate(seal.MODELS):
        raw, proof = seal.verify(m, b.fresh.read(seal.raw(1044, m)), seal.raw(1041, m))
        assert proof["valid"]
        actual = study.moments(x, d, raw["residual"], stats)
        for n in study.KEYS[1:]:
            assert study.digest(actual[n].tolist()) == stats[n]["hashes"][m]
        for mode, row in doc["outputs"][m].items():
            np.testing.assert_allclose(
                signals[mode][:, i], row["signal"], atol=1e-10, rtol=0
            )
            alt = study.moments(x, d, np.array(row["signal"]), stats)
            for n in study.KEYS:
                assert study.digest(alt[n].tolist()) == row["hashes"][n]
                ceiling = study.bounds(actual[n], alt[n])
                for j, sl in enumerate((slice(4), slice(4, None))):
                    assert (
                        abs(ceiling[sl][valid[sl]].mean() - row["upper"][n][j]) < 1e-12
                    )
            forecasts[m, mode] = actual, alt
    y = outcomes(items)
    counts = score.draws()
    panels = {}
    for i, (label, sl) in enumerate((("usual", slice(4)), ("shifted", slice(4, None)))):
        rows = {}
        for (m, mode), (actual, alt) in forecasts.items():
            row = doc["outputs"][m][mode]
            entries = {}
            for n in study.KEYS:
                delta = loss(alt[n][sl], y[sl]) - loss(actual[n][sl], y[sl])
                x0 = delta[valid[sl]].reshape(4, 2, 8, 64)
                stat = score.compare(x0, np.ones_like(x0, bool), counts)
                limit = row["upper"][n][i]
                assert stat["n"] == 4096 and stat["gain"] <= limit + 1e-12
                entries[n] = stat | {"upper": limit, "pass": score.better(stat)}
            rows.setdefault(m, {})[mode] = entries
        panels[label] = rows
    decisions = {
        m: all(
            stat["pass"]
            for p in panels.values()
            for row in p[m].values()
            for stat in row.values()
        )
        for m in seal.MODELS
    }
    return {
        "run": 1286,
        "eligible": False,
        "source": key,
        "newTargets": 0,
        "panels": panels,
        "criteria": decisions,
        "pass": all(decisions.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    b.decoder.print_report(report(parser.parse_args().predictions))
