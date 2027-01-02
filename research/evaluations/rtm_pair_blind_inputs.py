"""R886–889. Prepare fixed interventions, noisy observations and frozen weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_blind as blind
import rtm_pair_periods as periods
import torch

signed, b, ROOT = periods.signed, periods.b, periods.ROOT
VERSIONS = tuple(blind.COHORTS)
MODELS = (*signed.trial.MODELS, "gemma-e2b")
SEED = 88601


def frozen():
    source = b.fresh.read(ROOT / "rtm-autoresearch-877-inputs.json.gz")
    assert signed.digest(source) == "cbee5f812dc53816693def1c207be64ddb9a552419d69143125d9b1178119380"
    result = {}
    for m in MODELS:
        v, tag = (885, "gemma") if m == "gemma-e2b" else (877, "periods")
        report = json.loads((ROOT / f"rtm-autoresearch-{v}-{tag}.json").read_bytes())
        path = ROOT / f"rtm-autoresearch-{v}-{m}.json.gz"
        assert b.decoder.sha256_file(path) == report["models"][m]["sha256"]
        r = b.fresh.read(path)
        assert r["model"] == m and r["inputs"] == signed.digest(source) == report["inputDigest"]
        bridge = r["bridgeConfig"] if v == 885 else source["bridges"][m]
        result[m] = bridge | {"matrix": r["matrix"]}
    return result


def collect_inputs(weights, v, data, rng, verify=False):
    with blind.active(v):
        if verify:
            replay = signed.study.study.collect(weights, data["groups"])
            assert replay["attempts"] == data["attempts"] and replay["novel"] == data["novel"]
            np.testing.assert_allclose(replay["traces"], data["traces"], rtol=0, atol=1e-10)
        raw = blind.rep.base.pilot.build(weights, data["groups"])[0, :, :, :8]
        flags = signed.study.check.receipts(signed.study.probe, {"data": data})
    g = np.arange(32)
    i = v - 886 + 4
    h, a = (g + i) % 4, (g // 4 + i) % 2
    z = signed.trial.update.encode(raw[g, h], flags[g, h, None, :])[g, :, a, 1]
    truth = flags[g, h, a]
    assert truth.sum() == 16
    mass = periods.marginal(z[..., :8], 0)
    off, on = np.moveaxis(mass[..., 1] / mass.sum(-1), -1, 0)
    prior = mass[..., 1].sum(-1)
    use = np.where(truth[:, None], on, off)
    np.testing.assert_allclose(2 * z[..., 9::2].sum(-1), use, rtol=0, atol=1e-12)
    histories = []
    rows = []
    for m, t in zip(mass, truth, strict=True):
        obs, latent = periods.sample(rng, t)
        x = periods.states(m, *obs)
        np.testing.assert_allclose(
            2 * x.reshape(8, 2, 4, 2)[..., 1].sum(-1), periods.reference(m, *obs), rtol=0, atol=1e-12
        )
        histories.append({"observed": obs, "simulation": latent})
        rows.append(x.tolist())
    return {"version": v, "x": rows}, {
        "truth": truth.tolist(),
        "histories": histories,
        "prior": prior.tolist(),
        "drop": off.tolist(),
        "use": on.tolist(),
        "checked": use.tolist(),
    }


def historical():
    ids = signed.pair.audit.historical()
    for v in signed.trial.update.TEST:
        old = signed.trial.update.read(v)
        ids.update(r["receipt"]["attempt"] for rows in old["outcomes"].values() for r in rows)
    assert len(ids) == 28928
    _, key = signed.published()
    for v in signed.trial.COHORTS:
        arc = b.fresh.read(signed.outcome_path(v))
        assert arc["seal"] == key and arc["run"] == v
        ids.update(r["receipt"]["attempt"] for rows in arc["outcomes"].values() for r in rows)
    assert len(ids) == 37120
    return ids


def attempt_ids(entries):
    found = []
    for v in VERSIONS:
        groups = entries[str(v)]["data"]["groups"]
        found.extend(r["query"]["attempt"] for scopes in groups.values() for s in scopes for r in s["rows"])
    assert len(found) == len(set(found)) == 8192 and historical().isdisjoint(found)
    return sorted(found)


def prepare(folder):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    rng = np.random.Generator(np.random.PCG64(SEED))
    entries = {}
    sets = []
    for v in VERSIONS:
        data = b.fresh.read(folder / f"r{v}-unlabelled.json.gz")
        row, obs = collect_inputs(weights, v, data, rng)
        entries[str(v)] = {"data": data, "observation": obs}
        sets.append(row)
        print(v, data["attempts"], flush=True)
    ids = attempt_ids(entries)
    archive = {
        "seed": SEED,
        "entries": entries,
        "weights": weights.digest,
        "versions": list(VERSIONS),
        "fresh": signed.digest(ids),
        "sets": sets,
    }
    b.fresh.write(folder / "r886-archive.json.gz", archive)
    print("Archive", signed.digest(archive), len(ids), flush=True)


def batch(folder):
    archive = b.fresh.read(folder / "r886-archive.json.gz")
    source = {"sets": archive["sets"], "frozen": frozen()}
    b.fresh.write(folder / "r886.json.gz", source)
    print("Inference", signed.digest(source), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--batch", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    (batch if args.batch else prepare)(args.folder)
