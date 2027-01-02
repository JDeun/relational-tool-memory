"""Paired service-order stress test. The ordering uses pre-check rankings only."""

import json
import lzma
from pathlib import Path

import numpy as np
import torch
from route_lab import Delivery
from route_memory import Routes
from route_trial import primary

ROOT = Path(__file__).resolve().parents[1] / "results" / "rtm-route-494"


def groups(scores):
    assert len(scores) == 512
    rank = np.argsort(-np.asarray(scores), kind="stable")
    crossed = np.column_stack(
        (rank[:256].reshape(8, 32), rank[256:].reshape(8, 32))
    ).ravel()
    return crossed, rank


def rearrange(order, raw):
    assert np.array_equal(np.sort(order), np.arange(512))
    return Delivery(**{key: np.array(x)[order] for key, x in raw.items()})


def serve(name, model, raw, order, source):
    env = rearrange(order, raw)
    record = primary(name, env, {}, model, None)
    inverse = order.argsort()
    d = np.array(record["depth"])[inverse]
    p = np.array(record["p"])[inverse]
    rank = np.array(record["rank"])[inverse]
    before = source[name]
    assert np.max(abs(rank - np.array(before["rank"]))) < 1e-10
    assert d.sum() == 2 * len(d)
    expected = (
        np.array(source["two"]["p"])
        if name == "two"
        else np.where(d[:, None] == 3, source["three"]["p"], source["one"]["p"])
    )
    assert abs(p - expected).max() < 1e-11
    r = record["own"]
    a = np.array(r["a"])[inverse]
    y = np.array(r["y"])[inverse]
    pred = np.array(r["pair"])[inverse]
    charge = np.where(a >= 0, env.fees[inverse, a], 0)
    return {"depth": d, "action": a, "answer": y, "pair": pred, "p": p, "cost": charge}


def audit(one, two, truth):
    changed = one["depth"] != two["depth"]
    prob = abs(one["p"] - two["p"]).max(1) > 1e-10
    query = one["action"] != two["action"]
    final = (one["pair"] != two["pair"]).any(1)
    assert not ((prob | query | final) & ~changed).any()
    wins = [(x["pair"] == truth).all(1) for x in (one, two)]
    cases = []
    for i in np.flatnonzero(query | final):
        cases.append(
            {
                "index": int(i),
                "truth": truth[i].tolist(),
                "paths": [
                    {k: x[k][i].tolist() for k in ("depth", "action", "answer", "pair")}
                    for x in (one, two)
                ],
            }
        )
    return {
        "depth_changed": int(changed.sum()),
        "prob_changed": int(prob.sum()),
        "probe_changed": int(query.sum()),
        "pair_changed": int(final.sum()),
        "both": [int(ok.sum()) for ok in wins],
        "lost": int((wins[0] & ~wins[1]).sum()),
        "gained": int((wins[1] & ~wins[0]).sum()),
        "fees": [round(float(x["cost"].sum()), 6) for x in (one, two)],
        "cases": cases,
    }


def main(tag):
    raw = json.loads(lzma.decompress((ROOT / f"{tag}.json.xz").read_bytes()))
    model = {"inside": Routes.load(raw["training"]["inside"]["weights"])}
    models = raw["models"]
    orders = groups(models["inside"]["rank"])
    endpoints = {
        name: [serve(name, model, raw["env"], order, models) for order in orders]
        for name in ("inside", "two")
    }
    truth = np.array(raw["answers"])
    report = {k: audit(*paths, truth) for k, paths in endpoints.items()}
    assert report["two"]["pair_changed"] == report["two"]["probe_changed"] == 0
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            {k: main(k) for k in ("a", "b")}, indent=2, sort_keys=True, allow_nan=False
        )
    )
