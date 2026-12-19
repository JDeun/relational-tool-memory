"""R1174. Evaluate actual tool loss separately from restored predictions."""

import argparse
import json

import numpy as np
import rtm_age_history_repair_score as repair
import rtm_link_value as v
import torch

test, task, audit = v.test, repair.task, v.audit
LOCK = "eac3574f723b372711cf956e70afc3c0b8dc5debfeacaf070579a2db4fefad2c"
PRIMARY = "codebook_value"
HIT = "codebook_hit"


def summarize(blocks):
    assert len(blocks) == 64
    out = {}
    for key in blocks[0]:
        orders = {
            name: np.array([row[key][name] for row in blocks]).reshape(32, 2).mean(1)
            for name in blocks[0][key]
        }
        out[key] = {
            "mean": {k: float(a.mean()) for k, a in orders.items()},
            "byOrder": {k: a.tolist() for k, a in orders.items()},
        }
    a, b, c = [out[key]["mean"] for key in (PRIMARY, HIT, "no_bit")]
    wins = int(
        (
            np.array(out[PRIMARY]["byOrder"]["restored"])
            > np.array(out[HIT]["byOrder"]["restored"])
        ).sum()
    )
    success = (
        a["restored"] >= 1.05 * b["restored"]
        and a["restored"] > c["restored"]
        and wins >= 24
    )
    return {
        "methods": out,
        "wins": wins,
        "restorationPass": success,
        "brierPass": a["gain"] > max(0, b["gain"], c["gain"]),
    }


def evaluations(params, y, choices, plans):
    rows = {name: {"pairs": [], "mixed": []} for name in params}
    err = 0.0
    for j, (plan, _, w, x, later, idx) in enumerate(audit.blocks(plans)):
        _, _, states = task.effects(w, x)
        rates = audit.replay(states, np.broadcast_to(later, (len(states), 16, 2)))[2]
        expected = np.array(plan["layouts"]["blocked"]["rates"]["forget"])[idx]
        np.testing.assert_allclose(rates[0], expected, rtol=0, atol=1e-12)
        hits = {}
        for name, p in choices[j].items():
            p = np.asarray(p)
            assert p.shape == (120, 16) and p.min() >= 0
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-12, rtol=0)
            hits[name] = (p * v.swap.MASK).sum(1)
        for reader, z in params.items():
            drift, dist, gain = repair.metrics(z, rates, y, idx)
            err = max(err, drift)
            assert np.isfinite(gain).all() and np.isfinite(dist).all()
            row = {
                name: {
                    "hit": float(hit.mean()),
                    "damage": float(dist.mean()),
                    "restored": float((hit * dist).mean()),
                    "gain": float((hit * gain).mean()),
                    "damageBrier": float(gain.mean()),
                }
                for name, hit in hits.items()
            }
            rows[reader]["pairs" if idx[0] < 64 else "mixed"].append(row)
    panels = {name: {k: summarize(b) for k, b in d.items()} for name, d in rows.items()}
    return panels, err


def report(model=None):
    doc = test.b.fresh.read(v.PATH)
    assert test.digest(doc) == LOCK and doc == v.prepare()
    plans = test.b.fresh.read(audit.study.archive(None))
    assert test.digest(plans) == doc["plans"]
    key, _, _, params = audit.study.source(model)
    inp = test.data.score.controls()
    y = np.concatenate([inp[k][1].ravel() for k in ("pairs", "mixed")])
    tables, err = evaluations(params, y, doc["blocks"], plans)
    prev = json.loads(
        (test.root / f"rtm-autoresearch-1161-{model or 'olmo-1b'}.json").read_bytes()
    )
    for k in ("pairs", "mixed"):
        for method, old in (
            [("off_hit", "table"), ("uniform", "uniform")]
            if not model
            else [("uniform", "uniform")]
        ):
            for field in ("hit", "restored", "damage", "gain"):
                assert (
                    abs(
                        tables[model or "off"][k]["methods"][method]["mean"][field]
                        - prev[k][model or "off"]["methods"][old][field]
                    )
                    < 1e-14
                )
    primary = tables[model or "off"]
    restore = all(p["restorationPass"] for p in primary.values())
    actual = all(p["brierPass"] for p in primary.values())
    return {
        "run": 1174,
        "input": key,
        "choices": LOCK,
        "reader": model or "off",
        "trials": 15360,
        "newTargets": 0,
        "restoreError": err,
        "restorationPass": restore,
        "brierPass": actual,
        "pass": restore and actual,
        "readers": tables,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    test.b.decoder.print_report(report(parser.parse_args().model))
