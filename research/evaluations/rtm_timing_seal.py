"""R1116–23. Bind observations, frozen reads, the risk rule and scoring code before targets."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_timing_panel as panel
import rtm_timing_panel_score as score
import rtm_timing_transfer as transfer
import torch

trial = panel.trial
b, digest, root = panel.b, panel.digest, panel.root
sha = b.decoder.sha256_file
MODELS = trial.replay.models
SEAL = root / "rtm-autoresearch-1116-commitment.json"
FORECASTS = root / "rtm-autoresearch-1116-internal.json.gz"


def target(v):
    return root / f"rtm-autoresearch-{v}-timing-outcomes.json.gz"


def raw(v, m):
    return root / f"rtm-autoresearch-{v}-{m}.json.gz"


def inputs():
    doc = b.fresh.read(panel.PATH)
    held = b.fresh.read(panel.HELD)
    assert transfer.verify(held) == transfer.HELD and held["source"] == digest(doc)
    assert doc["timing"] == panel.source.TIMING and doc["epsilon"] == panel.limit.EPS
    assert doc["direct"] == panel.score.LOCKS[1113]
    items = doc["entries"]
    assert tuple(e["version"] for e in items) == panel.VERSIONS
    previous = panel.history()
    ids = [i for item in items for i in panel.panel.attempts(item)]
    assert len(set(ids)) == len(ids) == 16384 and previous.isdisjoint(ids)
    assert (
        digest(sorted(ids)) == doc["ids"] and digest(sorted(previous)) == doc["prior"]
    )
    assert held["sets"] == [e["legacy"] for e in items]
    for e in items:
        assert len(e["predictions"]) == len(e["direct"]) == 17
        assert not e["predictions"].keys() & e["direct"].keys()
        v = np.array(e["matched"], bool)
        assert v.reshape(2, 16).sum(1).tolist() == [8, 8]
        np.testing.assert_array_equal(
            np.array(e["predictions"]["age_legacy"])[~v],
            np.array(e["predictions"]["legacy_ignore"])[~v],
        )
    a, c = trial.canonical.update.fit.inputs(held["sets"], "cpu")
    u = trial.canonical.update.direction(a, c)
    law = np.stack([e["law"] for e in items])
    assert law.shape == (8, 32, 64, 3, 2)
    np.testing.assert_array_equal(
        law[..., 1].sum(-1), [e["direct"]["timing"] for e in items]
    )
    return items, (a, c, law, u), doc["ids"]


def verify(m, proof, features):
    a, c, law, u = features
    assert (
        proof["run"] == 1116
        and proof["model"] == m
        and proof["inputs"] == transfer.HELD
    )
    assert proof["trained"] == sha(raw(993, m)) == transfer.FROZEN[m]
    trained = b.fresh.read(raw(993, m))
    assert (
        trained["model"] == m
        and trained["run"] == 993
        and trained["inputs"] == transfer.TRAINING
    )
    assert (
        np.isfinite(proof["readSeconds"])
        and proof["readSeconds"] > 0
        and proof["peakBytes"] > 0
    )
    assert proof["report"] == trained["report"] and proof["matrix"] == trained["matrix"]
    assert proof["orientation"] == u.tolist()
    assert proof["loss"] == [] and proof["trainSeconds"] == 0
    assert (
        proof["times"] == list(trial.engine.train.TIMES) and proof["checkRows"] == 2048
    )
    checks = proof["checks"]
    assert set(checks) == {
        "first",
        "withdraw",
        "restore",
        "rotate",
        "remove",
        "currentOnly",
    }
    assert all(0 <= v < np.inf for v in checks.values())
    ref, learned = [np.asarray(proof["predictions"][k]) for k in ("frozen", "learned")]
    assert ref.shape == learned.shape == (16384, 3)
    s = torch.from_numpy(learned - ref)
    assert s.isfinite().all() and s[::64].abs().max().item() == checks["first"] == 0
    stats = list(proof["ordinary"].values())
    clean = sum(r["cases"] for r in stats) == 612 and all(
        r["maxLogitDelta"] == 0 for r in stats
    )
    values, risk = panel.freeze(a, c, law, s, u)
    removed, _ = panel.freeze(a, c, law, torch.zeros_like(s), u)
    for value in removed.values():
        np.testing.assert_allclose(value, law[..., 1].sum(-1), atol=1e-10, rtol=0)
    assert set(values) == set(score.MODES)
    return {
        "ordinary": clean,
        "valid": bool(clean and max(checks.values()) <= 1e-6),
        "nonzeroRows": int(s.any(-1).sum()),
        "risk": risk,
        "sha256": sha(raw(1116, m)),
        "predictions": {k: v.tolist() for k, v in values.items()},
        **{k: proof[k] for k in ("trained", "checks", "readSeconds", "peakBytes")},
    }


def paths():
    folder = Path(__file__).resolve().parent
    files = [
        folder / f"rtm_timing_{n}.py"
        for n in (
            "panel",
            "panel_score",
            "fresh",
            "transfer",
            "seal",
            "trial",
            "limit",
            "forecast",
            "inputs",
        )
    ]
    files.extend(
        folder / f"rtm_{n}.py"
        for n in (
            "orientation_fit",
            "exchange_fit",
            "conditional_odds_fit",
            "cause_mixture_fit",
            "cause_mixture_train",
            "carry_prior",
            "carry_state",
            "carry_factors",
            "carry_timing",
            "age_panel",
            "age_panel_score",
            "age_fresh",
            "age_audit_signed",
        )
    )
    modules = [
        panel.fresh.rep,
        panel.fresh.provider,
        panel.panel.source.plan,
        panel.panel.source.plan.select,
        trial.engine.train.write,
        trial.engine.train.cross,
        b.fresh,
        *panel.fresh.FAMILIES.values(),
    ]
    files.extend(Path(m.__file__) for m in modules)
    files.extend(
        [
            panel.PATH,
            panel.HELD,
            FORECASTS,
            panel.source.timing.PATH,
            trial.canonical.PATH,
            trial.archive(1113),
        ]
    )
    files.extend(raw(v, m) for m in MODELS for v in (993, 1116))
    return sorted({p.resolve() for p in files})


def load(create=False):
    items, features, ids = inputs()
    if create:
        assert (
            not SEAL.exists()
            and not FORECASTS.exists()
            and not any(target(v).exists() for v in panel.VERSIONS)
        )
    models = {m: verify(m, b.fresh.read(raw(1116, m)), features) for m in MODELS}
    if create:
        b.fresh.write(FORECASTS, models)
    assert b.fresh.read(FORECASTS) == models
    files = paths()
    hashes = {p.name: sha(p) for p in files}
    assert len(hashes) == len(files)
    data = {
        "runs": list(panel.VERSIONS),
        "inputs": transfer.HELD,
        "attempts": ids,
        "internal": digest(models),
        "files": hashes,
    }
    key = digest(data)
    seal = {"commitment": key, "data": data}
    if create:
        with SEAL.open("x") as out:
            json.dump(seal, out, sort_keys=True, indent=2)
            out.write("\n")
    assert json.loads(SEAL.read_bytes()) == seal
    return items, models, key


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true")
    torch.set_num_threads(1)
    print(load(parser.parse_args().create)[2])
