"""R1250. Test predictions locked before the single R1044 outcome collection."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import rtm_link_panel_score as prior
import rtm_trust_timing as study
import torch

seal, trial, b = study.seal, prior.trial, study.b
score = seal.score
DIRECT = "767d98dd8be2561fe1a68c29a8c4085beea4c5ac4af09520b6da0b7ba1c7f500"


def evaluate(items, base, arms, y, phase, models, counts):
    valid = np.array([item["matched"] for item in items], bool)
    assert valid.shape == (4, 32) and (valid.reshape(4, 2, 16).sum(-1) == 8).all()
    assert y.shape == phase.shape == (4, 32, 64)

    def take(a):
        return np.asarray(a)[valid].reshape(4, 2, 8, 64)

    states = take(phase)
    assert np.isin(states, np.arange(5)).all() and (states[:, 1] == 0).all()
    active = np.isin(states, [1, 2])
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(4, 32, -1)[
        ..., 0
    ][valid]
    assert novel.any() and not novel.all()
    labels = states == 1

    def cause(pred):
        return (take(pred[..., 1]) - labels) ** 2

    def tool(pred):
        assert (
            pred.shape == y.shape
            and np.isfinite(pred).all()
            and 0 <= pred.min() <= pred.max() <= 1
        )
        return (pred - y) ** 2

    direct = {
        k: tool(np.array([e["predictions"][k] for e in items]))
        for k in items[0]["predictions"]
    }
    assert len(direct) == 17 and direct.keys().isdisjoint(arms)
    original = direct[score.DIRECT]
    np.testing.assert_allclose(tool(base[..., 0]), original, rtol=0, atol=1e-12)
    costs = {k: tool(v[..., 0]) for k, v in arms.items()}
    direct.update({k: v for k, v in costs.items() if k not in models})
    assert len(direct) == 31
    rows = {}
    for name, pred in arms.items():
        cost = costs[name]
        diff = take(original - cost)
        refs = {k: t for k, t in direct.items() if k != name}
        if name in models:
            refs["same_model_all_steps"] = tool(models[name])
        vs = {
            k: score.compare(take(t - cost), np.ones_like(states, bool), counts)
            for k, t in refs.items()
        }
        phases = {
            key: score.compare(diff, states == i, counts)
            for i, key in enumerate(score.NAMES)
        }
        details = {
            "dynamic": float(diff[:, 0].mean()),
            "stable": float(diff[:, 1].mean()),
            "novel": float(diff.reshape(64, 64)[novel].mean()),
            "mismatch": float((original - cost)[~valid].mean()),
            "cause": float((cause(base) - cause(pred))[active].mean()),
        }
        passed = (
            all(score.better(v) for v in vs.values())
            and min(details.values()) >= 0
            and phases["changedRule"]["bounds"][0] > 0
            and all(phases[k]["gain"] >= 0 for k in score.NAMES[2:])
        )
        rows[name] = {
            "vs": vs,
            "best": min(vs, key=lambda k: vs[k]["gain"]),
            "phases": phases,
            "safety": details,
            "brier": float(cost[valid].mean()),
            "pass": bool(passed),
        }
    return {
        "matched": int(states.size),
        "unmatched": int(64 * (~valid).sum()),
        "base": float(original[valid].mean()),
        "results": rows,
    }


def publication(head, main):
    binding = prior.verify(head, main)
    folder = Path(__file__).resolve().parent
    paths = [
        study.DIRECT,
        study.INTERNAL,
        study.trial.path(None),
        study.family.PATH,
        study.trial.data.PATH,
    ]
    paths.extend(
        folder / f"rtm_trust_{n}.py"
        for n in (
            "timing",
            "timing_score",
            "status",
            "four",
            "four_fit",
            "four_paths",
            "agreement",
            "agreement_score",
        )
    )
    files = {}
    for path in paths:
        rel = str(path.resolve().relative_to(trial.repo))

        def git(*args):
            return subprocess.check_output(
                ["git", *args], cwd=trial.repo, text=True
            ).strip()

        assert git("rev-parse", f"{head}:{rel}") == git("hash-object", rel)
        files[rel] = seal.sha(path)
    return study.digest({"files": files, "parent": binding})


def report(verify):
    items, models, main = seal.load()
    if verify:
        assert not any(seal.target(v).exists() for v in seal.panel.VERSIONS)
        head = trial.publication()
    else:
        heads = {
            b.fresh.read(seal.target(v))["publication"] for v in seal.panel.VERSIONS
        }
        assert len(heads) == 1
        head = heads.pop()
    binding = publication(head, main)
    direct = b.fresh.read(study.DIRECT)
    internal = b.fresh.read(study.INTERNAL)
    assert study.digest(direct) == DIRECT and direct == study.direct()
    assert internal == study.internal(direct, models, main)
    meta = {
        "run": 1250,
        "main": main,
        "newTargets": 0,
        "head": head,
        "binding": binding,
        "direct": DIRECT,
        "internal": study.digest(internal),
        "primary": "olmo-1b",
        "directPrimary": "agree",
    }
    if verify:
        return meta
    counts = score.draws()
    arms = {k: np.array(v) for k, v in (direct["arms"] | internal["arms"]).items()}
    panels = {}
    for key, i in (("usual", 0), ("shifted", 4)):
        sl = slice(i, i + 4)
        y, phase = [
            np.stack(group)
            for group in zip(
                *[
                    trial.decode(v, e, b.fresh.read(seal.target(v)), main)
                    for v, e in zip(seal.panel.VERSIONS[sl], items[sl], strict=True)
                ],
                strict=True,
            )
        ]
        panels[key] = evaluate(
            items[sl],
            np.array(direct["baseline"])[sl],
            {k: v[sl] for k, v in arms.items()},
            y,
            phase,
            {m: np.array(rec["predictions"])[sl] for m, rec in models.items()},
            counts,
        )
    passed = {k: all(p["results"][k]["pass"] for p in panels.values()) for k in arms}
    return meta | {
        "panels": panels,
        "adoption": passed,
        "pass": all(passed[m] for m in models),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    b.decoder.print_report(report(parser.parse_args().verify))
