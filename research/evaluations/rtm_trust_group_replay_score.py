"""R1456. Check archived signed outcomes and all R1381 controls before scoring."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_group_replay as replay
import rtm_trust_group_score as earlier
import torch

trial, model, fit, b, digest = (
    replay.trial,
    replay.model,
    replay.fit,
    replay.b,
    replay.digest,
)
PRIMARY = model.PRIMARY
REF = trial.root / "rtm-autoresearch-1381-trial.json"


def verify(doc):
    assert doc["run"] == 1455 and doc["primary"] == PRIMARY
    assert doc["parents"] == [replay.INPUT, replay.MAIN, replay.OLDER]
    assert doc["shape"] == [6, 248320] and doc["ordinary"] == 0
    assert (
        set(doc["checks"]) == {"off", "empty", "withdraw", "restore"}
        and max(doc["checks"].values()) <= 1e-6
    )
    x, odds = replay.inputs()
    main, _ = replay.weights()
    arms = doc["predictions"]
    assert set(arms) == set(model.READ | model.ABLATE) | {replay.query.PRIMARY}
    for k in fit.KINDS:
        key = "group_" + k
        w = torch.tensor(main["learned"][key]["matrix"])
        p = fit.predict(x, odds, fit.direct(k, x, w))
        np.testing.assert_allclose(p.numpy(), arms[key], atol=1e-6, rtol=0)
    hook = doc["hook"]
    assert (
        hook["ids"] == replay.sites(x)
        and hook["error"] <= 1e-5
        and hook["zero"] <= 1e-8
    )
    np.testing.assert_allclose(
        np.array(arms[PRIMARY])[hook["ids"]], hook["pred"], atol=1e-5, rtol=0
    )
    return {k: np.array(p).reshape(16, 16, 64) for k, p in arms.items()}


def load():
    ref = json.loads(REF.read_bytes())
    items, forecasts, arms, key = trial.load()
    assert key == ref["commitment"]
    head = trial.verify.publication([trial.SEAL, *trial.files()], ref["publication"])
    rows, flags = [], []
    for item, p in zip(items, forecasts, strict=True):
        v = item["version"]
        path = trial.target(v)
        assert trial.sha(path) == ref["targets"][str(v)]
        raw = b.fresh.read(path)
        assert raw["publication"] == head
        rows.append(trial.decode(item, p, raw, key))
        with trial.fresh.active(v):
            flags.append(list(trial.panel.assigned(v, item["data"], verify=True)))
    y, phase = map(np.stack, zip(*rows, strict=True))
    return ref, arms, y, phase, np.asarray(flags, bool)


def evaluate(z, y, phase, flags, counts):
    assert len(z) == 47 and all(
        p.shape == y.shape == (8, 16, 64) and p.min() >= 0 and p.max() <= 1
        for p in z.values()
    )
    loss = {k: (p - y) ** 2 for k, p in z.items()}
    main = loss[PRIMARY]
    vs = {
        k: trial.grade.compare(v - main, counts)
        for k, v in loss.items()
        if k != PRIMARY
    }
    info, interaction = earlier.breakdown(loss, phase, flags)
    known = np.where(flags[..., None], loss["force"], loss["ignore"])
    excess = {
        k: float((main - known)[m].mean())
        for k, m in (("matched", flags), ("wrong", ~flags))
    }
    g = info[PRIMARY]
    guard = (
        min(g[k] for k in ("matched", "wrong", "phase3", "phase4")) >= 0
        and max(excess.values()) <= 0.0005
    )
    passed = guard and all(
        v["gain"] >= 0.0005 and v["bounds"][0] > 0 and min(v["families"]) > 0
        for v in vs.values()
    )
    by_group = {}
    for k, mask in (("matched", flags), ("wrong", ~flags)):
        assert (mask.sum(1) == 8).all()
        diff = 2 * mask[..., None] * (loss[replay.query.PRIMARY] - main)
        by_group[k] = trial.grade.compare(diff, counts)
        assert abs(by_group[k]["gain"] - (g[k] - info[replay.query.PRIMARY][k])) < 1e-12
    return {
        "brier": {k: float(v.mean()) for k, v in loss.items()},
        "vs": vs,
        "groupsVsOld": by_group,
        "vsPosterior": info,
        "knownExcess": excess,
        "guard": guard,
        "pass": passed,
        "attribution": earlier.attribution(z, y, phase, flags),
        "interaction": interaction,
    }


def report(head):
    trial.verify.publication(
        [
            REF,
            replay.PATH,
            model.PATH,
            replay.query.PATH,
            trial.panel.DIRECT,
            Path(__file__),
            *[
                Path(m.__file__)
                for m in (replay, model, replay.query, earlier, trial, trial.grade)
            ],
        ],
        head,
    )
    doc = b.fresh.read(replay.PATH)
    new = verify(doc)
    ref, base, y, phase, flags = load()
    counts = trial.grade.draws()
    panels = {}
    for label, start in (("usual", 0), ("shifted", 8)):
        sl = slice(start, start + 8)
        old = trial.grade.grade(
            y[sl], flags[sl], phase[sl], {k: v[sl] for k, v in base.items()}, counts
        )
        assert old == ref["panels"][label]
        panels[label] = evaluate(
            {k: v[sl] for k, v in (base | new).items()},
            y[sl],
            phase[sl],
            flags[sl],
            counts,
        )
    return {
        "run": 1456,
        "publication": head,
        "predictions": digest(doc),
        "newTargets": 0,
        "heldTargets": 16384,
        "primary": PRIMARY,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("publication")
    args = parser.parse_args()
    torch.set_num_threads(1)
    b.decoder.print_report(report(args.publication))
