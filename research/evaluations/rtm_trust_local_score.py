"""R1369. Compare the blinded local write to arithmetic, matched and scrambled reads."""

import json
from pathlib import Path

import numpy as np
import rtm_trust_local_fit as fit
import torch

data, b, digest = fit.data, fit.b, fit.digest
trial, archive = data.trial, data.archive
DIRECT = "a48101d65949f36966c994822cddb29500ced316b72c2512c736f4dc7841fba9"
MODEL = "be78e86aabcc694553fb7cce5ca8e98c711c5a9f2356737c1324495a97c24b3a"
HEAD = "7e2944df721280d00d948815af9e0c9184d9e114"


def targets():
    reference = json.loads(
        (data.root / "rtm-autoresearch-1347-trial.json").read_bytes()
    )
    compat = b.fresh.read(archive.study.PATH)
    assert digest(compat) == archive.LOCK
    obs, base, key = trial.load()
    assert key == reference["commitment"] == archive.BASE
    head = trial.verify.publication(
        [archive.study.PATH, Path(archive.study.__file__), trial.SEAL, *trial.files()],
        reference["publication"],
    )
    rows = []
    flags = []
    for i, item in enumerate(obs):
        v = item["version"]
        assert v == compat["entries"][i]["version"]
        path = trial.target(v)
        assert trial.sha(path) == reference["targets"][str(v)]
        raw = b.fresh.read(path)
        assert raw["publication"] == head
        rows.append(trial.decode(v, item, raw, key))
        with data.plan.fresh.active(v):
            flags.append(data.plan.panel.source.plan.paths.audit.assignment(i, item)[2])
    y, phase = map(np.stack, zip(*rows, strict=True))
    prior = {
        k: np.stack([row["predictions"][k] for row in base])
        for k in base[0]["predictions"]
    }
    prior.update(
        {
            "prior_" + k: np.stack([row["forecasts"][k] for row in compat["entries"]])
            for k in compat["entries"][0]["forecasts"]
        }
    )
    assert len(prior) == 18
    return prior, y, phase, np.asarray(flags, bool)


def check(doc):
    trial.verify.publication(
        [
            fit.PATH,
            fit.DIRECT,
            data.PATH,
            Path(data.__file__),
            Path(fit.__file__),
            Path(fit.qwen.__file__),
        ],
        HEAD,
    )
    direct, net = (b.fresh.read(p) for p in (fit.DIRECT, fit.PATH))
    assert digest(net) == MODEL and digest(direct) == DIRECT
    assert net["inputs"] == direct["inputs"] == fit.LOCK
    assert net["revision"] == fit.qwen.checkpoint.REVISION
    x, s = fit.make(doc["held"])
    out = {}
    for k, a in (direct["outputs"] | net["outputs"]).items():
        w = torch.tensor(a["matrix"])
        assert tuple(w.shape) == (8, 8) and w.isfinite().all() and w.norm() > 0
        assert len(a["loss"]) == 256 and np.isfinite(a["loss"]).all()
        z = torch.tensor(a["s"])
        if k in fit.KINDS:
            torch.testing.assert_close(fit.direct(k, x, w), z, rtol=0, atol=1e-6)
        torch.testing.assert_close(
            fit.predict(x, s, z), torch.tensor(a["pred"]), rtol=0, atol=1e-6
        )
        out[k] = np.asarray(a["pred"])
    out.update({k: np.array(q) for k, q in net["controls"].items() if k != "restored"})
    np.testing.assert_allclose(
        net["controls"]["restored"], out["internal"], rtol=0, atol=1e-6
    )
    c = net["checks"]
    assert c["shape"] == [len(fit.qwen.ORDINARY), 248320] and len(c["hook"]) == 4
    valid = (
        net["valid"]
        and c["ordinary"] == 0
        and max(r["error"] for r in c["hook"]) <= 1e-5
        and max(c[k] for k in ("off", "withdraw", "restore", "empty")) <= 1e-6
    )
    return {k: p.reshape(8, 32, 64) for k, p in out.items()}, valid


def evaluate(arms, y, phase, matched, counts, primary="internal"):
    order = archive.old.indices(matched)
    assert all(
        p.shape == y.shape == (4, 32, 64) and p.min() >= 0 and p.max() <= 1
        for p in arms.values()
    )
    baseline = np.where(matched[..., None], arms["force"], arms["ignore"])
    costs = {k: (p - y) ** 2 for k, p in arms.items()}
    main = costs[primary]
    vs = {
        k: archive.old.compare(v - main, order, counts)
        for k, v in costs.items()
        if k != primary
    }
    diff = costs["posterior"] - main
    excess = {
        k: float((main - (baseline - y) ** 2)[mask].mean())
        for k, mask in (("matched", matched), ("wrong", ~matched))
    }
    stages = [float(diff[phase == i].mean()) for i in range(5)]
    by_link = {
        k: float(diff[mask].mean())
        for k, mask in (("matched", matched), ("wrong", ~matched))
    }
    guard = min(*by_link.values(), *stages[3:]) >= 0 and max(excess.values()) <= 0.0005
    passed = guard and all(
        v["gain"] >= 0.0005 and v["bounds"][0] > 0 and min(v["families"]) > 0
        for v in vs.values()
    )
    return {
        "pass": passed,
        "guard": guard,
        "vs": vs,
        "knownExcess": excess,
        "groups": by_link,
        "stages": stages,
        "brier": {k: float(x.mean()) for k, x in costs.items()},
        "windows": {
            k: [float(x[..., :8].mean()), float(x[..., 8:].mean())]
            for k, x in costs.items()
        },
    }


def report():
    outputs, valid = check(fit.inputs())
    prior, y, phase, matched = targets()
    for k, ref in (("off", "posterior"), ("withdrawn", "ignore")):
        np.testing.assert_allclose(outputs[k], prior[ref], atol=1e-6, rtol=0)
    arms = prior | outputs
    assert len(arms) == 26
    counts = archive.old.draws()
    panels = {}
    for k, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        panels[k] = evaluate(
            {name: p[sl] for name, p in arms.items()},
            y[sl],
            phase[sl],
            matched[sl],
            counts,
        )
    return {
        "run": 1369,
        "model": MODEL,
        "direct": DIRECT,
        "publication": HEAD,
        "valid": valid,
        "newTargets": 0,
        "heldTargets": 16384,
        "panels": panels,
        "pass": valid and all(x["pass"] for x in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    b.decoder.print_report(report())
