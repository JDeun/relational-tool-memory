"""R1753. Isolate source reliability with identical correction actions."""

import json
import sys

import numpy as np
import rtm_trust_cause_repair as repair
import rtm_trust_cause_source as source
import torch

reader = source.reader
study = reader.fit.study
early = reader.early


def losses(data, y, actions):
    loss, benefit, _ = study.paths(data, y)
    index = data[1]

    def average(v):
        return np.einsum("ijk,j->ik", v, early.MASS)

    base = average(loss)
    result = {"delayed": base}
    for name, mask in actions.items():
        savings = np.zeros_like(base)
        intact = np.zeros_like(base)
        for t in range(8):
            active = index == t
            selected = (mask >> t) & 1
            ok = selected * (1 - early.BITS[:, t])
            savings += np.einsum("ijk,ij,j->ik", benefit, selected, early.MASS) * active
            intact += np.einsum("ijk,ij,j->ik", benefit, ok, early.MASS) * active
        result[name] = base - savings
        result[name + "Intact"] = intact
        result[name + "Flipped"] = savings - intact
    return result


def panels(data, y, valid, groups):
    source_data = reader.panel.b.fresh.read(reader.panel.OBS)
    items = source_data["entries"]
    phase = []
    ref = groups[0][1]
    for item in items:
        arc = reader.panel.b.fresh.read(repair.seal.target(item["version"]))
        phase.append(repair.audit.trial.decode(item, arc, ref["seal"])[1])
    phase = np.stack(phase).reshape(256, 64)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(256, -1)[:, 0]
    masks = {k: phase == i for i, k in enumerate(study.trial.grade.score.NAMES)}
    masks["novel"] = np.broadcast_to(novel[:, None], phase.shape)
    masks["all"] = np.ones_like(phase, bool)
    counts = study.trial.grade.prev.previous.old.earlier.score.draws()
    out = {}
    for budget, doc, choices in groups:
        arms = {k: choices[k] for k in ("internal", "direct", "no_episode")}
        rows = {k: losses(value, y, arms) for k, value in data.items()}
        result = {}
        for name, start in (("usual", 0), ("shifted", 128)):
            sl = slice(start, start + 128)
            good = valid[sl]

            def take(x, sl=sl, good=good):
                return x[sl][good].reshape(4, 2, 8, 64)

            def test(d, take=take, sl=sl, good=good):
                return {
                    "mismatch": float(d[sl][~good].mean()),
                    **{
                        k: study.compare(take(d), take(m), counts)
                        for k, m in masks.items()
                    },
                }

            summary = {}
            for mode, r in rows.items():
                means = {k: float(take(v).mean()) for k, v in r.items()}
                if mode == "original":
                    for k in arms:
                        assert abs(means[k] - doc["panels"][name]["brier"][k]) < 1e-12
                comparisons = {
                    "vsDirect": test(r["direct"] - r["internal"]),
                    "vsOff": test(r["no_episode"] - r["internal"]),
                    "intactChange": test(
                        r["internalIntact"] - rows["original"]["internalIntact"]
                    ),
                }
                for k in (*arms, "delayed"):
                    comparisons[k] = test(rows["original"][k] - r[k])
                summary[mode] = {"means": means, "effects": comparisons}
            result[name] = summary
        out[budget] = result
    return out


def report(lock):
    assert reader.sha(source.PATH) == lock
    data, y, valid, groups = repair.load()
    sets = {"original": data}
    with np.load(source.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == reader.sha(reader.panel.PATH)
        assert f["error"].max() < 1e-10
        np.testing.assert_array_equal(f["rate"], [0.01, 0.05])
        assert tuple(f["names"]) == ("latest", "all")
        for k, q, z in zip(f["names"].tolist(), f["weight"], f["joint"], strict=True):
            sets[k] = (*data[:2], q, z[..., 1].sum(-1), z)
    return {
        "run": 1753,
        "source": lock,
        "exploratory": True,
        "panels": panels(sets, y, valid, groups),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
