"""R1847. Keep the complete R1843 comparisons, including individual cause risks."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_trust_analog_contrast as contrast
import rtm_trust_analog_direction as fit
import rtm_trust_analog_supervise_score as previous
import torch

base, phase, prior = previous.base, previous.phases, previous.prior
PRIMARY = "direction_internal_after"
REF = "1750734cf77d7971892896c30badaa1cd2bbc1b861ac5a4cd01f4a35c9bb5539"
CREF = "17fd4cea496bac5280c511ef6a9dc1963da946d1fc5c91b144b87439f7899633"


def risks(inputs, pair, y, e):
    values = previous.risks(inputs[:3], pair, y, e)
    extra = prior.risks((inputs[0], inputs[3]), pair, y, e)
    values.update(
        {"direction_" + k[5:]: v for k, v in extra.items() if k.startswith("tilt_")}
    )
    return values


def paired_check(data, rows, ytrain):
    target, key = fit.aux.targets(ytrain)
    np.testing.assert_array_equal(data["trainingPhase"], target.numpy())
    assert str(data["training"]) == key
    with np.load(fit.mem.PATH, allow_pickle=False) as bank:
        train = rows["train"]
        _, after, _ = fit.aux.learn.inputs(
            train, train, ytrain, bank["trainIndex"], bank["trainDistance"]
        )
    actual = fit.paired(after, target)
    np.testing.assert_array_equal(actual, data["pairedMaxGap"])
    assert (actual == 0).all(0).sum() == 42 and (actual > 0).all(0).sum() == 27


def diagnostics(doc, ref, cref, rows, old, new):
    counts = phase.grade.source.grade.score.draws()
    main = {}
    for key, y, valid, stage in phase.phases():
        states = {
            "weight": np.zeros_like(old[key][0, 1]),
            "aux_internal_after": old[key][0, 1],
        }
        values = new[key]
        states["direction_internal_before"] = values[0, 0]
        for arm, v in zip(fit.tilt.ARMS, values, strict=True):
            states["direction_" + arm + "_after"] = v[1]
        for e in phase.grade.RATES:
            j, _ = fit.tilt.causes.joint(rows[key], e)
            if e == 0.1:
                events = {"q": contrast.events(j, states["weight"], stage)}
                for tag, f in (("aux", old), ("direction", new)):
                    for arm, v in zip(fit.tilt.ARMS, f[key], strict=True):
                        if arm in ("internal", "direct", "permuted"):
                            events[tag + "_" + arm] = contrast.events(j, v[1], stage)
            for tag, pi in (("mixture", 0.5), ("clean", 1.0), ("corrupted", 0.0)):
                # phase.panel calls the primary tilt_internal_after.
                rename = {"tilt_internal_after": PRIMARY}
                est = {
                    ("tilt_internal_after" if k == PRIMARY else k): phase.estimate(
                        j, v, e, y, stage, pi
                    )
                    for k, v in states.items()
                }
                for i, period in enumerate(("usual", "shifted")):
                    name = key + "_" + period
                    p = doc["panels"][tag][name][str(e)]
                    prev = ref[tag][name][str(e)]
                    p["phase"] = {}
                    for label, m in (("matched", valid), ("mismatch", ~valid)):
                        sel = (np.arange(256) // 128 == i) & m
                        assert len(p[label]) == len(prev[label]) + 12
                        for k, r in prev[label].items():
                            assert abs(r["brier"] - p[label][k]["brier"]) < 1e-12
                        table = phase.panel(
                            est,
                            stage,
                            sel,
                            {k: p[label][rename.get(k, k)] for k in est},
                            counts,
                        )
                        detail = {rename.get(k, k): v for k, v in table.items()}
                        for k in ("weight", "aux_internal_after"):
                            assert (
                                detail[k]["byStage"]
                                == prev["phase"][label][k]["byStage"]
                            )
                        p["phase"][label] = detail
                        if e == 0.1 and tag == "mixture":
                            take = {
                                k: tuple(v[sel] for v in t) for k, t in events.items()
                            }
                            c = contrast.compare(stage[sel], take, counts)
                            for k in (
                                "q",
                                "aux_internal",
                                "aux_direct",
                                "aux_permuted",
                            ):
                                assert c["arms"][k] == cref[name][label]["arms"][k]
                            main.setdefault(name, {})[label] = c
                    view = p["phase"]["matched"]
                    a, b = (view[k]["byStage"] for k in (PRIMARY, "weight"))
                    p["protected"] = all(
                        a[t]["n"] > 0 and a[t]["tool"] <= b[t]["tool"]
                        for t in ("1", "2")
                    )
    assert len(main) == 6
    return main


def evaluate(lock):
    root = fit.mem.data.root
    sha = fit.mem.data.seal.sha
    p = root / "rtm-autoresearch-1843-supervise.json"
    cp = root / "rtm-autoresearch-1844-contrast.json"
    assert sha(p) == REF and sha(cp) == CREF
    assert sha(fit.PATH) == lock and sha(fit.aux.PATH) == contrast.LOCK
    assert sha(fit.tilt.PATH) == phase.LOCK
    ref = json.loads(p.read_text())["panels"]
    cref = json.loads(cp.read_text())["panels"]
    rows, y = fit.mem.inputs()
    with (
        np.load(fit.PATH, allow_pickle=False) as new,
        np.load(fit.aux.PATH, allow_pickle=False) as old,
        np.load(fit.tilt.PATH, allow_pickle=False) as tilt,
    ):
        paired_check(new, rows, y)

        def verify(f, *args):
            return (
                prior.ORIGINAL_VERIFY(f, *args),
                *(prior.verify(h, *args) for h in (tilt, old, new)),
            )

        with patch.multiple(base, PRIMARY=PRIMARY, verify=verify, risks=risks):
            doc = base.evaluate(prior.reference.LOCK)
        c = diagnostics(doc, ref, cref, rows, old, new)
    success = doc["passesSubset"] and all(
        p["protected"]
        for row in doc["panels"]["mixture"].values()
        for p in row.values()
    )
    return doc | {
        "run": 1847,
        "lock": lock,
        "previous": REF,
        "contrastRef": CREF,
        "contrast": c,
        "passesProtected": success,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(sys.argv[1]), sort_keys=True, allow_nan=False))
