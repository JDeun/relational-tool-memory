"""R1530. Attribute the R1085 result by history, phase and observable disagreement."""

import json

import numpy as np
import rtm_age_audit_trial as trial
import torch

seal = trial.seal
REF = seal.root / "rtm-autoresearch-1085-trial.json"


def concentration(g):
    assert g.ndim == 2 and len(g) > 1
    v = g.mean(1)
    exclude = (v.sum() - v) / (len(v) - 1)
    good = np.sort(np.maximum(0.0, v))[::-1]
    return {
        "mean": float(v.mean()),
        "positive": int((v > 0).sum()),
        "negative": int((v < 0).sum()),
        "topShare": [
            float(good[:j].sum() / good.sum()) if good.sum() else None for j in (1, 3)
        ],
        "leaveOutRange": [float(exclude.min()), float(exclude.max())],
        "perHistory": v.tolist(),
    }


def subtotal(g, mask):
    take = np.broadcast_to(mask, g.shape)
    return {
        "n": int(take.sum()),
        "histories": int(take.any(1).sum()),
        "mean": float(g[take].mean()) if take.any() else None,
        "contribution": float(g[take].sum() / g.size),
    }


def masks(t, first, confirm, phase):
    n, h = phase.shape
    after = np.arange(h)[None, :] >= t[:, None]
    on = phase[np.arange(n), t]
    policy = {
        "post": after,
        "postFirst": after & first[:, None],
        "postConfirmed": after & confirm[:, None],
    }
    groups = {
        "before": ~after,
        "after": after,
        "excludingFault": phase != 2,
        "fault": phase == 2,
        "ruleAtCheck": (on == 1)[:, None],
        "faultAtCheck": (on == 2)[:, None],
        "otherAtCheck": ((on != 1) & (on != 2))[:, None],
        "initialConflict": first[:, None],
        "finalConflict": confirm[:, None],
        "noFinalConflict": ~confirm[:, None],
    }
    return policy, groups


def compare(v, draws):
    reshaped = v.reshape(4, 2, 8, 64)
    return trial.score.previous.compare(reshaped, np.ones_like(reshaped, bool), draws)


def summarize(g, policy, groups, draws):
    sub = {k: subtotal(g, v) for k, v in groups.items()}
    for names in (
        ("before", "after"),
        ("excludingFault", "fault"),
        ("ruleAtCheck", "faultAtCheck", "otherAtCheck"),
        ("finalConflict", "noFinalConflict"),
    ):
        assert abs(sum(sub[k]["contribution"] for k in names) - g.mean()) < 1e-14
    replay = {}
    for name, m in policy.items():
        chosen = np.where(m, g, 0.0)
        replay[name] = {
            "vsDisabled": compare(chosen, draws),
            "vsAlways": compare(chosen - g, draws),
            "histories": int(m.any(1).sum()),
            "steps": int(m.sum()),
        }
    return {"total": concentration(g), "subsets": sub, "replay": replay}


def load():
    ref = json.loads(REF.read_bytes())
    items, models, key = seal.load()
    assert ref["commitment"] == key
    rows = seal.b.fresh.read(seal.signed.RAW)["records"]
    lookup = {(x["version"], x["group"]): x["bit"] for x in rows}
    assert len(lookup) == len(rows) == 128
    all_y, phases, choices = [], [], []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        assert seal.sha(path) == ref["outcomes"][str(v)]["sha256"]
        y, ph = trial.decode(v, item, seal.b.fresh.read(path), key)
        ids = np.flatnonzero(item["matched"])
        np.testing.assert_array_equal([x["group"] for x in item["choices"]], ids)
        for c in item["choices"]:
            choices.append(
                (
                    c["step"],
                    c["inspection"] != c["degraded"],
                    lookup[v, c["group"]] != c["degraded"],
                )
            )
        all_y.extend(y[ids])
        phases.extend(ph[ids])
    valid = np.array([item["matched"] for item in items], bool)
    pred = {
        m: {k: np.asarray(v)[valid] for k, v in data["predictions"].items()}
        for m, data in models.items()
    }
    return ref, np.asarray(all_y), np.asarray(phases), choices, pred


def run():
    ref, y, ph, choices, pred = load()
    t, d, f = map(np.asarray, zip(*choices, strict=True))
    draws = trial.score.previous.draws()
    results = {}
    for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128))):
        policy, groups = masks(t[sl], d[sl], f[sl], ph[sl])
        out = {}
        for m, v in pred.items():
            np.testing.assert_allclose(
                v["after"][sl][groups["before"]],
                v["before"][sl][groups["before"]],
                atol=1e-10,
                rtol=0,
            )
            gain = (v["disabled"][sl] - y[sl]) ** 2 - (v["after"][sl] - y[sl]) ** 2
            old = ref["panels"][name]["tests"][m]["vs"][m + "_disabled"]
            assert compare(gain, draws) == old
            out[m] = summarize(gain, policy, groups, draws)
        results[name] = out
    passed = {}
    for m in pred:
        passed[m] = {
            k: all(
                r["gain"] >= 0.0005 and r["bounds"][0] > 0 and min(r["families"]) >= 0
                for z in results.values()
                for r in (
                    z[m]["replay"][k]["vsAlways"],
                    z[m]["replay"][k]["vsDisabled"],
                )
            )
            for k in ("post", "postFirst", "postConfirmed")
        }
    return {
        "run": 1530,
        "source": seal.sha(REF),
        "newTargets": 0,
        "results": results,
        "pass": passed,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(run())
