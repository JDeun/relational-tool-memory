"""R1785. Grade the seven episode slots and fixed-weight memory controls."""

import json
import sys

import numpy as np
import rtm_trust_cause_sensitivity_score as audit
import rtm_trust_cause_slot_fit as trial
import torch

reader, fit, data = trial.reader, trial.fit, trial.data
REF = "74746a08ca51ae91413bbc2f240d25def045c06620dfb5e6bbed7d3c377d404f"
NORM = "819d2d719570f69b89363f0b9435af75a5ada3ea0e27fbcd2de193c88fe1b327"


def extra_costs(pred, y, a):
    assert pred.shape[0] == 2 and pred.shape[1:] == (2, *y.shape)
    assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1 + 1e-12
    m = fit.moments(a)
    result = []
    for v in pred:
        fast = (
            fit.expected(
                torch.from_numpy(v.reshape(2, -1)), torch.from_numpy(y.ravel()), m
            )
            .numpy()
            .reshape(y.shape)
        )
        paths = (v[0, ..., None] + a * (v[1] - v[0])[..., None] - y[..., None]) ** 2
        np.testing.assert_allclose(fast, paths @ fit.early.MASS, rtol=0, atol=1e-12)
        result.append(fast)
    return result


def report(lock):
    ref = reader.root / "rtm-autoresearch-1778-normalized.json"
    path = reader.root / "rtm-autoresearch-1777-normalized.npz"
    assert (
        reader.sha(ref) == REF
        and reader.sha(path) == NORM
        and reader.sha(data.PATH) == trial.LOCK
    )
    assert reader.sha(data.old.PATH) == data.LINK
    prior = json.loads(ref.read_bytes())
    assert prior["source"] == NORM
    contract = (data.inputs, fit.early.seal.hist.TRAIN, data.old.data.HELD)
    p, mask, training = audit.load(lock, trial.PATH, input_contract=contract)
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert str(f["prompt"]) == trial.net.PROMPT and str(f["slots"]) == trial.LOCK
        assert tuple(f["extraNames"]) == ("latest", "reverse")
        np.testing.assert_array_equal(f["positions"], trial.net.POSITIONS)
        assert f["withdraw"].shape == (2, 7) and f["withdraw"][1].max() <= 1e-10
        assert f["probe"][0] <= 1e-8 and max(f["probe"][1:]) < 1e-6
        extra = f["extra"]
    _, index, y, valid, groups, states = audit.timing.inputs()
    items, d = reader.inputs()
    np.testing.assert_array_equal(index, d[1])
    np.testing.assert_array_equal(mask, groups[1][2]["direct"])
    a = fit.coefficients(index, d[2], mask)
    values, err = audit.losses(p, y, a)
    for k, cost, v in zip(
        ("latest", "reverse"), extra_costs(extra, y, a), extra, strict=True
    ):
        np.testing.assert_allclose(
            v[:, index <= 1], p[0][:, index <= 1], rtol=0, atol=1e-10
        )
        values[k] = cost
    for code, src in (("1774", data.old.PATH), ("1777", path)):
        with np.load(src, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["heldMask"], mask)
            earlier, _ = audit.losses(f["prob"], y, a)
            values.update({code + "_" + k: v for k, v in earlier.items()})
    phase = []
    for item in items["entries"]:
        raw = reader.panel.b.fresh.read(fit.grade.audit.seal.target(item["version"]))
        phase.append(fit.grade.audit.trial.decode(item, raw, groups[0][1]["seal"])[1])
    phase = np.stack(phase).reshape(y.shape)
    novel = np.array([e["data"]["novel"] for e in items["entries"]], bool).reshape(
        256, -1
    )[:, 0]
    panels = audit.grade(
        values, valid, phase, novel, groups[1][1]["panels"], states["3"]
    )
    counts = audit.study.trial.grade.prev.previous.old.earlier.score.draws()
    for name, start in (("usual", 0), ("shifted", 128)):
        ix = np.flatnonzero(valid[start : start + 128]) + start

        def take(z, ix=ix):
            return z[ix].reshape(4, 2, 8, 64)

        panel = panels[name]
        previous = prior["panels"][name]
        for k, cost in previous["brier"].items():
            alias = {"previous": "1774_internal", "previous_direct": "1774_direct"}.get(
                k, "1777_" + k
            )
            assert abs(panel["brier"][alias] - cost) < 1e-12
        delta = previous["brier"]["internal"] - panel["brier"]["internal"]
        for tag in ("vs1775", "vs1771", "vs1766", "vs1769"):
            panel[tag] = {k: v + delta for k, v in previous[tag].items()}
            panel["pass"] = panel["pass"] and min(panel[tag].values()) >= 0.0005
        panel["twoOrMore"] = {
            k: audit.score.compare(
                take(values[k] - values["internal"]), take(index >= 2), counts
            )
            for k in (
                "latest",
                "reverse",
                "mixed",
                "direct",
                "no_episode",
                "1774_internal",
            )
        }
        panel["pass"] = bool(
            panel["pass"]
            and all(
                audit.score.better(panel["vs"][k])
                for k in ("mixed", "latest", "reverse")
            )
        )
    return {
        "run": 1785,
        "source": lock,
        "prior": REF,
        "newTargets": 0,
        "exploratory": True,
        "maxError": err,
        "training": training,
        "panels": panels,
        "predictionHeld": all(
            v["twoOrMore"]["latest"]["gain"] > 0 for v in panels.values()
        ),
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), indent=2, sort_keys=True, allow_nan=False))
