"""R823–824. Select which signed historical receipt to unmask."""

import json

import numpy as np
import rtm_pair_veto as veto
import torch

run, fit, b, ROOT = veto.run, veto.fit, veto.b, veto.ROOT
trial = run.trial
VERSIONS = ("803", "806", "820")


def instance(s, ordinal):
    n = s["group"] * trial.paired.PER_SCOPE + ordinal
    return run.digest([trial.domain(s["split"]), s["meta"]["name"], n])


def open_record(origin, current, ordinal):
    event = origin["events"][0] if ordinal == 0 else origin["donor"]
    name = f"pair-{ordinal}"
    expected = instance(origin, ordinal)
    assert event["event_id"] == name and event["expected_revision"] == ordinal + 2 and event["instance"] == expected
    gates = []
    for phase, version in (("before", trial.fixture.before), ("after", trial.fixture.after)):
        gate, _, values = trial.verified_pair(event[phase], origin["meta"], expected, name, version, None)
        assert all(mask == 15 for mask, _ in values)
        gates.append(gate)
    assert gates[0] == gates[1]
    return expected == instance(current, ordinal)


def sources(version):
    direction = fit.pair.direction
    study = {"803": direction.policy.run, "806": direction.test, "820": run.pilot}[version]
    suffix = "pair" if version == "820" else "notice"
    arc = b.fresh.read(ROOT / f"rtm-autoresearch-{version}-{suffix}-evidence.json.gz")
    ref = json.loads((ROOT / f"rtm-autoresearch-{version}-forecast-commitment.json").read_bytes())
    assert ref["commitment"] == arc["seal"] == run.digest(arc["sealed"])
    return study, arc["sealed"]


def receipts(study, sealed):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    flags = []
    with study.fresh_domains():
        for v in study.study.RUNS:
            trial.select_fixture(v)
            scopes = sealed["data"]["groups"][str(v)]
            lookup = {(s["split"], s["group"]): s for s in scopes}
            for s in scopes:
                assert s["meta"] == b.one.active.manifest(weights, s["split"], s["group"])
            for s in scopes:
                other = [lookup[s["split"], (s["group"] + shift) % 8] for shift in (3, 5)]
                # Enumerate the response table, but a decision exposes only one Boolean.
                actions = [[open_record(o, s, i) for o in (s, other[i])] for i in (0, 1)]
                flags.append([[actions[0][a], actions[1][c]] for a, c in fit.pair.PAIRS])
    return np.asarray(flags)


def loss_table(loss, novel):
    return {
        "early": float(loss.mean()),
        "first": float(loss[:, :, 0].mean()),
        "novel": float(loss[novel].mean()),
        "byPair": loss.mean((0, 2)).tolist(),
    }


def mix(loss, w):
    np.testing.assert_allclose(w.sum(-1), 1)
    assert np.all(w >= 0)
    return (loss * w[:, :, None, :]).sum(-1)


def tasks():
    table = {}
    ref = json.loads((ROOT / "rtm-autoresearch-822-veto.json").read_bytes())
    _, _, features, _ = fit.training()
    for idx, (version, raw, labels, novel) in enumerate(veto.panels()):
        assert VERSIONS[idx] == version
        study, sealed = sources(version)
        base, off, on, alloc = veto.candidates(raw[:, :, :8])
        flags = receipts(study, sealed)
        truth = flags[..., 0].astype(int) + 2 * flags[..., 1]
        np.testing.assert_array_equal(truth, np.broadcast_to(fit.pair.TRUTH, (32, 4)))
        y = labels[:, None, :8]
        errors = (np.where(flags[:, :, None, :], on, off) - y[..., None]) ** 2
        losses = {k: mix(errors, w) for k, w in alloc.items()}
        losses["none"] = (base - y) ** 2
        p, _, _ = fit.utility.internal.decode(raw[:, :, :8])
        actual = np.take_along_axis(p, truth[:, :, None, None], axis=-1)[..., 0]
        losses["both"] = (actual - y) ** 2
        for k, orig in (("value", "value"), ("none", "none"), ("veto", "force")):
            expected = ref["reports"][version]["scores"][orig]
            for field, val in loss_table(losses[k], novel).items():
                np.testing.assert_allclose(val, expected[field], rtol=0, atol=1e-12)
        hidden = {}
        for name, x in features.items():
            if version == "820":
                x = fit.states(sealed["models"][name], (2, 32, 4, 16, 16))
                arm = 0
            else:
                arm = idx
            hidden[name] = {k: v[arm, :, :, 0, :] for k, v in x.items()}
        table[version] = {
            "losses": losses,
            "errors": errors,
            "novel": novel,
            "raw": raw[:, :, 0, :],
            "hidden": hidden,
            "seal": run.digest(sealed),
        }
    return table


def compare(t, losses, arm):
    stats = {k: loss_table(v, t["novel"]) for k, v in losses.items()}
    gains = {k: v["early"] - stats[arm]["early"] for k, v in stats.items() if k not in ("both", arm)}
    novel = stats["none"]["novel"] - stats[arm]["novel"]
    required = ("uniform", "uncertainty") if arm == "value" else tuple(gains)
    return {
        "scores": stats,
        "gains": gains,
        "novel": novel,
        "pass": gains["none"] >= 0.001 and min(gains[k] for k in required) >= 0.0005 and novel >= 0,
    }


def selected(data, v, name):
    others = [d for key, d in data.items() if key != v]
    t = data[v]
    diff = np.concatenate([(d["errors"][..., 1] - d["errors"][..., 0]).mean(-1) for d in others])
    losses = t["losses"].copy()
    for k, fn in (
        ("linear", lambda d: d["raw"]),
        ("quadratic", lambda d: fit.lm.quadratic(d["raw"])),
        ("internalLinear", lambda d: d["hidden"][name]["aligned"]),
        ("internal", lambda d: fit.lm.quadratic(d["hidden"][name]["aligned"])),
        ("random", lambda d: fit.lm.quadratic(d["hidden"][name]["random"])),
    ):
        train = np.concatenate([fn(d) for d in others])
        held = fn(t)
        for label, x in [(k, held)] + ([("off", np.zeros_like(held))] if k == "internal" else []):
            delta = fit.utility.internal.ridge(train, diff[..., None], x)[..., 0]
            w = veto.choose(np.stack([delta, np.zeros_like(delta)], -1))
            losses[label] = mix(t["errors"], w)
    return compare(t, losses, "internal")


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = tasks()
    direct = {v: compare(t, t["losses"], "value") for v, t in data.items()}
    models = {name: {v: selected(data, v, name) for v in data} for name in fit.lm.infer.MODELS}
    b.decoder.print_report(
        {
            "runs": [823, 824],
            "newTargets": 0,
            "seals": {k: t["seal"] for k, t in data.items()},
            "direct": direct,
            "models": models,
            "directPass": all(r["pass"] for r in direct.values()),
            "internalPass": all(r["pass"] for m in models.values() for r in m.values()),
        }
    )
