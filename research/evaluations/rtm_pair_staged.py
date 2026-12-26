"""R883/884. Spend the same two checks per block at once or after two observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_balanced as panel
import rtm_pair_intervene as choice
import rtm_pair_resample as sim
import torch

ROOT, b, periods = choice.ROOT, choice.b, choice.periods
DIRECT = ("uniform", "uncertainty", "value", "recent")


def top(z):
    tied = np.abs(z - z.max(-1, keepdims=True)) <= 1e-12
    return tied / tied.sum(-1, keepdims=True)


def staged(first, second):
    assert first.shape == second.shape and first.shape[-1] == 8
    assert np.isfinite(first).all() and np.isfinite(second).all()
    early = top(first)
    late = np.zeros_like(early)
    for i in range(8):
        candidates = second.astype(float, copy=True)
        candidates[..., i] = -np.inf
        late += early[..., i : i + 1] * top(candidates)
    np.testing.assert_allclose(late.sum(-1), 1, rtol=0, atol=1e-12)
    assert (late + early <= 1 + 1e-12).all()
    return early, late


def losses(scores, base, full):
    # Last two axes are environment and request. Allocate independently within each block.
    change = full - base
    out = {"none": base.mean(-1)}
    for k, v in scores.items():
        assert v.shape == base.shape[:-1] + (2,)
        first, second = np.moveaxis(v.reshape(*v.shape[:-2], -1, 8, 2), -1, 0)
        now = panel.top_two(first).reshape(v.shape[:-1])
        early, late = staged(first, second)
        out[k] = out["none"] + now * change.mean(-1)
        out[k + "Staged"] = (
            out["none"]
            + early.reshape(now.shape) * change.mean(-1)
            + late.reshape(now.shape) * change[..., 1:].sum(-1) / 8
        )
    return out


def recover():
    report = json.loads((ROOT / "rtm-autoresearch-877-periods.json").read_bytes())
    source = b.fresh.read(ROOT / "rtm-autoresearch-877-inputs.json.gz")
    assert periods.signed.digest(source) == report["inputDigest"]
    pred = periods.audit.controls(source["sets"], symmetric=False)
    for model in choice.MODELS:
        path = ROOT / f"rtm-autoresearch-877-{model}.json.gz"
        assert b.decoder.sha256_file(path) == report["models"][model]["sha256"]
        proof = b.fresh.read(path)
        assert proof["inputs"] == report["inputDigest"]
        p = proof["predictions"]
        pred[model] = np.array(p["anchored"])
        pred["base"] = np.array(p["base"])
        np.testing.assert_array_equal(p["base"], p["removed"])
    archive = b.fresh.read(ROOT / "rtm-autoresearch-840-inputs.json.gz")["sets"][4:]
    rows = archive + periods.signed.published()[0]["batch"]["sets"]
    return {k: v.reshape(2, 128, 8)[..., :2] for k, v in pred.items()}, np.array(
        [r["novel"] for r in rows], bool
    ).reshape(2, 128)


def check(out):
    original = json.loads((ROOT / "rtm-autoresearch-880-intervene.json").read_bytes())
    for i, k in enumerate(("827", "848")):
        scores = original["panels"][k]["brier"]
        for name, v in out.items():
            if not name.endswith("Staged"):
                np.testing.assert_allclose(v[i].mean(), scores[name], rtol=0, atol=1e-12)


def assess(errors, novel, backbones=choice.MODELS):
    brier = {k: float(v.mean()) for k, v in errors.items()}
    results = {}
    for m in backbones:
        loss = errors[m + "Staged"]
        controls = [k + s for k in (*DIRECT, "linear", "bilinear") for s in ("", "Staged")] + [m]
        gain = {k: float((errors[k] - loss).mean()) for k in controls}
        delta = errors["valueStaged"] - loss
        bounds = choice.selection.audit.bootstrap(delta.reshape(4, 4, 8).mean(-1))
        unseen = float(delta[novel].mean())
        no = float((errors["none"] - loss).mean())
        results[m] = {
            "gain": gain,
            "vsNone": no,
            "bounds": bounds,
            "novel": unseen,
            "pass": no >= 0.001 and min(gain.values()) >= 0.0005 and bounds[0] > 0 and unseen >= 0,
        }
    return {"brier": brier, "models": results}


def report():
    _, truth, _, _, x, y = choice.worlds.data()
    pred, novel = recover()
    scores = choice.scores(x[..., :2, :], pred)
    _, off, on, p = choice.decode(x)
    full = np.where(truth[..., None], on, off)
    out = losses(scores, (p - y) ** 2, (full - y) ** 2)
    check(out)
    panels = {k: assess({s: v[i] for s, v in out.items()}, novel[i]) for i, k in enumerate(("827", "848"))}
    return {
        "run": 883,
        "newTargets": 0,
        "heldTargets": 2048,
        "simulatedNotices": True,
        "panels": panels,
        "pass": all(m["pass"] for a in panels.values() for m in a["models"].values()),
    }


def replay(mass, truth, obs, y):
    old = periods.OLD.T[obs[..., 0]]
    now = periods.CURRENT.T[obs[..., 1]]
    signal = sim.LIKELIHOOD[obs[..., 2:] @ np.array([4, 2, 1])]
    weights = mass.sum(-1)
    off, on = np.moveaxis(mass[..., 1] / weights, -1, 0)

    def updated(w):
        likelihood = np.einsum("...w,...wi->...i", w, signal)
        u = weights * likelihood[..., None, :]
        return u[..., 1] / u.sum(-1)

    r = updated(old * now)
    p = off + r * (on - off)
    full = np.where(truth[..., None], on, off)
    unc = (r * (1 - r))[..., :2]
    scores = {
        "uniform": np.zeros_like(unc),
        "uncertainty": unc,
        "value": unc * (on - off)[..., :2] ** 2,
        "recent": np.abs(((updated(old) - r) * (on - off))[..., :2]),
    }
    return losses(scores, (p - y) ** 2, (full - y) ** 2)


def resample(path):
    mass, truth, obs, _, _, y = choice.worlds.data()
    original = replay(mass, truth, obs, y)
    check(original)
    first = json.loads((ROOT / "rtm-autoresearch-883-staged.json").read_bytes())
    for i, tag in enumerate(("827", "848")):
        for name, v in original.items():
            np.testing.assert_allclose(v[i].mean(), first["panels"][tag]["brier"][name], rtol=0, atol=1e-12)
    draws = sim.generate(truth)
    values = {k: np.empty((sim.N, 2)) for k in original}
    for i in range(0, sim.N, 32):
        batch = replay(mass, truth, draws[i : i + 32], y)
        for k, v in batch.items():
            values[k][i : i + 32] = v.mean(-1)
    prior = b.fresh.read(ROOT / "rtm-autoresearch-879-losses.json.gz")
    np.testing.assert_allclose(values["none"], prior["losses"]["adapt"], rtol=0, atol=1e-12)
    raw = {k: v.tolist() for k, v in values.items()}
    panels = {}
    for i, tag in enumerate(("827", "848")):
        comp = {}
        for k in DIRECT:
            delta = values[k][:, i] - values[k + "Staged"][:, i]
            comp[k] = sim.summary(delta) | {"win": float((delta > 0).mean())}
        panels[tag] = {
            "brier": {k: float(v[:, i].mean()) for k, v in values.items()},
            "gain": comp,
            "pass": comp["value"]["mean"] >= 0.0001 and comp["value"]["win"] >= 0.6,
        }
    if path:
        b.fresh.write(path, raw)
    else:
        assert raw == b.fresh.read(ROOT / "rtm-autoresearch-884-losses.json.gz")
    return {
        "run": 884,
        "newTargets": 0,
        "heldTargets": 2048,
        "simulatedNotices": True,
        "draws": sim.N,
        "digest": periods.signed.digest(raw),
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resample", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    b.decoder.print_report(resample(args.output) if args.resample else report())
