"""R2920–2924. Retrospective limits of the registered conditional gate on fresh trials."""

import json
import sys

import numpy as np
import rtm_carry_online_current_confirmed_trial as trial
import rtm_carry_online_current_pool_response_shrink as shrink
import torch

seal = trial.seal
limits = shrink.bounds
STAGES = limits.KEYS[1:5]


def summarize(rows):
    spans = []
    misses = {k: [] for k in STAGES}
    for key, v in rows.items():
        if key.endswith("/all"):
            continue
        spans.append(v["span"])
        for k in STAGES:
            if v["means"][k] < -1e-13:
                misses[k].append(key)
    assert len(spans) == 20 and not misses["active"]
    return {"impossible": misses, "intersection": shrink.intersect(spans)}


def material(locks):
    assert len(locks) == 2
    out = []
    for name, lock in zip(("2898-confirmed", "2912-attenuation"), locks, strict=True):
        path = seal.SEAL.with_name(f"rtm-autoresearch-{name}.json")
        assert seal.sha(path) == lock
        out.append(json.loads(path.read_text()))
    ref, aux = out
    entries, key, doc = seal.load()
    assert ref["seal"] == aux["seal"] == key and ref["sources"] == aux["sources"]
    labels = []
    for item in entries:
        v = item["version"]
        path = seal.target(v)
        assert seal.sha(path) == ref["sources"][str(v)]["sha256"]
        labels.append(trial.decode(item, seal.panel.b.fresh.read(path), key))
    y, phase = [np.concatenate(a) for a in zip(*labels, strict=True)]
    matched = np.array([e["matched"] for e in entries], bool).reshape(256, 1)
    novel = np.array([e["data"]["novel"] for e in entries], bool).reshape(256, 1)
    masks = (
        np.ones_like(phase, bool),
        matched & (phase == 3),
        phase == 1,
        phase == 2,
        phase == 4,
        np.broadcast_to(novel, phase.shape),
    )
    with np.load(seal.frozen.data.PATH) as f:
        steps, flips = f["steps"], f["flips"]
    return ref, aux, doc, y[:, None, :], masks, steps, flips


def reported(source, env, schedule, name, phase):
    z = source["rows"][env][schedule]["candidates"][name]
    if phase == "all":
        return z["gains"]["none"]["all"]["mean"]
    return z["protect"][phase]["mean"]


def report(locks):
    ref, aux, doc, y, masks, steps, flips = material(locks)
    results = {name: {} for name in seal.frozen.CANDIDATES}
    gaps = []
    h = np.arange(len(flips))[:, None]
    t = np.arange(64)
    seen = (t == steps[:, :, None]).any(1)[:, None, :]
    for i, schedule in enumerate(seal.frozen.SCHEDULES):
        base = dict(zip(trial.NAMES, doc["forecast"][i], strict=True))
        stop = doc["stop"][i]
        wrong = ((flips >> doc["choices"][i]) & 1).astype(bool)[..., None]
        active = t >= steps[h, stop, None] + 2
        live = (active & seen).cumsum(-1) > 0
        b, f = base["none"], base["full"]
        for name, rows in results.items():
            v = limits.contributions(y, b, f, base[name], wrong, live, active)
            a = shrink.curve(y, b, base[name], wrong & live)
            w = np.einsum("khpt,p->kht", np.concatenate([v, a]), trial.W)
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(j * 128, (j + 1) * 128)
                for phase, mask in zip(limits.PHASES, masks, strict=True):
                    assert mask[sl].any()
                    mean = w[:, sl][:, mask[sl]].mean(1)
                    c, l, q = mean[-3:]
                    assert abs(c - mean[0]) < 1e-13
                    gaps.append(abs(c - reported(ref, env, schedule, name, phase)))
                    if name == "0.8B":
                        for rate, variant in zip(
                            aux["rates"], ("common", "midpoint"), strict=True
                        ):
                            target = reported(aux, env, schedule, variant, phase)
                            gaps.append(abs(c + rate[0] * (l - rate[0] * q) - target))
                    rows[f"{env}/{schedule}/{phase}"] = {
                        "means": dict(
                            zip(limits.KEYS, mean[:-3].tolist(), strict=True)
                        ),
                        "span": shrink.feasible(c, l, q),
                        "linear": l,
                        "penalty": q,
                        "count": int(mask[sl].sum()),
                    }
    assert len(gaps) == 144 and max(gaps) < 1e-13
    return {
        "run": 2924,
        "locks": locks,
        "rows": results,
        "comparisonCount": len(gaps),
        "maxError": max(gaps),
        "limits": {k: summarize(v) for k, v in results.items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1:]), sort_keys=True, indent=2, allow_nan=False))
