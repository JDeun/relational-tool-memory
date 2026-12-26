"""R2755. Reanalyse previously scored histories with fixed training means."""

import json

import numpy as np
import rtm_carry_online_current_boundary_trial as trial
import rtm_carry_online_current_pool_training_average as control
import torch

frozen = trial.frozen
seal = trial.seal
MEANS = "b1b29c6b40f64eeeb76ae5ecac4dac711d94bb2f6bcfa9fb17699fae609d9489"
RESULT = seal.SEAL.with_name("rtm-autoresearch-2739-boundary.json")
LOCK = "61ca31d6a9e386beeae6c5a37f70d503329bc457197d22e7f5e04198c51d0f81"
KEYS = ("global", "time", "response")


def predict(doc, summary):
    with np.load(frozen.read.PATH) as f:
        scores = {
            "neutral": f["neutral_internal"],
            "main": f["scores"][list(f["names"]).index("internal")],
        }
    with np.load(frozen.source.PATH) as f:
        bits = f["x"][..., 1, 3]
    with np.load(frozen.data.PATH) as f:
        b, steps, flips, verified = f["base"], f["steps"], f["flips"], f["verified"]
    with np.load(frozen.regimes.PATH) as f:
        stats = f["stats"]
    with np.load(frozen.source.WEIGHTS) as m, np.load(frozen.read.alt.PATH) as n:
        theta = {"main": m["internal_theta"], "neutral": n["neutral_internal_theta"]}
    for t, sch in enumerate(frozen.SCHEDULES):
        stop = doc["stop"][t]
        h, p = np.indices(stop.shape)
        idx = h, p, stop
        chosen = doc["choices"][t]
        wrong = (flips >> chosen) & 1
        np.testing.assert_array_equal(wrong, bits[idx])
        columns, f, active = frozen.fit.train.features(
            b, verified[h, p, chosen], steps[h, stop], stop, wrong
        )
        design = frozen.fit.joint.traces.features(columns, f - b, True)
        pair = frozen.fit.inputs(b, f, stats[idx])
        ref = dict(zip(frozen.NAMES, doc["forecast"][t], strict=True))
        for label, name, off in (
            ("main", "internal", "relationOff"),
            ("neutral", "neutral", "neutralOff"),
        ):
            s = scores[label][idx]
            m = summary[label]
            raw = {"internal": s, "off": np.zeros_like(s)}
            for k, v in zip(
                KEYS,
                (
                    np.array(m["mean"]),
                    np.array(m["time"])[stop],
                    np.array(m["conditional"])[wrong, stop],
                ),
                strict=True,
            ):
                raw[k] = np.arctanh(np.broadcast_to(v, s.shape).copy())
            pred = {}
            for k, value in raw.items():
                y, a = frozen.policy.predict(value, theta[label], design, pair)
                pred[k] = np.where(active, y, b)
                assert np.isfinite(pred[k]).all()
                n, err = frozen.audit.audit(
                    np.where(active[..., None], a, 0), steps, flips
                )
                assert n > 0 and err < 1e-10
            for k, target in (("internal", name), ("off", off)):
                np.testing.assert_allclose(pred[k], ref[target], atol=1e-12, rtol=0)
            n, err = frozen.audit.audit(np.stack(list(pred.values()), -1), steps, flips)
            assert n > 0 and err < 1e-10
            yield sch, label, pred


def report():
    assert seal.sha(RESULT) == LOCK
    items, key, doc = seal.load()
    ref = json.loads(RESULT.read_text())
    assert key == ref["seal"]
    _, summary = control.methods(MEANS)
    forecasts = list(predict(doc, summary))
    truth = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        assert seal.sha(path) == ref["sources"][str(v)]["sha256"]
        truth.append(trial.decode(item, seal.panel.b.fresh.read(path), key))
    y, phase = [np.concatenate(a) for a in zip(*truth, strict=True)]
    matched = np.array([e["matched"] for e in items], bool).reshape(256)
    values, draws, parts = {}, {}, {}
    for i, env in enumerate(("usual", "shifted")):
        sample = trial.draws(seal.SEEDS[i])
        idx = slice(128 * i, 128 * (i + 1))
        for sch, label, pred in forecasts:
            risk = {
                k: np.average((v[idx] - y[idx, None, :]) ** 2, axis=1, weights=trial.W)
                for k, v in pred.items()
            }
            for phase_name, mask in (
                ("all", np.ones_like(y[idx], bool)),
                ("matchedReturn", (phase[idx] == 3) & matched[idx, None]),
            ):
                prefix = f"{env}/{sch}/{label}/{phase_name}"
                total = risk["off"] - risk["internal"]
                common = risk["off"] - risk["global"]
                specific = risk["global"] - risk["internal"]
                np.testing.assert_allclose(common + specific, total, atol=1e-14, rtol=0)
                parts[prefix] = {
                    k: float(v[mask].mean())
                    for k, v in (
                        ("total", total),
                        ("common", common),
                        ("specific", specific),
                    )
                }
                name, off = (
                    ("internal", "relationOff")
                    if label == "main"
                    else ("neutral", "neutralOff")
                )
                prev = ref["rows"][env][sch]["candidates"][name]["gains"][off][
                    phase_name
                ]
                assert abs(prev["mean"] - parts[prefix]["total"]) < 1e-12
                for k in KEYS:
                    r, q = trial.effect(risk[k] - risk["internal"], mask, sample)
                    assert q is not None and np.ptp(q) > 0
                    values[prefix + "/" + k] = r
                    draws[prefix + "/" + k] = q
    assert len(values) == 48
    critical, low = trial.simultaneous.simultaneous(
        np.array([v["mean"] for v in values.values()]),
        np.column_stack(list(draws.values())),
    )
    for v, lo in zip(values.values(), low, strict=True):
        v["lower"] = float(lo)
    return {
        "run": 2755,
        "source": LOCK,
        "training": MEANS,
        "parts": parts,
        "rows": values,
        "critical": critical,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
