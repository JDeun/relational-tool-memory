"""R1796. Separate event-specific attenuation from shrinking every observation."""

import json

import numpy as np
import rtm_trust_receipt_tool_score as score
import torch

tool = score.tool
data = tool.data
SOURCE = "adb60cb560f551cfa36d514389677c3e4d381e81c2d37cdb4ee0589e63f64834"


def mean_event(x, e):
    return ((1 - e) * x[0] + e * x[1]).mean(-1)


def other(x, e):
    v = mean_event(x, e)
    assert len(v) > 1
    return ((v.sum() - v) / (len(v) - 1))[:, None]


def analyze(a, m, y, w, e):
    assert a.shape == m.shape == w.shape == (2, *y.shape)
    d = m - a
    err = a - y
    first = other(w, e)
    second = other(w**2, e)
    random = mean_event(err**2 + 2 * err * d * first + d**2 * second, e).mean()
    h = mean_event(d**2, e).mean()
    g = mean_event(err * d, e).mean()
    best = np.clip(-g / h, 0.0, 1.0) if h else 0.0
    constant = score.loss(a + best * d, y, e).mean()
    actual = score.loss(a + w * d, y, e).mean()
    use = score.loss(a, y, e).mean()
    omit = score.loss(m, y, e).mean()
    assert constant <= min(use, omit) + 1e-12
    return {
        "actual": float(actual),
        "use": float(use),
        "omit": float(omit),
        "other": float(random),
        "vsOther": float(random - actual),
        "constant": float(constant),
        "bestWeight": float(best),
        "vsConstant": float(constant - actual),
    }


def report():
    path = data.root / "rtm-autoresearch-1795-tools.json"
    assert data.seal.sha(path) == SOURCE
    ref = json.loads(path.read_text())
    assert data.seal.sha(tool.PATH) == ref["source"]
    predictions = tool.prepare()
    panels = {}
    with (
        np.load(data.PATH, allow_pickle=False) as f,
        np.load(tool.trial.PATH, allow_pickle=False) as g,
        np.load(tool.PATH, allow_pickle=False) as stored,
    ):
        for i, key in enumerate(tool.KEYS):
            y, matched = score.targets(key, f)
            np.testing.assert_array_equal(stored[key], predictions[key])
            for phase, start in (("usual", 0), ("shifted", 128)):
                name = key + "_" + phase
                panels[name] = {}
                for e, p in zip(tool.RATES, predictions[key], strict=True):
                    rows = ref["panels"][name][str(e)]["rows"]
                    values = {}
                    for match, field in ((True, "brier"), (False, "mismatchBrier")):
                        idx = (
                            np.flatnonzero(matched[start : start + 128] == match)
                            + start
                        )
                        assert len(idx) == 64
                        a, m = [p[tool.NAMES.index(k)][:, idx] for k in ("use", "omit")]
                        for k, r in (
                            ("internal", g["prob"][tool.NAMES.index("internal"), i]),
                            ("weight", f[key + "Weight"]),
                        ):
                            w = tool.attenuate(0.0, 1.0, r[:, idx], e)
                            np.testing.assert_allclose(
                                a + w * (m - a),
                                p[tool.NAMES.index(k)][:, idx],
                                atol=1e-12,
                                rtol=0,
                            )
                            result = analyze(a, m, y[idx], w, e)
                            for metric, method in (
                                ("use", "use"),
                                ("omit", "omit"),
                                ("actual", k),
                            ):
                                assert abs(result[metric] - rows[method][field]) < 1e-12
                            values[("matched_" if match else "mismatch_") + k] = result
                    panels[name][str(e)] = values
    primary = [p["0.1"]["matched_internal"] for p in panels.values()]
    return {
        "run": 1796,
        "source": SOURCE,
        "exploratory": True,
        "newTargets": 0,
        "panels": panels,
        "allBeatOther": all(x["vsOther"] > 0 for x in primary),
        "allBeatConstantByMargin": all(x["vsConstant"] >= 0.0005 for x in primary),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), allow_nan=False, sort_keys=True, indent=2))
