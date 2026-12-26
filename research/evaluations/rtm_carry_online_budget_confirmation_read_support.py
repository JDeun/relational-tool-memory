"""R5560. Change only the contribution of refreshed reads under sequential support."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_support_audit as audit
import torch

from research.runtime.rtm_support_read import modulate, retention

s = audit.check
m = s.m
source = m.source
REG = audit.REG
LOCK = "4dd2f23b54e6cc5fb6ddd19a17f262045f0f799b9e6de6d94f68c3c3ee47c770"
DEST = source.ROOT / "rtm-autoresearch-5560-confirmation-read-support.json"
MODES = ("attenuate", "reverse", "binary", "original", "full")
NAMES = tuple(f"{mode}.{name}" for mode in MODES for name in m.NAMES[:9]) + m.NAMES[9:]
METRICS = (
    "mass",
    "weight",
    "affected",
    "movement",
    "vsFull",
    "vsDisabled",
    "vsCoefficients",
)


def weights(trace):
    if (
        trace.ndim != 2
        or trace.shape[-1] != 4
        or not np.isin(trace[:, 1], (0, 1)).all()
    ):
        raise ValueError("Invalid support trace")
    z, paused = map(torch.from_numpy, trace[:, :2].T)
    return (
        retention(z),
        retention(-z),
        1 - paused,
        torch.zeros_like(z),
        torch.ones_like(z),
    )


def decisions(choices, coeff, a, p, v, w):
    rows = []
    for j, weight in enumerate(w):
        group = []
        for i, x in enumerate(choices):
            z = modulate(x, weight)
            if j == 4:
                assert torch.equal(x, z)
            if i == 5:
                assert not z[..., 59:].any()
            group.append(z)
        act, rates = m.predictions(group, coeff, a, p, v)
        if j == 0:
            policy = rates
        else:
            np.testing.assert_array_equal(act[[5, 7]], rows[0][[5, 7]])
        rows.append(act[:9])
    return np.concatenate([*rows, act[9:]]), policy


class Study(s.hzn.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.beta = self.beta[:, 0]
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
        self.info = np.zeros((4, 256, len(METRICS)))

    def __call__(self, i, t, d, *args):
        if t == 0:
            self.trace, _ = s.panel(i + 4 * self.new)
        h, b, k = d["index"]
        self.w = weights(self.trace[t, h, b, k])
        return super().__call__(i, t, d, *args)

    def forecast(self, choices, coeff, a, p, mt):
        return decisions(list(choices), coeff, a, p, mt, self.w)

    def record(self, i, t, d, active, pred, rates, y, w, sel):
        h = d["index"][0]
        wt = self.w[0].numpy()
        x, full = pred[0], pred[36]
        features = np.stack(
            np.broadcast_arrays(
                np.ones_like(x),
                wt,
                abs(x - full) > 1e-12,
                abs(x - full),
                *((x - z) * (2 * y - x - z) for z in (full, pred[7], pred[2])),
            )
        )
        detail = np.einsum("urn,lrn->ln", w, features) / (4 * 64)
        for c, row in enumerate(detail):
            self.info[i, :, c] += np.bincount(h, weights=row, minlength=256)

    def finalize(self, labs, anchor, refs):
        result = m.g.Study.finish(self, labs, anchor)
        del result["counts"]
        for key in ("blocks", "guards"):
            err = float(
                abs(np.asarray(result[key])[..., 36:] - np.asarray(refs[0][key])).max()
            )
            assert err < 1e-12
            result["errors"][key + "R5555"] = err
        means = np.asarray(result["means"])
        total = self.info.mean((0, 1))
        np.testing.assert_allclose(
            total[4:], means[0] - means[[36, 7, 2]], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            total[0], refs[0]["rateMass"] / (4 * 256 * 64 * 4), rtol=0, atol=1e-12
        )
        result["histories"] = self.info.tolist()
        result["total"] = total.tolist()
        return result


def report(root):
    assert source.sha(audit.DEST) == LOCK and source.sha(s.DEST) == audit.LOCK
    ref = json.loads(audit.DEST.read_text())
    assert (
        ref["source"] == audit.LOCK
        and ref["registration"] == REG
        and max(ref["errors"]) < 1e-10
    )
    prior = json.loads(s.DEST.read_text())
    digest, refs = s.proj.references()
    assert (
        source.sha(s.proj.DEST) == s.LOCK
        and digest == json.loads(s.proj.DEST.read_text())["sources"]
    )
    results = s.proj.replay(root, refs, Study)
    for name, x in results.items():
        y = x["means"]
        prev = prior[name]
        peak = max(max(y[1:]), max(prev["means"]), prev["thresholdExcludingTarget"])
        x["thresholdExcludingTarget"] = peak
        x["pass"] = bool(x["pass"] and y[0] > peak)
        x["prediction"] = [y[0] > prev["means"][0], y[0] > y[36], y[0] > y[3]]
    return {
        "run": 5560,
        "registration": REG,
        "source": LOCK,
        "names": NAMES,
        "metrics": METRICS,
        "windows": prior["windows"],
        "axes": {
            "blocks": prior["axes"]["blocks"],
            "guards": prior["axes"]["guards"],
            "histories": "panel history metric",
        },
        "pass": all(v["pass"] for v in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(p.parse_args().root)
    s.r.pool.prev.cache.write(DEST, result)
    print(result["pass"])
