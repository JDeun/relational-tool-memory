"""R5524. Learn to move with the difference between two refreshed probabilities."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_directional as m
import rtm_carry_online_budget_confirmation_mean_audit as audit
import torch

from research.runtime.rtm_protected_proposal import project_revision

g, r = m.g, m.r
LOCK = "808530f35e57bfa7bdd1648337b18bff50f251a8157ae4692d1b0a4801361411"
REG = "8b80ff7f5fcd8b5e0b820527b09fda02603a9b01"
DEST = r.source.ROOT / "rtm-autoresearch-5524-confirmation-span.json"
NAMES = (
    *r.NAMES,
    "reference",
    "long",
    "short",
    "equal",
    "posterior",
    "restricted",
    "anchor",
    "first",
)


def span(a, u, v, amount):
    a, u, v, amount = map(np.asarray, (a, u, v, amount))
    if not all(np.isfinite(x).all() for x in (a, u, v, amount)):
        raise ValueError("Nonfinite duration input")
    if not all(((x >= -1e-10) & (x <= 1 + 1e-10)).all() for x in (a, u, v)):
        raise ValueError("Invalid probability")
    lo = np.minimum(a, np.minimum(u, v))
    hi = np.maximum(a, np.maximum(u, v))
    z = a + (v - u) * amount
    return np.clip(z, lo, hi), np.clip(z, 0, 1)


def blend(u, v, log):
    if not np.isfinite(log).all():
        raise ValueError("Invalid evidence")
    post = np.exp(-np.logaddexp(0, -log))
    return (1 - post) * u + post * v


class Study(g.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
        self.escape = np.zeros((4, 2, 2, 8, 5))

    def __call__(self, i, t, d, *args):
        self.log = d["log"]
        return super().__call__(i, t, d, *args)

    def action(self, at, first, q, direct, bd, u, v):
        return torch.from_numpy(v - u), (g.reference(q, direct, bd), u, v)

    def predictions(self, coeff, choices, at, first, w, cur, context):
        c, u, v = context
        a = at.numpy()
        forecasts = []
        for j, design in enumerate(choices):
            x, z = span(a, u, v, (design @ coeff[j]).numpy())
            if j == 0:
                restricted = project_revision(c, z, u, v)
            forecasts.append(x)
        assert j == 5 and not design[..., 58:].any()
        forecasts.append(span(a, u, v, (design @ coeff[0]).numpy())[0])
        forecasts.extend(
            (c, u, v, (u + v) / 2, blend(u, v, self.log), restricted, a, first.numpy())
        )
        return np.stack(np.broadcast_arrays(*forecasts))

    def measure(self, i, t, forecasts, p, y, u, v, w, sel):
        super().measure(i, t, forecasts, p, y, u, v, w, sel)
        x, c, a = forecasts[0], forecasts[7], forecasts[-2]
        clipped = project_revision(c, x, u, v)
        changed = abs(x - clipped) > 1e-12
        gain = (x - p) * (2 * y - x - p)
        lift = (x - a) * (2 * y - x - a)
        effect = (x - clipped) * (2 * y - x - clipped)
        detail = np.stack(
            (
                np.ones_like(x),
                changed,
                changed * gain,
                changed * lift,
                changed * effect,
            ),
            axis=-1,
        )
        self.escape[i, t] += sel[:8] @ np.einsum("urn,rnd->und", w, detail)

    def finish(self, labs, ref):
        result = super().finish(labs, ref)
        del result["counts"]
        blocks = self.escape.reshape(4, 2, 2, 2, 4, 5).transpose(0, 3, 1, 2, 4, 5) / (
            32 * 64
        )
        result["outsideBlocks"] = blocks.tolist()
        result["outside"] = blocks.mean((0, 1, 2, 3, 4)).tolist()
        for name in ("blocks", "guards"):
            c = np.asarray(ref[name])[..., 5, 1]
            err = float(abs(np.asarray(result[name])[..., 7] - c).max())
            assert err < 1e-12
            result["errors"][name + "Reference"] = err
        return result


def report(root):
    assert r.source.sha(audit.DEST) == LOCK
    assert (
        r.source.sha(m.DEST)
        == json.loads(audit.DEST.read_text())["source"]
        == audit.LOCK
    )
    old = json.loads(m.DEST.read_text())
    results, beta, ref = g.evaluate(root, Study)
    for name, x in results.items():
        x["previous"] = old[name]["means"][0]
        x["pass"] = x["pass"] and x["means"][0] > x["previous"]
        for key in ("blocks", "guards"):
            target = np.asarray(old[name][key])[..., [7, -2]]
            actual = np.asarray(x[key])[..., [7, -2]]
            err = float(abs(target - actual).max())
            assert err < 1e-12
            x["errors"][key + "Prior"] = err
    return {
        "run": 5524,
        "registration": REG,
        "source": LOCK,
        "direct": g.DIRECT,
        "anchor": g.LOCK,
        "names": NAMES,
        "views": r.VIEWS,
        "beta": beta.tolist(),
        "betaTransfer": beta.mean(0).tolist(),
        "axes": {
            "blocks": "panel environment schedule error family name",
            "guards": "environment schedule error window name",
            "beta": "excludedPanel view feature",
            "outsideBlocks": "panel environment schedule error family metric",
            "outside": "mass escaped firstGain anchorGain reprojectedGain",
        },
        "windows": ref["windows"],
        "pass": all(v["pass"] for v in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(parser.parse_args().root)
    r.pool.prev.cache.write(DEST, result)
    print(result["pass"])
