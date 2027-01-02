"""R5586. Evaluate a hindsight ceiling separately from causal reversion forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_temporal_trust as s
import torch

REG = "cc4835a96501a0ec81b3a3f6e1172ecefcf98627"
LOCK = "d3e791062c68b7c14627c064f8c9ef761f4c4dcc2e387d011674e0fb4fa5a4c2"
META = "816c874af71dfc6a82dfbe171b16c7f823ac26a4f08893aa2852769d2d17fbbc"
DEST = s.source.ROOT / "rtm-autoresearch-5586-confirmation-temporal-bound.json"
NAMES = ("hindsight", *s.NAMES[:3], "rawDelta", "rawDeltaUnit", *s.NAMES[5:])
FLOOR = 39.24562571581676e-6
FIELDS = (
    "eligible",
    "helps",
    "hurts",
    "equal",
    "potential",
    "loss",
    "hiddenRate",
    "hiddenGain",
    "hiddenLoss",
    "rateHelps",
    "rateHurts",
    "rateEqual",
)


def designs(common, features):
    # The records view is [first, later, later-first], each [experience, relation].
    records = features[-1]
    if records.shape[-1] != 48 or not torch.equal(
        records[..., 32:], records[..., 16:32] - records[..., :16]
    ):
        raise ValueError("Need raw paired records and their exact difference")
    rel = records[..., 40:]
    return s.trust.designs(
        common, (*features[:3], rel, s.trust.normalize(rel), *features[5:])
    )


def bound(a, p, y, keep):
    if (
        a.ndim != 2
        or p.shape != a.shape[1:]
        or y.shape != p.shape
        or keep.shape != p.shape
        or keep.dtype != np.bool_
        or not np.isin(y, [0, 1]).all()
        or any(not ((v >= 0) & (v <= 1)).all() for v in (a, p))
    ):
        raise ValueError("Expected binary labels and probability endpoints")
    gain = (p - a) * (2 * y - p - a)
    top = np.where(keep & (gain > 0), p, a)
    np.testing.assert_allclose(
        (a - y) ** 2 - (top - y) ** 2,
        np.where(keep, gain.clip(min=0), 0),
        atol=1e-14,
        rtol=0,
    )
    return top, gain[:, keep]


class Study(s.Study):
    designs = staticmethod(designs)

    def __init__(self, *args):
        super().__init__(*args)
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
        self.rows = np.zeros((4, 256, len(FIELDS)))

    def score(self, i, t, pred, rates, keep, h, p, y, u, v, w, sel):
        a = pred[-2]
        top, gain = bound(a, p, y, keep)
        assert (w >= 0).all() and (sel >= 0).all()
        assert ((pred[:-1] - y) ** 2 >= (top - y) ** 2 - 1e-12).all()
        self.measure(i, t, np.concatenate((top[None], pred)), p, y, u, v, w, sel)
        r = rates[0]
        hidden = pred[0][:, keep]
        d = (hidden - a[:, keep]) * (2 * y[keep] - hidden - a[:, keep])
        win, lose, tie = gain > 0, gain < 0, gain == 0
        items = np.stack(
            [
                np.ones_like(r),
                win,
                lose,
                tie,
                gain.clip(min=0),
                (-gain).clip(min=0),
                r,
                d.clip(min=0),
                (-d).clip(min=0),
                r * win,
                r * lose,
                r * tie,
            ]
        )
        rows = np.einsum("urn,lrn->nl", w[:, :, keep], items) / (4 * 64)
        np.add.at(self.rows[i], h[keep], rows)

    def finish(self, labs, ref):
        result = s.g.Study.finish(self, labs, ref)
        for key in ("pass", "counts"):
            del result[key]
        rows = self.rows.reshape(-1, len(FIELDS))
        z = dict(zip(FIELDS, rows.mean(0).tolist(), strict=True))
        y = np.array(result["means"])
        np.testing.assert_allclose(
            [
                z["eligible"],
                z["hiddenRate"],
                z["potential"],
                z["potential"] - z["loss"],
                z["hiddenGain"] - z["hiddenLoss"],
            ],
            [
                z["helps"] + z["hurts"] + z["equal"],
                z["rateHelps"] + z["rateHurts"] + z["rateEqual"],
                y[0] - y[-2],
                y[-3] - y[-2],
                y[1] - y[-2],
            ],
            atol=1e-12,
            rtol=0,
        )
        pos = rows[:, FIELDS.index("potential")]
        result["opportunity"] = z
        result["histories"] = self.rows.tolist()
        result["positiveHistories"] = int((pos > 0).sum())
        result["topTenShare"] = (
            float(np.sort(pos)[-10:].sum() / pos.sum()) if pos.sum() else None
        )
        for key in ("blocks", "guards"):
            x = np.array(result[key])
            assert (x[..., 0:1] >= x[..., 1:-1] - 1e-12).all()
        return result


@torch.no_grad()
def report(root):
    assert s.source.sha(s.DEST) == LOCK and s.source.sha(s.META) == META
    old = json.loads(s.DEST.read_text())
    assert tuple(old["names"]) == s.NAMES and old["source"] == META
    results, beta, parent = s.g.evaluate(root, Study, fit=s.solve)
    same = [k for k, n in enumerate(s.NAMES) if n in NAMES]
    indices = [NAMES.index(s.NAMES[k]) for k in same]
    np.testing.assert_allclose(
        beta[:, [0, 1, 2, 5, 6, 7]],
        np.array(old["beta"])[:, [0, 1, 2, 5, 6, 7]],
        atol=1e-12,
        rtol=0,
    )
    for key, v in results.items():
        prev = old[key]
        for name in ("blocks", "guards"):
            err = float(
                np.max(
                    abs(
                        np.array(v[name])[..., indices]
                        - np.array(prev[name])[..., same]
                    )
                )
            )
            assert err < 1e-12
            v["errors"][name + "R5585"] = err
        np.testing.assert_allclose(
            v["opportunity"]["eligible"], sum(prev["mass"]), atol=1e-12, rtol=0
        )
        threshold = max(FLOOR, prev["thresholdExcludingTarget"], max(prev["means"]))
        v["required"] = threshold
        v["ceilingClears"] = bool(v["means"][0] > threshold and not v["harm"][0])
    return {
        "run": 5586,
        "registration": REG,
        "source": LOCK,
        "names": NAMES,
        "diagnosticOnly": ["hindsight"],
        "betaNames": NAMES[1:9],
        "beta": beta.tolist(),
        "penalty": s.r.base.PENALTY,
        "windows": parent["windows"],
        "fields": FIELDS,
        "axes": {
            "histories": "panel history field, unconditional weights per history",
            "beta": "excludedPanel betaName feature",
            "opportunity": "unconditional averages vs anchor; losses as positive magnitudes",
            "means": "Brier improvement vs first, unscaled",
        },
        "feasibleWithHindsight": all(v["ceilingClears"] for v in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    doc = report(p.parse_args().root)
    s.r.pool.prev.cache.write(DEST, doc)
    print(doc["feasibleWithHindsight"])
