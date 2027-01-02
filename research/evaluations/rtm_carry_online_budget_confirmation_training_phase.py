"""R5594. Estimate phase means on the training panels only."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_hypothesis_precision as precise
import torch

direction = precise.s
s = direction.s
write = s.s
REG = "7f05c9916c03c38b6c413218794d88bd8a54ca56"
SOURCE = "c20a92ede9b2189aa6cca22eea224c040e6efa3d7051f64bb0a58d5564d8a54f"
INDEX = (0, 2, 4, 5)
ARMS = tuple(s.VIEWS[j] for j in INDEX)
VARIANTS = (*(k + ".mass" for k in ARMS), *(k + ".phase" for k in ARMS), "fitPhase")
NAMES = (*VARIANTS, *s.NAMES)
DEST = s.prev.source.ROOT / "rtm-autoresearch-5594-confirmation-training-phase.json"


def tables():
    # Keep the excluded and contributing panels distinct for the training audit.
    return np.zeros((4, 4, 2, 2, len(INDEX), 6)), np.zeros((4, 4, 2, 5, 6))


def accumulate(stats, excluded, panel, base, extra, current, stage, x, a, y, w):
    if excluded == panel:
        raise ValueError("Cannot use excluded panel")
    weight = w.sum(0) / 4
    stats[0][excluded, panel] += direction.phase_totals(
        base[:, :, current], extra[:, :, current], stage, weight
    )
    delta = (x[..., 1:] - a[..., None]).reshape(-1, 5)
    residual = (y - a).ravel()
    for j in (0, 1):
        z = delta.T * (weight * (stage == j)).ravel()
        stats[1][excluded, panel, j, :, :5] += z @ delta
        stats[1][excluded, panel, j, :, 5] += z @ residual


def fit(stats):
    total, moments = stats
    if not (np.isfinite(total).all() and np.isfinite(moments).all()):
        raise ValueError("Nonfinite moments")
    diag = np.arange(4)
    assert not total[diag, diag].any() and not moments[diag, diag].any()
    if not np.array_equal(total.sum((2, 3, 4, 5)) > 0, ~np.eye(4, dtype=bool)):
        raise ValueError("Missing training panel")
    rows = []
    gaps = []
    for fold in range(4):
        mean, v, mu = direction.normalize(total[fold].sum(0))
        v[..., 0] += mu[..., 0] == 0
        np.testing.assert_allclose(v.sum(-1), 1, atol=1e-12, rtol=0)
        const = []
        for phase in moments[fold].sum(0):
            coeff, gap, _ = s.policy.solve(
                phase[:, :5], phase[:, 5][None], s.PENALTY, tol=1e-12
            )
            gaps.append(gap)
            const.append(coeff[0])
        rows.append(np.concatenate((v, mean, np.array(const)[:, None]), axis=1))
    return {
        "values": np.stack(rows),
        "gaps": gaps,
        "contribution": total.sum((3, 4, 5)),
    }


def select(base, extra, stage, table):
    if stage.dtype != np.bool_ or table.shape != (2, len(VARIANTS), 6):
        raise ValueError("Expected one prior for each phase")
    v = table[stage.astype(int)].transpose(1, 0, 2)[:, None]
    full = base + extra.sum(-1, keepdims=True) * v[: len(INDEX)]
    shared = np.broadcast_to(v[len(INDEX) :], (len(INDEX) + 1, *base.shape[1:]))
    out = np.concatenate((full, shared))
    if not (out >= 0).all():
        raise ValueError("Invalid mixture")
    np.testing.assert_allclose(out.sum(-1), 1, atol=1e-12, rtol=0)
    return out


def study_type(locked):
    class Study(write.Study):
        def __init__(self, *args):
            super().__init__(*args)
            self.stats = tables()
            self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
            self.usage = np.zeros((2, len(VARIANTS) + len(s.ARMS), 6))
            self.history = np.zeros((4, 256, len(NAMES)))

        def __call__(self, i, t, d, lab, streams, heads, values):
            if t == 0:
                self.data = s.prev.score.read(i + 4 * self.new)
            self.other = s.prev.alternatives(self.data, values, t, d)
            super().__call__(i, t, d, lab, streams, heads, values)

        def observe(
            self,
            i,
            t,
            fold,
            views,
            a,
            p,
            y,
            w,
            h,
            ids,
            reps,
            inverse,
            current,
            first,
            refresh,
            u,
            v,
            sel,
        ):
            beta = locked.mean(0) if self.new else locked[fold]
            base, extra = np.stack(
                [direction.split(views[n], beta[n]) for n in INDEX], axis=1
            )
            x = s.prev.actions(a, p, self.other)
            if self.beta is None:
                accumulate(
                    self.stats, fold, i, base, extra, current, refresh, x, a, y, w
                )
                return
            table = (
                self.beta["values"].mean(0) if self.new else self.beta["values"][fold]
            )
            stage = views[0][0, :, 5].astype(bool)
            np.testing.assert_array_equal(stage[current], refresh)
            events = select(base, extra, stage, table)
            original, active = s.decisions(
                list(s.transform(views)), beta, current, first
            )
            all_events = np.concatenate((events, original))
            err = float(
                abs(all_events - all_events[:, :, reps, :][:, :, inverse, :]).max()
            )
            self.errors[-1] = max(self.errors[-1], err)
            assert err < 1e-7
            weights = np.concatenate((events[:, :, current, :], active))
            pred = np.einsum("lrnk,rnk->lrn", weights, x)
            full = np.concatenate(
                (pred, np.stack(np.broadcast_arrays(*self.other, a, p)))
            )
            self.measure(i, t, full, p, y, u, v, w, sel)
            inc = (full - p) * (2 * y - p - full)
            np.add.at(self.history[i], h, np.einsum("urn,lrn->nl", w, inc) / (4 * 64))
            for k in (0, 1):
                self.usage[k] += np.einsum(
                    "rn,lrnk->lk", w.sum(0) * (refresh == k), weights
                )

        def finish(self, labs, ref):
            v = write.g.Study.finish(self, labs, ref)
            del v["counts"]
            family = np.array(v["blocks"]).mean((0, 1, 2, 3))
            np.testing.assert_allclose(
                self.history.reshape(4, 2, 4, 32, -1).mean((0, 1, 3)),
                family,
                rtol=0,
                atol=1e-12,
            )
            den = self.usage.sum(-1, keepdims=True)
            assert (den > 0).all()
            v.update(
                histories=self.history.tolist(),
                family=family.tolist(),
                excluding=((family.sum(0) - family) / 3).tolist(),
                prefixErrors=self.errors.tolist(),
                phaseWeights=(self.usage / den).tolist(),
            )
            return v

    return Study


@torch.no_grad()
def report(root):
    assert s.prev.source.sha(precise.DEST) == SOURCE
    assert s.prev.source.sha(direction.DEST) == precise.DIRECTION
    assert (
        s.prev.source.sha(s.DEST) == direction.LOCK
        and s.prev.source.sha(s.prev.score.DEST) == s.prev.REFERENCE
    )
    prior = json.loads(precise.DEST.read_text())
    assert prior["solved"] and tuple(prior["originalNames"]) == s.NAMES
    direct = json.loads(s.prev.score.DEST.read_text())
    assert direct["files"] == [
        s.prev.source.sha(s.prev.score.onset.path(j)) for j in range(8)
    ]
    test = study_type(np.asarray(prior["beta"]))
    cases, trained, parent = write.g.evaluate(root, test, fit=fit)
    solved = max(trained["gaps"]) <= 1e-6
    n = len(VARIANTS)
    for name, v in cases.items():
        old = prior[name]
        for key in ("blocks", "guards"):
            err = float(
                abs(
                    np.asarray(v[key])[..., n:] - np.asarray(old["original"][key])
                ).max()
            )
            assert err < 1e-12
            v["errors"][key + "R5593"] = err
        y = v["means"]
        v["prediction"] = [y[0] > y[n], y[4] >= old["means"][2]]
        v["required"] = max(old["required"], max(y[1:]))
        v["pass"] = bool(solved and y[0] > v["required"] and not v["harm"][0])
    return {
        "run": 5594,
        "registration": REG,
        "source": SOURCE,
        "names": NAMES,
        "actions": s.prev.ACTIONS,
        "windows": parent["windows"],
        "tables": trained["values"].tolist(),
        "contribution": trained["contribution"].tolist(),
        "gaps": trained["gaps"],
        "axes": {
            "tables": "excluded panel phase first nine variants (first four directions) action",
            "contribution": "excluded panel training panel phase",
            "histories": "panel history name",
            "phaseWeights": "phase first 19 names action",
            "family": "family name",
        },
        "solved": solved,
        "pass": all(x["pass"] for x in cases.values()),
        **cases,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    doc = report(p.parse_args().root)
    write.r.pool.prev.cache.write(DEST, doc)
    print(doc["solved"], doc["pass"])
