"""R5535. Evaluate onset alternatives on the same paired confirmation paths."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_onset as onset
import rtm_carry_online_budget_confirmation_span as span
import torch

g, r = span.g, span.r
REG = onset.REG
LOCK = "a2078629cc3f3b64ee30d8962359a2e4cb9ce4edc043e6cd3a3962332cecbbf5"
DEST = r.source.ROOT / "rtm-autoresearch-5535-confirmation-onset-score.json"
NAMES = (
    "longBoth",
    "longOld",
    "longFlat",
    "longHalf",
    "longFirst",
    "shortBoth",
    "shortOld",
    "shortFlat",
    "shortHalf",
    "shortFirst",
    "allFour",
    "anchor",
    "first",
)


def alternatives(old, flat, log, duration):
    # axis 0 is duration. Axis 1 of log indexes one versus two checks.
    if (
        old.shape != flat.shape
        or old.ndim != 2
        or old.shape[0] != 2
        or log.shape != (2, 2, old.shape[1])
        or duration.shape != old.shape[1:]
    ):
        raise ValueError("Expected aligned hypotheses")
    if not all(np.isfinite(z).all() for z in (old, flat, log, duration)):
        raise ValueError("Nonfinite observation")
    terms = []
    for j in range(2):
        u, v = old[j], flat[j]
        terms.extend(
            [
                span.blend(u, v, log[j, 1]),
                u,
                v,
                (u + v) / 2,
                span.blend(u, v, log[j, 0]),
            ]
        )
    # Relative to old onset and long duration. All priors share the same constant.
    logits = np.stack(
        [np.zeros_like(duration), log[0, 1], duration, duration + log[1, 1]]
    )
    mass = np.exp(logits - logits.max(axis=0))
    mixture = (mass * np.stack([old[0], flat[0], old[1], flat[1]])).sum(0) / mass.sum(0)
    total = duration + np.logaddexp(0, log[1, 1]) - np.logaddexp(0, log[0, 1])
    np.testing.assert_allclose(
        mixture, span.blend(terms[0], terms[5], total), atol=1e-12, rtol=0
    )
    out = np.stack([*terms, mixture])
    if not ((out >= -1e-12) & (out <= 1 + 1e-12)).all():
        raise ValueError("Invalid forecast")
    return out


def read(j):
    with np.load(onset.path(j)) as z:
        assert str(z["registration"]) == REG and int(z["run"]) == 5527 + j
        assert str(z["source"]) == onset.LOCKS[j]
        assert z["errors"][0] < 1e-12 and z["errors"].max() < 1e-10
        assert int(z["prefixCount"]) > 0 and float(z["prefixError"]) < 1e-10
        old, flat = z["hazards"]
        np.testing.assert_allclose(onset.flatten(old)[0], flat, atol=1e-14, rtol=0)
        return z["flat"], z["onsetLog"], z["durationLog"]


class Study(g.Study):
    def __init__(self, new):
        super().__init__(new, None, None, None, None, None)
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
        self.logerror = 0.0

    def __call__(self, i, t, d, lab, streams, heads, values):
        h, b, k = d["index"]
        p = d["first"]
        if t == 0:
            self.flat, self.log, self.duration = read(4 * self.new + i)
        old = values[:, 1, t][:, h, b, k]
        flat = self.flat[:, 1, t][:, h, b, k]
        log = self.log[:, :, t][:, :, h, b, k]
        duration = self.duration[1, t][h, b, k]
        self.logerror = max(self.logerror, float(abs(duration - d["log"]).max()))
        assert self.logerror < 1e-10
        forecasts = alternatives(old, flat, log, duration)
        sel = r.base.src.side.groups(d, lab)
        y = lab["y"][h, k].astype(float)
        for q, w, c, group in r.old.proposals(heads, streams):
            self.seen[i, t, i] += 1
            a = r.old.project_revision(
                c, r.old.old.minimax_revision(q, group[6], *old), *old
            )
            predictions = np.stack(np.broadcast_arrays(*forecasts, a, p))
            self.measure(i, t, predictions, p, y, *old, w, sel)

    def summarize(self, labs, ref, stored):
        result = super().finish(labs, ref)
        del result["counts"]
        result["errors"]["durationLog"] = self.logerror
        for key in ("blocks", "guards"):
            target = np.asarray(stored[key])[..., [8, 9, 13, 14]]
            actual = np.asarray(result[key])[..., [1, 6, 11, 12]]
            err = float(abs(target - actual).max())
            assert err < 1e-12
            result["errors"][key + "Historical"] = err
        return result


@torch.no_grad()
def report(root):
    assert r.source.sha(span.DEST) == LOCK and r.source.sha(r.DEST) == g.LOCK
    prior = json.loads(span.DEST.read_text())
    assert tuple(prior["names"]) == span.NAMES
    ref = json.loads(r.DEST.read_text())
    files = [r.source.sha(onset.path(j)) for j in range(8)]
    results = {}
    for new, name in enumerate(("R5264", "R5473")):
        test = Study(new)
        labs, _ = r.pool.replay(new, root, r.source.ROOT, test)
        results[name] = test.summarize(labs, ref[name], prior[name])
    assert files == [r.source.sha(onset.path(j)) for j in range(8)]
    return {
        "run": 5535,
        "registration": REG,
        "source": LOCK,
        "anchor": g.LOCK,
        "files": files,
        "names": NAMES,
        "windows": prior["windows"],
        "axes": {k: prior["axes"][k] for k in ("blocks", "guards")},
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
