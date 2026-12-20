"""R5554. Use the internal read only at evidence reversals, accounting per history."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_attribution as diag
import torch

m, r, source = diag.m, diag.r, diag.source
REG = "d3a029d24f024132485750a26da175a685b04e0d"
LOCK = "15759f314d16a8909748ee263b7ad200950fcbf8737267c65d99afa116113a77"
PARENT = "d552e90acf849520a922d0cee0171e3889dc03b294711484cdb20bc0764112b0"
DEST = source.ROOT / "rtm-autoresearch-5554-confirmation-reversal.json"
ROUTES = (
    "flip",
    "toFlat",
    "toOld",
    "stable",
    "flipCoefficients",
    "flipWrite",
    "flipRaw",
    "flipRestored",
)
NAMES = (*ROUTES, *m.NAMES)
METRICS = ("mass", "toFlat", "toOld", "vsDisabled", "vsCoefficients")


def routes(pred, group):
    if (
        pred.shape[0] != len(m.NAMES)
        or group.shape != (pred.shape[-1],)
        or not np.isin(group, np.arange(8)).all()
    ):
        raise ValueError("Expected the frozen forecasts and eight observable groups")
    cat = group % 4
    flip = (cat == 1) | (cat == 2)
    switches = (flip, cat == 1, cat == 2, ~flip, flip, flip, flip, flip)
    return np.stack(
        [
            np.where(s, pred[j], pred[7])
            for s, j in zip(switches, (0, 0, 0, 0, 2, 3, 5, 8), strict=True)
        ]
    )


def sensitivity(history):
    if history.shape != (4, 256, len(METRICS)) or not np.isfinite(history).all():
        raise ValueError("Unexpected history totals")
    blocks = history.reshape(4, 2, 4, 32, -1).mean(3)
    byfamily = blocks.mean((0, 1))
    total = history.mean((0, 1))
    np.testing.assert_allclose(total, byfamily.mean(0), atol=1e-12, rtol=0)
    loo = (4 * total - byfamily) / 3
    flat = history.reshape(-1, len(METRICS))
    jack = (len(flat) * total - flat) / (len(flat) - 1)
    rows = flat[:, 3:]
    absrows = np.abs(rows)
    den = absrows.sum(0)
    shares = [
        float(np.sort(col)[-10:].sum() / w) if w > 0 else None
        for col, w in zip(absrows.T, den, strict=True)
    ]
    return {
        "mean": total.tolist(),
        "blocks": blocks.tolist(),
        "histories": history.tolist(),
        "byFamily": byfamily.tolist(),
        "leaveFamily": loo.tolist(),
        "leaveHistoryMin": jack.min(0).tolist(),
        "leaveHistoryMax": jack.max(0).tolist(),
        "positive": (rows > 1e-15).sum(0).tolist(),
        "negative": (rows < -1e-15).sum(0).tolist(),
        "supported": int(((flat[:, 1] + flat[:, 2]) > 0).sum()),
        "topTenShare": shares,
        "consistent": bool((loo[:, 3:] > 0).all() and (jack[:, 3:] > 0).all()),
    }


class Study(m.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.extra = np.zeros((*self.out.shape[:-1], len(ROUTES)))
        self.history = np.zeros((4, 256, len(METRICS)))

    def record(self, i, t, d, active, pred, rates, y, w, sel):
        h, b, k = d["index"]
        before, both = self.log[0, :, t][:, h, b, k]
        group = diag.classify(before, both, active)
        act = routes(pred, group)
        p = pred[-1]
        gain = (act - p) * (2 * y - act - p)
        self.extra[i, t] += sel @ np.einsum("urn,lrn->unl", w, gain)

        # Marginalize the two error conditions and two schedules, keep the history.
        def delta(q):
            return (act[0] - q) * (2 * y - act[0] - q)

        metrics = np.stack(
            np.broadcast_arrays(
                np.ones_like(p),
                group % 4 == 1,
                group % 4 == 2,
                delta(pred[7]),
                delta(act[4]),
            )
        )
        local = np.einsum("urn,lrn->ln", w, metrics) / (4 * 64)
        for n, row in enumerate(local):
            self.history[i, :, n] += np.bincount(h, weights=row, minlength=256)

    def summarize(self, labs, anchor, parent, ref):
        self.out = np.concatenate((self.extra, self.out), axis=-1)
        result = m.g.Study.finish(self, labs, anchor)
        del result["counts"]
        for key in ("blocks", "guards"):
            err = float(
                abs(
                    np.asarray(result[key])[..., len(ROUTES) :]
                    - np.asarray(parent[key])
                ).max()
            )
            assert err < 1e-12
            result["errors"][key + "Historical"] = err
        h = sensitivity(self.history)
        # Confirm every panel, environment and family after averaging schedule and error.
        prev = np.asarray(ref["blocks"]).mean((2, 3)).sum(-3)
        new = np.asarray(h["blocks"])
        target = np.stack(
            [
                prev[..., 0].sum(-1),
                prev[..., 1, 0],
                prev[..., 2, 0],
                prev[..., 1:3, 9].sum(-1),
                prev[..., 1:3, 10].sum(-1),
            ],
            axis=-1,
        )
        err = float(abs(target - new).max())
        assert err < 1e-12, err
        result["errors"]["priorStrata"] = err
        x = np.asarray(result["blocks"]).mean((2, 3))
        for j, slot in ((NAMES.index("disabled"), 3), (4, 4)):
            np.testing.assert_allclose(
                x[..., 0] - x[..., j], new[..., slot], rtol=0, atol=1e-12
            )
        result["sensitivity"] = h
        result["pass"] = bool(
            result["pass"]
            and h["consistent"]
            and result["means"][0] > parent["externalMax"]
        )
        return result


@torch.no_grad()
def report(root):
    assert source.sha(diag.DEST) == LOCK and source.sha(m.DEST) == PARENT
    ref = json.loads(diag.DEST.read_text())
    parent = json.loads(m.DEST.read_text())
    assert ref["source"] == PARENT and tuple(ref["metrics"]) == diag.METRICS
    assert tuple(parent["names"]) == m.NAMES and parent["files"] == m.hashes()
    assert source.sha(r.DEST) == m.g.LOCK and source.sha(r.base.DEST) == m.g.DIRECT
    anchor = json.loads(r.DEST.read_text())
    bd = np.asarray(json.loads(r.base.DEST.read_text())["beta"][1])[:, :, 2]
    br = np.asarray(anchor["beta"])[:, 5]
    fixed = (
        *r.hidden.weights(),
        torch.from_numpy(bd[:, -12:]),
        torch.from_numpy(br[:, :54]),
        np.asarray(parent["beta"]),
    )
    results = {}
    for new, name in enumerate(("R5264", "R5473")):
        with m.mix.history(4 * new) as z:
            test = Study(new, z, *fixed)
            labs, _ = r.pool.replay(new, root, source.ROOT, test)
            results[name] = test.summarize(labs, anchor[name], parent[name], ref[name])
    return {
        "run": 5554,
        "registration": REG,
        "source": LOCK,
        "parent": PARENT,
        "names": NAMES,
        "metrics": METRICS,
        "windows": parent["windows"],
        "axes": {
            "blocks": parent["axes"]["blocks"],
            "guards": parent["axes"]["guards"],
            "histories": "panel history metric",
            "sensitivityBlocks": "panel environment family metric",
            "byFamily": "family metric",
            "topTenShare": "vsDisabled vsCoefficients",
        },
        "pass": all(z["pass"] for z in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    r.pool.prev.cache.write(DEST, report(p.parse_args().root))
