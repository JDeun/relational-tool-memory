"""R774. Isolate a confirmation's effect on the source weight from the within-source update."""

import numpy as np
import rtm_selection_trial as sel
import torch

from rtm_model.revision_evidence import digest

regime, b, trial = sel.regime, sel.b, sel.trial
delayed = sel.joint.delayed


def update(p, old, new, reply):
    assert reply in (0, 1)
    likelihood = []
    targets = []
    for x in (old, new):
        yes = 0.01 + 0.98 * float(x.reshape(-1, 4)[:, 2:].sum())
        likelihood.append(yes if reply else 1 - yes)
        targets.append(float(delayed.conditional(x)[reply]))
    u, v = likelihood
    a, c = targets
    r = p * u / (p * u + (1 - p) * v)
    assert (u - v) * (r - p) >= -1e-14
    return (u - v, r - p, a, c, p * a + (1 - p) * c, r * a + (1 - r) * c)


def evidence(archive, weights):
    data = archive["sealed"]["data"]
    out = []
    tests = iter(zip(data["tests"], archive["outcomes"], strict=True))
    for run in sel.RUNS:
        trial.select_fixture(run)
        groups = data["groups"][str(run)]
        for j, (pair, _, ledger, _) in enumerate(regime.streams(weights, groups, None)):
            scope = groups[j]
            assert len(ledger) == 8
            for i, reply in ledger.items():
                s, packet = next(tests)
                assert s["index"] == [run, j, i] and s["reply"] == reply
                path, before = pair[int(s["swapped"])]
                row = update(*before[i], reply)
                assert abs(row[-1] - path[i, 2]) < 1e-10 and abs(row[-1] - s["direct"]) < 1e-10
                label = trial.verified_outcome(
                    scope["meta"], scope["rows"][i], packet, archive["seal"], scope["split"]
                )
                out.append((*row, label))
    assert next(tests, None) is None and len(out) == 256
    return np.asarray(out).T


def report(rows, forecasts):
    gap, shift, old, ignore, hold, direct, y = rows
    np.testing.assert_allclose(direct, forecasts["direct"], atol=1e-10, rtol=0)
    predictions = {
        "old": old,
        "ignore": ignore,
        "hold": hold,
        "direct": direct,
        "selected": forecasts["selected"],
        "full": forecasts["full"],
    }
    loss = {k: (v - y) ** 2 for k, v in predictions.items()}
    index = np.arange(32).reshape(2, 2, 8)
    draw = np.random.default_rng(77401).integers(0, 2, (10000, 2, 2, 8))
    panel = index[np.arange(2)[None, :, None, None], draw, np.arange(8)].reshape(10000, 32)
    res = {}
    for k, mask in (
        ("conflict", gap < -1e-10),
        ("support", gap > 1e-10),
        ("neutral", abs(gap) <= 1e-10),
        ("all", np.ones_like(y, bool)),
    ):
        counts = mask.reshape(32, 8).sum(1)
        row = {"cases": int(mask.sum()), "scopes": int((counts > 0).sum())}
        res[k] = row
        if not mask.any():
            continue
        total = counts[panel].sum(1)
        row.update(
            brier={n: float(x[mask].mean()) for n, x in loss.items()},
            meanTrustShift=float(shift[mask].mean()),
            emptyDraws=int((total == 0).sum()),
        )
        row["gainOver"] = {}
        for name, x in loss.items():
            if name == "direct":
                continue
            delta = x - loss["direct"]
            num = (delta * mask).reshape(32, 8).sum(1)[panel].sum(1)
            row["gainOver"][name] = {
                "mean": float(delta[mask].mean()),
                "interval": np.quantile(num[total > 0] / total[total > 0], [0.025, 0.975]).tolist(),
            }
    ok = all(res[k]["cases"] >= 32 and res[k]["scopes"] >= 8 for k in ("conflict", "support"))
    if ok:
        main = res["conflict"]["gainOver"]["hold"]
        ok = (
            main["mean"] >= 0.001 and main["interval"][0] > 0 and res["support"]["gainOver"]["hold"]["mean"] >= -0.0005
        )
    return {"run": 774, "groups": res, "advance": ok, "newTargets": 0}


if __name__ == "__main__":
    torch.set_num_threads(1)
    archive = b.fresh.read(sel.joint.ROOT / "rtm-autoresearch-772-selection-evidence.json.gz")
    assert digest(archive["sealed"]) == archive["seal"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    sel.verify(weights, archive["sealed"])
    b.decoder.print_report(
        report(evidence(archive, weights), archive["sealed"]["forecasts"]) | {"seal": archive["seal"]}
    )
