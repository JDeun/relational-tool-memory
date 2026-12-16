"""R930. Exact threshold sweep for a single shared opportunity-cost discount."""

import argparse

import numpy as np
import rtm_recheck_robust as r
import torch

p, b, learn = r.p, r.b, r.learn
LOCK = r.ROOT / "rtm-autoresearch-930-choices.json.gz"


def ratios(x, prices):
    cost = np.array([prices[j, 2 if first == -1 else 1] for first, j in p.NODES])
    assert (cost >= 0).all()
    val = p.metrics(x)["value"]
    threshold = np.divide(val, cost, out=np.full_like(val, np.inf), where=cost > 0)
    threshold[:, np.setdiff1d(np.arange(len(p.NODES)), learn.ACTIVE)] = np.inf
    return threshold


def grid(q):
    return np.unique(np.r_[0.0, 1.0, q[(q >= 0) & (q < 1)]])


def decisions(q, rates):
    # One active decision per environment and rate. Do not inspect unrealized branches.
    active = np.full((len(rates), len(q)), -1, int)
    answer = np.full_like(active, -1)
    for j in range(8):
        a, c = np.where(answer < 0)
        prior = active[a, c]
        node = j * (j + 1) // 2 + prior + 1
        must = (8 - j) == np.where(prior < 0, 2, 1)
        take = must.copy()
        use = ~must
        take[use] = q[c[use], node[use]] >= rates[a[use]]
        first = take & (prior < 0)
        active[a[first], c[first]] = j
        second = take & (prior >= 0)
        i = prior[second]
        answer[a[second], c[second]] = i * (15 - i) // 2 + (j - i - 1)
    assert np.isin(answer, np.arange(28)).all()
    return answer


def sweep(q, loss):
    rates = grid(q)
    a = decisions(q, rates)
    scores = loss[np.arange(len(q)), a].mean(1)
    best = len(rates) - 1 - int(np.argmin(scores[::-1]))
    return {
        "rate": float(rates[best]),
        "checked": len(rates),
        "loss": float(scores[best]),
        "gain": float(scores[-1] - scores[best]),
        "distinct": int(1 + (np.diff(a, axis=0) != 0).any(-1).sum()),
    }


def training_inputs():
    key, rows, x, y = p.load(learn.PATHS)
    src, held, ref, archive = r.prepare()
    assert src == b.fresh.read(r.LOCK) and key == src["source"][0]
    prices = p.expected(x[:128])["value"]
    return (
        src,
        held,
        ref,
        archive,
        prices,
        (
            ratios(x[:128], prices),
            ((np.array([v["p"] for v in rows[:128]]) - y[:, None, :]) ** 2).mean(-1),
        ),
    )


def prepare():
    src, held, ref, archive, prices, train = training_inputs()
    fitted = sweep(*train)
    q = ratios(np.array([v["x"] for v in held]), prices)
    first, selected, original = decisions(q, np.array([0.0, fitted["rate"], 1.0]))
    np.testing.assert_array_equal(first, ref["first"])
    np.testing.assert_array_equal(original, ref["value"])
    np.testing.assert_array_equal(selected, p.rank(q - fitted["rate"]))
    return (
        {
            "run": 930,
            "source": src["source"],
            "training": fitted,
            "selected": selected.tolist(),
        },
        held,
        ref,
        archive,
        q,
    )


def report():
    return evaluate(prepare(), LOCK, sweep, 0.0)


def evaluate(bundle, path, optimizer, allowance):
    lock, rows, ref, archive, q = bundle
    assert lock == b.fresh.read(path)
    _, y, phase, novel = r.labels(archive)
    loss = (np.array([v["p"] for v in rows]) - y.reshape(512, 1, 64)) ** 2
    sel = np.array(lock["selected"])
    errors = {
        name: loss[np.arange(512), idx].reshape(4, 128, 64) for name, idx in ref.items()
    }
    errors["random"] = loss.mean(1).reshape(4, 128, 64)
    own = loss[np.arange(512), sel].reshape(4, 128, 64)
    steps = np.array([v["steps"] for v in rows])

    def exposure(ids):
        return (64 - steps[np.arange(512), np.array(p.PAIRS)[ids, 1]]).reshape(4, 128)

    early = exposure(sel)
    orig = exposure(ref["value"])
    panels = {}
    for i, k in enumerate(("827", "848", "886", "923")):
        sl = slice(i * 128, (i + 1) * 128)
        oracle = optimizer(q[sl], loss[sl].mean(-1))
        diff = errors["value"][i] - own[i]
        row = learn.score.check.compare(diff)
        row.update(
            oracle=oracle,
            brier=float(own[i].mean()),
            vsBest=float(min(v[i].mean() for v in errors.values()) - own[i].mean()),
            novel=float(diff[novel[i, :, 0].astype(bool)].mean()),
            changes=int((sel[sl] != ref["value"][sl]).sum()),
            before=int(orig[i].sum()),
            after=int(early[i].sum()),
            median=float(np.median(early[i])),
            phases={
                label: float(diff[phase[i] == j].mean())
                for j, label in enumerate(learn.score.check.phases.NAMES)
            },
        )
        assert oracle["gain"] + allowance >= row["gain"] - 1e-12
        row["pass"] = (
            row["pass"]
            and row["gain"] >= 0.0005
            and row["novel"] >= 0
            and row["vsBest"] > 0
        )
        panels[k] = row
    return {
        "run": lock["run"],
        "newTargets": 0,
        "heldTargets": 32768,
        "lock": r.trial.digest(lock),
        "training": lock["training"],
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
        "excluded": any(
            v["oracle"]["gain"] + allowance < 0.0005 for v in panels.values()
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    torch.set_num_threads(1)
    if parser.parse_args().lock:
        assert not LOCK.exists()
        doc = prepare()[0]
        b.fresh.write(LOCK, doc)
        print(doc["training"], r.trial.digest(doc))
    else:
        b.decoder.print_report(report())
