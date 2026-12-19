"""R1457. Marginalize both candidate records in either order before seeing targets."""

import numpy as np
import rtm_trust_group_replay as prev
import torch

trial, b, digest = prev.trial, prev.b, prev.digest
panel = trial.panel
PATH = trial.root / "rtm-autoresearch-1457-symmetry.json.gz"


def four(a, c, prior):
    assert a.shape == c.shape == prior.shape and prior.min() > 0
    assert min(a.min(), c.min()) >= 0
    np.testing.assert_allclose([a.sum(), c.sum(), prior.sum()], 1.0, rtol=0, atol=1e-10)
    product = a * c / prior
    total = prior + a + c + product
    return total / total.sum()


def direction(weights, s, pair, j, h, cut):
    init = panel.select.budget.history.initialize
    steps = [i for i, row in enumerate(s["rows"]) if "degraded" in row]
    selected = {(s["split"], s["group"]): pair}
    streams = []
    for take in (True, False):
        state, inputs, ledger = init(weights, s, selected, 0, j, take, steps)
        streams.append(panel.blind.replay(state, inputs[2], ledger, h))
    on, off = streams
    (a, c, d), err = panel.blind.case(on, off, cut)
    u, v = [weights.posterior([pair[i]])[0].numpy() for i in (j, 1 - j)]
    prior = weights.prior.numpy()
    odds = panel.compat.factor(u, v, prior)
    first = four(u, v, prior)
    diff = float(abs(first - (odds * on[0] + off[0]) / (1 + odds)).max())
    assert diff <= 1e-10
    mixture, _ = panel.blind.apply(first, *on[1:])
    return (
        (a.clip(0, 1), c.clip(0, 1), d, odds),
        mixture[:, :, 1].sum(1),
        max(err, diff),
    )


def cohort(v, data, original, weights, h):
    both = [[], []]
    expected = []
    errors = []
    records = []
    with panel.fresh.active(v):
        for _, s, origins, j in panel.assigned(v, data):
            pair = []
            for n, origin in enumerate(origins):
                events = origin["events"] + [origin["donor"]]
                records.append(events[n]["instance"])
                pair.append(
                    panel.fresh.provider.calibration_masks(
                        origin["meta"], events, origin["split"], origin["group"]
                    )[n]
                )
            cut = 1 + (v + len(expected)) % 63
            for k in range(2):
                answer, p, err = direction(weights, s, pair, j ^ k, h, cut)
                both[k].append(answer)
                errors.append(err)
                if k == 0:
                    expected.append(p)
                else:
                    np.testing.assert_allclose(p, expected[-1], atol=1e-10, rtol=0)
    assert records == original["instances"]
    normal, other = [
        panel.forecasts(*map(np.asarray, zip(*r, strict=True))) for r in both
    ]
    assert all(original[k] == q for k, q in normal.items())
    for entry in (normal, other):
        diff = abs(np.array(entry["predictions"]["prior_compat"]) - expected)
        errors.append(float(diff.max()))
    gaps = {
        k: float(np.max(abs(np.subtract(p, other["predictions"][k]))))
        for k, p in normal["predictions"].items()
    }
    assert max(*errors, gaps["prior_compat"]) <= 1e-9
    return {"version": v, "reverse": other, "maxError": max(errors), "gaps": gaps}


def run():
    obs = b.fresh.read(panel.OBS)
    direct = b.fresh.read(panel.DIRECT)
    assert digest(direct) == prev.INPUT and digest(obs) == direct["observations"]
    assert panel.validate(obs["entries"], direct["entries"]) == obs["checks"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    h, key = panel.plan.panel.source.learn()
    rows = []
    for item, entry in zip(obs["entries"], direct["entries"], strict=True):
        assert entry["training"] == key
        row = cohort(item["version"], item["data"], entry, weights, h[3:4])
        print(row["version"], row["maxError"], row["gaps"]["prior_compat"], flush=True)
        rows.append(row)
    return {"run": 1457, "input": prev.INPUT, "observations": digest(obs), "rows": rows}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    result = run()
    b.fresh.write(PATH, result)
    assert result == b.fresh.read(PATH)
    print(digest(result))
