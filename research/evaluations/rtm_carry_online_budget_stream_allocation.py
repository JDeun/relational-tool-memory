"""R5358. Vary the allocation, scoring both histories of each pair."""

import json

import numpy as np
import rtm_carry_online_budget_stream_request as request
import torch

REG = "e4a9f30fab76789475a0c84777c8368a44daa4b9"
LOCK = "adc4b63438e53f17b838bb0499de9d3290710e63fa0335869a8afe1a76bde0b5"
FILES = [
    "f81800bda232fc017dde50c38584f0cf8250c9ec45326dc073c31a4d2ac5c529",
    "691b538c80a5de7590db6733624cd718c995f0c6e3f872b38dd07fe93bf54a6a",
    "6d509fb07299a7f630033876704ada13a0c1e4f49d0724967370e214edc7b722",
    "99b2f1963d17a0c3175d9159e175f063adcd00ac39fd91e8af22e9f1963f42ec",
]
gate = request.gate
base, prior, f = gate.base, gate.prior, gate.f
METHODS = gate.NAMES[:-1]
PRIMARY = (*METHODS, "resetAllocation", "longAllocation", "shortAllocation")


def load_routes(i):
    path = request.path(i)
    assert f.pred.sha(path) == FILES[i]
    with np.load(path) as z:
        assert z["run"] == 5354 + i and str(z["registration"]) == request.REG
        assert tuple(z["methods"]) == request.METHODS and max(z["errors"]) < 1e-10
        assert (
            str(z["scores"]) == request.SCORES[i] and str(z["logs"]) == request.LOGS[i]
        )
        result = z["weights"]
    assert result.shape == (2, 4, 4, 256, 9) and (result >= 0).all()
    assert (result[:, :, 1:] <= result[:, :, :1]).all()
    np.testing.assert_array_equal(result[:, :, 0].reshape(2, 4, 8, -1).sum(-1), 16)
    return result


def normalize(sums, chosen, population):
    if not ((chosen > 0).all() and (population >= chosen).all()):
        raise ValueError("Invalid cohort denominators")
    return sums / population[..., None, None, None], sums / chosen[
        ..., None, None, None
    ]


def primary(blocks):
    return np.concatenate([blocks[0], np.moveaxis(blocks[1:, ..., 0], 0, -1)], axis=-1)


class Study(gate.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.population = {}
        self.pack = [load_routes(i) for i in range(4)]

    def __call__(self, i, name, j, seed, obs, one, y, raw, test, tables, cuts):
        t = f.SCHEDULES.index(name)
        routes = self.pack[i][t]
        if self.key != (i, name):
            np.testing.assert_array_equal(routes[2], gate.routes(i, t, self.docs[i]))
        pred = self.forecasts(i, name, obs, raw)
        h, b, q = obs[0]
        actual = y[h, q]
        gain = (one[obs[0]] - actual) ** 2 - (pred - actual) ** 2
        gain[:, 5] = (gain[:, 5] + gain[:, -1]) / 2
        for e, env in enumerate(gate.risk.ENVS):
            key = env + "/" + name + "/initial"
            part = slice(i * 128, (i + 1) * 128)
            p, m = base.decisions(test[key][1], tables, cuts, seed, part)
            valid = h // 128 == e
            idx = h[valid] - 128 * e, b[valid]
            sl = slice(e * 128, (e + 1) * 128)
            weights = routes[:, :, sl]
            masks = np.stack(
                [self.masks[i][k][sl] for k in gate.direct.WINDOWS]
            ).astype(float)
            window = masks[:, idx[0], q[valid]]
            shape = (2, 2, len(METHODS))
            block = self.blocks.setdefault(key, np.zeros((len(routes), 16, *shape)))
            sums = self.windows.setdefault(key, np.zeros((len(routes), 6, *shape)))
            count = self.counts.setdefault(key, np.zeros((len(routes), 6)))
            population = self.population.setdefault(key, np.zeros(6))
            if j == 0 and seed == 0:
                count += weights[:, 0].sum(-1) @ masks.sum(2).T
                population += masks.sum((1, 2))
            g = gain[:, :, valid]
            groups = idx[0] // 32
            # Disjoint blocks and six overlapping windows share one score pass.
            reduce = np.vstack([np.eye(4)[groups].T, window])
            for u, rate in enumerate(base.RATES):
                mass = prior.mass(p[1], m[1], rate)[idx].T
                mean = np.einsum("rn,rmn->mn", mass, g)
                for a, wt in enumerate(weights):
                    scores = gate.weighted(mean, wt[:, idx[0], idx[1]])
                    aggregate = reduce @ scores.T / 5
                    block[a, 4 * i : 4 * i + 4, u, j] += aggregate[:4] / (32 * 64)
                    sums[a, :, u, j] += aggregate[4:]


def check(study, old):
    err = 0.0
    overall, selected, blocks = {}, {}, {}
    for key, v in study.blocks.items():
        count = study.counts[key]
        pop = study.population[key]
        np.testing.assert_array_equal(2 * count[:, 0], pop[0])
        assert pop[0] == 16 * 32 * 64
        full, part = normalize(study.windows[key], count, pop)
        for a, b in [
            (full[:, 0], v.mean(1)),
            (part[:, 0], 2 * v.mean(1)),
            (2 * v[2], np.array(old["blocks"][key])[..., :18]),
            (part[2], np.array(old["gains"][key])[..., :18]),
        ]:
            err = max(err, float(abs(a - b).max()))
        overall[key] = full
        selected[key] = part
        blocks[key] = primary(v)
    assert err < 1e-12, err
    return overall, selected, blocks, err


def lists(d):
    return {k: v.tolist() for k, v in d.items()}


def report(path=f.ROOT / "rtm-autoresearch-5352-stream-gate.json"):
    assert f.pred.sha(path) == LOCK
    study, ref, test, _ = gate.run_study(
        Study, f.ROOT / "rtm-autoresearch-5351-stream-outcomes.json"
    )
    old = json.loads(path.read_text())
    assert test == old["test"] and study.reader.hashes == old["hashes"]
    assert tuple(old["methods"][:-1]) == METHODS
    overall, selected, blocks, err = check(study, old)
    summary = prior.summarize(blocks, PRIMARY)
    assert (
        len(PRIMARY) == 21
        and sum(len(g) for row in summary["results"].values() for g in row.values())
        == 320
    )
    losses = {
        name: int(sum((v[0, 1:, :, j, 0] < -1e-12).sum() for v in overall.values()))
        for j, name in enumerate(ref["arms"])
    }
    margins = {}
    for key, v in overall.items():
        margins[key] = v[0, 0, ..., 0] - v[:, 0, ..., 1:4].max((0, -1))
    summary["pass"] = (
        summary["pass"]
        and not any(losses.values())
        and all((v >= -1e-12).all() for v in margins.values())
    )
    return {
        "run": 5358,
        "registration": REG,
        "source": LOCK,
        "inputs": FILES,
        "test": test,
        "train": ref["train"],
        "exploratory": True,
        "hashes": study.reader.hashes,
        "methods": METHODS,
        "allocations": request.METHODS,
        "primary": PRIMARY,
        "rates": base.RATES,
        "arms": ref["arms"],
        "windows": gate.direct.WINDOWS,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "blocks": lists(study.blocks),
        "population": lists(study.population),
        "counts": lists(study.counts),
        "gains": lists(overall),
        "selected": lists(selected),
        "margins": lists(margins),
        "losses": losses,
        "error": err,
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
