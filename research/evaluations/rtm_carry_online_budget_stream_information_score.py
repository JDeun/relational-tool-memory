"""R5360. Score the information-based checks on both members of each pair."""

import json

import numpy as np
import rtm_carry_online_budget_stream_information as info
import torch

REG = "0d5a2de6ba62df5afaf4d0b0f69b46824c0efc6d"
LOCK = "d833490a9148cd3d89d024d9d86b92c400360c832617f3f51fa2a9a2764a1b94"
PACK = "ecb6c06087f4738d64e4b1fbecee864f960a27489278186a67e252aa821a9ab0"
allocation, gate = info.allocation, info.gate
f, prior, base = gate.f, gate.prior, gate.base
METHODS = allocation.METHODS
PRIMARY = (*METHODS, *(m + "Allocation" for m in info.METHODS[1:]))


def primary(all_scores):
    return np.concatenate(
        [all_scores[0], np.moveaxis(all_scores[1:, ..., 0], 0, -1)], -1
    )


def direct_blocks(gain, h, b, on, standard):
    # Replay each pair explicitly. Unselected histories have zero incremental gain.
    applied = np.where(on, gain[0, h, b], gain[1, h, b])
    long = (applied * standard).mean((1, 2))
    random = applied.mean((1, 2)) / 2
    return np.stack([long, random])


class Study(allocation.Study):
    def __init__(self, *args):
        super().__init__(*args)
        assert f.pred.sha(info.DEST) == PACK
        with np.load(info.DEST) as z:
            assert (
                tuple(z["methods"]) == info.METHODS
                and str(z["registration"]) == info.REG
            )
            new = z["weights"]
        self.pack = np.concatenate([self.pack, new], axis=2)
        self.audit = {}

    def forecasts(self, i, name, obs, raw):
        self.latest = super().forecasts(i, name, obs, raw)
        return self.latest

    def __call__(self, i, name, j, seed, obs, one, y, raw, test, tables, cuts):
        t = f.SCHEDULES.index(name)
        if self.key != (i, name):
            h, b, w, p = gate.routing_inputs(i, t, self.docs[i])
            self.paths = h, b, w, p[0] >= 0.5
            entire = gate.compress(h, b, np.ones_like(w), p)
            np.testing.assert_array_equal(self.pack[i, t, 7], entire / 2)
        super().__call__(i, name, j, seed, obs, one, y, raw, test, tables, cuts)
        # Duplicate F in both sham columns so the two surviving columns are full and F.
        gain = prior.aggregate(self.latest[:, [0, 13, 13]], obs[0], y, one, 1)
        h, b, w, on = self.paths
        for e, env in enumerate(gate.risk.ENVS):
            key = env + "/" + name + "/initial"
            p, m = base.decisions(
                test[key][1], tables, cuts, seed, slice(i * 128, (i + 1) * 128)
            )
            sl = slice(e * 128, (e + 1) * 128)
            group = slice(e * 4, e * 4 + 4)
            audit = self.audit.setdefault(key, np.zeros((2, 16, 2, 2)))
            for u, rate in enumerate(base.RATES):
                corrected, _ = prior.partial.corrected(gain[:, :, sl], p[1], m[1], rate)
                audit[:, 4 * i : 4 * i + 4, u, j] += (
                    direct_blocks(
                        corrected, h[group] - 128 * e, b[group], on[group], w[group]
                    )
                    / 5
                )


def report(path=f.ROOT / "rtm-autoresearch-5358-stream-allocation.json"):
    assert f.pred.sha(path) == LOCK
    study, ref, test, _ = gate.run_study(
        Study, f.ROOT / "rtm-autoresearch-5351-stream-outcomes.json"
    )
    old = json.loads(path.read_text())
    assert old["test"] == test and old["hashes"] == study.reader.hashes
    assert (
        tuple(old["methods"]) == METHODS
        and tuple(old["allocations"]) == info.METHODS[4:]
    )
    source = f.ROOT / "rtm-autoresearch-5352-stream-gate.json"
    assert f.pred.sha(source) == allocation.LOCK
    overall, selected, _, err = allocation.check(
        study, old=json.loads(source.read_text())
    )
    blocks, windows, chosen, counts, margins = {}, {}, {}, {}, {}
    for key, v in study.blocks.items():
        for a, b in [
            (v[:4], old["blocks"][key]),
            (overall[key][:4], old["gains"][key]),
            (selected[key][:4], old["selected"][key]),
            (v[[2, 7], ..., 0], study.audit[key]),
        ]:
            err = max(err, float(abs(a - b).max()))
        np.testing.assert_array_equal(study.population[key], old["population"][key])
        np.testing.assert_array_equal(study.counts[key][:4], old["counts"][key])
        blocks[key] = np.concatenate([v[4:], old["blocks"][key]])
        windows[key] = np.concatenate([overall[key][4:], old["gains"][key]])
        chosen[key] = np.concatenate([selected[key][4:], old["selected"][key]])
        counts[key] = np.concatenate([study.counts[key][4:], old["counts"][key]])
        margins[key] = windows[key][0, 0, ..., 0] - windows[key][:, 0, ..., 1:4].max(
            (0, -1)
        )
    assert err < 1e-12, err
    summary = prior.summarize({k: primary(v) for k, v in blocks.items()}, PRIMARY)
    assert (
        len(PRIMARY) == 25
        and sum(len(g) for row in summary["results"].values() for g in row.values())
        == 384
    )
    losses = {
        arm: int(sum((v[0, 1:, :, j, 0] < -1e-12).sum() for v in windows.values()))
        for j, arm in enumerate(ref["arms"])
    }
    summary["pass"] = (
        summary["pass"]
        and not any(losses.values())
        and all((v >= -1e-12).all() for v in margins.values())
    )
    lists = allocation.lists
    return {
        "run": 5360,
        "registration": REG,
        "sources": [LOCK, PACK, allocation.LOCK],
        "train": ref["train"],
        "test": test,
        "hashes": study.reader.hashes,
        "exploratory": True,
        "methods": METHODS,
        "primary": PRIMARY,
        "allocations": info.METHODS,
        "rates": base.RATES,
        "arms": ref["arms"],
        "windows": gate.direct.WINDOWS,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "blocks": lists(blocks),
        "population": lists(study.population),
        "counts": lists(counts),
        "gains": lists(windows),
        "selected": lists(chosen),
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
