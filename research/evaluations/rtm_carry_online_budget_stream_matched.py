"""R5374. Change only the archived trust table, including retrained direct controls."""

import json
from functools import partial

import numpy as np
import rtm_carry_online_budget_stream_blend as blend
import rtm_carry_online_budget_stream_envelope as envelope
import torch

switch, gate, prior, f = blend.switch, blend.gate, blend.prior, blend.f
REG = "80b805baec9b62d08dc16fdd4026ebd329d1c727"
LOCK = "171c5745c1deced7b1d9fdf3083e9b980e72850e9fa8cacfae4bac249e467a3b"
NAMES = (
    "matched",
    *blend.NAMES[1:7],
    *("old_" + s for s in blend.NAMES[:7]),
    *blend.NAMES[7:11],
    "matchedAlone",
)


def predicted(gates, ctx, raw, base):
    old = prior.forecast(gates, ctx, raw)
    off = gates[0](ctx, torch.from_numpy(raw[:, 1])).numpy()
    out = base.copy()
    out[:, [0, 2, 3, 4, 5, 6, -1]] = old[:, [0, 1, 2, 3, 6, 7, -1]]
    out[:, 1] = off
    out[:, switch.NAMES.index("prior")] = old[:, 0]
    return out


def paired(old, new, use, actual):
    for k in ("first", "odds", "F"):
        col = switch.NAMES.index(k)
        np.testing.assert_array_equal(old[:, col], new[:, col])
    a, e = blend.measure(old, use, actual)
    b, d = blend.measure(new, use, actual)
    return np.concatenate(
        [b[:, :7], a[:, :11], b[:, [blend.NAMES.index("prior")]]], axis=1
    ), max(e, d)


class Study(blend.Study):
    def __init__(self, learned, *args):
        super().__init__(*args)
        self.matched = [prior.OrderTrust(np.asarray(s)) for s in learned["moments"][1]]
        np.testing.assert_array_equal(
            [x.rates.numpy() for x in self.matched], learned["rates"][1]
        )

    def measure(self, obs, raw, prev, one, y):
        h, _, q = obs[0]
        use = self.select[0]
        old = switch.predict(
            self.gates, obs, raw, prev, (np.ones_like(use), *self.select[1:])
        )
        ctx = prior.context(torch.from_numpy(obs[3]))
        new = predicted(self.matched, ctx, raw, old)
        result, err = paired(old, new, use, y[h, q])
        self.request_error = max(self.request_error, err)
        return result


def report(path=f.ROOT / "rtm-autoresearch-5373-stream-refit.json"):
    learned = envelope.read(path, LOCK)
    old = envelope.read(
        f.ROOT / "rtm-autoresearch-5367-stream-blend.json", envelope.LOCK
    )
    study, ref, test, _ = gate.run_study(
        partial(Study, learned), f.ROOT / "rtm-autoresearch-5351-stream-outcomes.json"
    )
    assert old["test"] == test and old["train"] == learned["train"] == ref["train"]
    assert old["hashes"] == study.reader.hashes and tuple(old["methods"]) == blend.NAMES
    error = study.request_error
    blocks, gains = study.blocks, {}
    for key, v in blocks.items():
        g = study.windows[key] / study.population[key][:, None, None, None]
        error = max(error, float(abs(v.mean(0) - g[0]).max()))
        for x, name in ((g, "gains"), (v, "blocks")):
            error = max(
                error,
                float(abs(x[..., 7:18] - np.array(old[name][key])[..., :11]).max()),
            )
        gains[key] = g
    assert error < 1e-12, error
    summary = prior.summarize(blocks, NAMES)
    assert sum(len(g) for r in summary["results"].values() for g in r.values()) == 288
    comparison, losses = {}, {}
    for j, arm in enumerate(ref["arms"]):
        means = np.stack(list(blocks.values()))[:, :, :, j].mean((0, 1, 2))
        comparison[arm] = [float(means[0]), float(means[7]), old["comparison"][arm][2]]
        losses[arm] = sum(
            (v[1:, :, j, :] < -1e-12).sum((0, 1)) for v in gains.values()
        ).tolist()
    summary["pass"] = (
        summary["pass"]
        and all(v[0] == 0 for v in losses.values())
        and all(v[0] > v[2] for v in comparison.values())
    )
    lists = switch.past.allocation.lists
    return {
        "run": 5374,
        "registration": REG,
        "sources": [LOCK, envelope.LOCK, switch.past.PACK],
        "test": test,
        "train": ref["train"],
        "hashes": study.reader.hashes,
        "exploratory": True,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": switch.base.RATES,
        "windows": gate.direct.WINDOWS,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "fixed": blend.FIXED,
        "blocks": lists(blocks),
        "gains": lists(gains),
        "comparison": comparison,
        "losses": losses,
        "error": error,
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
