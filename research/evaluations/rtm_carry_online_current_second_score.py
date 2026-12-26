"""R3168–3170. Direct two-review baselines with a shared arrival budget."""

import json
import sys

import numpy as np
import rtm_carry_online_current_increment_delay as delay
import rtm_carry_online_current_second_panel as panel
import torch

trial = panel.trial
W = trial.W
METHODS = ("recent", "error", "variance", "blind")
TARGETS = ("all", "fault", "change", "matchedReturn", "returnedFault", "novel")


def select(grid, blind, first):
    eligible = panel.IDS != first[..., None]

    def pick(x):
        return panel.N - 1 - np.where(eligible, x, -np.inf)[..., ::-1].argmax(-1)

    choices = np.stack(
        [pick(panel.IDS), pick(grid[..., 0]), pick(grid[..., 3]), pick(blind[..., 3])]
    )
    assert (choices != first).all()
    return choices


def load(lock, old):
    assert panel.seal.sha(panel.PATH) == lock
    steps, flips, b, stop, first, one = panel.inputs()
    with np.load(panel.PATH) as archive:
        assert str(archive["source"]) == panel.SOURCE
        doc = {k: archive[k] for k in archive.files}
    panel.check(doc, steps, flips, first, one)
    _, pred, y, masks, rows, errors = delay.load(old)
    np.testing.assert_array_equal(pred["choices"], first)
    np.testing.assert_array_equal(pred["stop"], stop)
    np.testing.assert_array_equal(steps, rows)
    np.testing.assert_array_equal(flips, errors)
    return doc, steps, flips, b, first, one, y, masks


def evaluate(doc, steps, flips, b, first, one, y, masks):
    out = {}
    h, p = np.indices(flips.shape)
    all_choices = []
    checks = []
    samples = [trial.previous.draws(seed) for seed in panel.seal.SEEDS]
    for t, schedule in enumerate(panel.frozen.SCHEDULES):
        grid, blind = doc["grid"][t], doc["blind"][t]
        choices = select(grid, blind, first[t])
        all_choices.append(choices.tolist())
        pred = {"none": b, "first": one[t]}
        for k, c in zip(METHODS, choices, strict=True):
            pred[k] = doc["pairs"][t, h, p, c]
        n, err = panel.prefix.audit(
            np.stack(list(pred.values()), axis=-1), steps, flips
        )
        assert n > 0 and err < 1e-10
        checks.append([n, err])
        risk = {
            k: np.average((v - y[:, None, :]) ** 2, axis=1, weights=W)
            for k, v in pred.items()
        }
        for i, env in enumerate(("usual", "shifted")):
            s = slice(128 * i, 128 * (i + 1))
            summary = {}
            for name, c in zip(METHODS, choices, strict=True):
                summary[name] = {
                    "different": float(((c[s] != choices[2, s]) @ W).mean()),
                    "errorRate": float((((flips[s] >> c[s]) & 1) @ W).mean()),
                    "expected": float((grid[h, p, c, 3][s] @ W).mean()),
                }
            rows = {}
            for key in TARGETS:
                m = masks[key][s]
                assert m.any()
                gain = {
                    k: float((risk["none"][s] - v[s])[m].mean())
                    for k, v in risk.items()
                }
                pairs = {}
                if key in ("all", "fault"):
                    for name in ("first", "recent", "error", "blind"):
                        point = trial.effect(
                            (risk[name] - risk["variance"])[s], m, samples[i]
                        )[0]
                        assert (
                            abs(point["mean"] - gain["variance"] + gain[name]) < 1e-13
                        )
                        pairs[name] = point
                rows[key] = {"count": int(m.sum()), "gain": gain, "varianceVs": pairs}
            out[f"{env}/{schedule}"] = {
                "review": summary,
                "rows": rows,
                "delivered": int((steps[s, panel.N - 1] + panel.DEPTH < 64).sum()),
            }
    return {"strata": out, "choices": all_choices, "prefix": checks}


def report(lock, old):
    data = load(lock, old)
    return {
        "run": 3170,
        "source": lock,
        "prior": old,
        "maxError": float(max(data[0]["error"])),
        "methods": METHODS,
        **evaluate(*data),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, allow_nan=False))
