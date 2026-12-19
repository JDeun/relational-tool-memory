"""R5527–5534. Vary onset timing without changing the probability of either cause."""

import argparse
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_duration as second
import rtm_carry_online_budget_duration_evidence as evidence
import torch

REG = "74b7ef22532f71dc03c96774e8eb654e4c69bc78"
base, factor = evidence.base, evidence.factor
LOCKS = (
    *evidence.LOCKS[4:],
    "6f311fc5de00ae7844d33a81fb9e4ae1061259fe7cc5547a2c988972fdf96705",
    "945a0c127d4d9b045cac005f4741f5573935ee1677da0b091afdbcb13d404cfc",
    "41745c0dca2ff89de6ccb1aef1d9561676bd631c74ed58aa5fd6b67f9723f83e",
    "c156af43397de6cbfb1dad0799c3e5f8d01e2e2bb969bd4e804fa9295b00c458",
)


def path(j):
    if j not in range(8):
        raise ValueError("Invalid panel")
    return evidence.ROOT / f"rtm-autoresearch-{5527 + j}-confirmation-onset.npz"


def masses(hazard):
    if (
        hazard.shape != (63, 2)
        or not (hazard >= 0).all()
        or (hazard.sum(1) > 1 + 1e-14).any()
    ):
        raise ValueError("Invalid competing risks")
    alive = np.r_[1.0, np.cumprod(1 - hazard.sum(1))]
    return hazard * alive[:-1, None], alive[-1]


def flatten(hazard):
    event, none = masses(hazard)
    uniform = np.broadcast_to(event.mean(0), event.shape)
    survival = none + uniform.sum(1)[::-1].cumsum()[::-1]
    result = np.divide(
        uniform,
        survival[:, None],
        out=np.zeros_like(uniform),
        where=survival[:, None] > 0,
    )
    after, still = masses(result)
    err = max(
        float(abs(after - uniform).max()),
        float(abs(event.sum(0) - after.sum(0)).max()),
        float(abs(none - still)),
    )
    if err >= 1e-12:
        raise ValueError("Incidence drift")
    return result, err


def hypotheses(args, slots):
    new, error = flatten(args[-1])
    schedules = (args, (*args[:-1], new))
    long = [factor.tree(item, slots)[:2] for item in schedules]
    with patch.object(base.age, "baseline", base.fast):
        short = [factor.tree(item, slots)[:2] for item in schedules]
    return np.array([long, short]), new, error


def compute(j):
    module, i = (evidence.held if j < 4 else second), j % 4
    sha = module.value.pred.sha
    assert sha(module.path(i)) == LOCKS[j]
    expected = module.verify(i)
    d, doc, _, _ = module.value.archive.load(i)
    source = module.value.pred.inputs.panels.panel(i)
    errors = np.zeros(5)
    records = []
    start = perf_counter()
    with patch.object(factor.panel.ref, "panel", source):
        for h, (args, slots, bits) in enumerate(factor.panel.ref.rows()):
            steps = d["steps"][h]
            np.testing.assert_array_equal(steps, args[3])
            flips = d["flips"][h]
            received = int(bits @ (1 << np.arange(8))) ^ flips
            which = doc["first"][:, h].ravel()
            assert which.shape == (18,) and ((which >= 0) & (which < 4)).all()
            replies = np.stack([(np.tile(flips, 2) >> k) & 1 for k in (which, 5)])
            raw, new, err = hypotheses(args, slots)
            if h == 0:
                schedules = np.stack([args[-1], new])
            np.testing.assert_array_equal(schedules, np.stack([args[-1], new]))
            errors[0] = max(errors[0], err)
            pairs = []
            # The last pair provides evidence for duration under the old schedule.
            for trees in (raw[0], raw[1], raw[:, 0]):
                obs, err = evidence.observe(trees, steps, received, which, replies)
                assert np.isfinite(obs).all() and not obs[..., : steps[5] + 2].any()
                errors[1] = max(errors[1], err)
                for k in (6, 7):
                    alt, _ = evidence.observe(
                        trees, steps, received ^ (1 << k), which, replies
                    )
                    errors[2] = max(
                        errors[2],
                        abs(obs[..., : steps[k]] - alt[..., : steps[k]]).max(),
                    )
                pairs.append(obs)
            data = np.stack(pairs)
            errors[3] = max(errors[3], abs(data[:2, 4:6] - expected[:, :, :, h]).max())
            errors[4] = max(
                errors[4],
                abs(data[2, 4:].reshape(2, 2, 2, 9, 64) - expected[:, :, :, h]).max(),
            )
            assert errors.max() < 1e-10, errors
            records.append(
                np.concatenate(
                    [
                        data[:2, 6:].reshape(4, 2, 9, 64),
                        data[:2, :2].reshape(4, 2, 9, 64),
                        data[2, :2],
                    ]
                )
            )
            if h in (0, 7) or (h + 1) % 32 == 0:
                print(
                    5527 + j,
                    h + 1,
                    errors.tolist(),
                    round(perf_counter() - start, 2),
                    flush=True,
                )
    assert len(records) == 256
    data = np.stack(records, axis=2)
    count, err = factor.panel.prefix.audit(
        np.moveaxis(data, 0, -1).transpose(1, 2, 3, 0, 4), d["steps"], d["flips"]
    )
    assert count > 0 and err < 1e-10
    values = data[:4].reshape(2, 2, 2, 256, 9, 64)
    assert values.min() >= 0 and values.max() <= 1 + 1e-12
    return {
        "run": 5527 + j,
        "registration": REG,
        "source": LOCKS[j],
        "hazards": schedules,
        "axes": "duration answerCount schedule history path request",
        "errors": errors,
        "prefixCount": count,
        "prefixError": err,
        "flat": values,
        "onsetLog": data[4:8].reshape(values.shape),
        "durationLog": data[8:],
    }


def capture(j):
    dest = path(j)
    doc = compute(j)
    if dest.exists():
        with np.load(dest) as f:
            assert set(f.files) == set(doc)
            for k, v in doc.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        with dest.open("xb") as f:
            np.savez_compressed(f, **doc)
    print(dest.name, evidence.held.value.pred.sha(dest), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("panels", type=int, nargs="+", choices=range(8))
    torch.set_num_threads(1)
    for j in p.parse_args().panels:
        capture(j)
