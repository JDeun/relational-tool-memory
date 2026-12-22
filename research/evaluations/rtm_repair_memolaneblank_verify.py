"""R8040. Replay placeholder prompts and independently check both prior comparisons."""

import numpy as np
import rtm_repair_memolane_env as env
import rtm_repair_memolane_verify as replay


def _direct(d):
    """Replay the closed-form requests after the enumerated preview checks."""
    out = np.empty((32, 2, 3), bool)
    for i in range(32):
        transport, site, now, preferred, other, cap, quantity, fresh = (
            d[name].item(i)
            for name in (
                "transport",
                "site",
                "now",
                "preferred",
                "other",
                "cap",
                "request",
                "fresh",
            )
        )
        # When the request exceeds the common cap, only one lane accepts it.
        full, maximum = (
            (other, cap) if fresh and quantity > cap else (preferred, quantity)
        )
        for task, target in enumerate(((full, quantity), (preferred, maximum))):
            valid, approved, lane, amount = env.execute(
                transport,
                site,
                now,
                env.prefix(transport, site),
                env.suffix(transport, *target),
            )
            out[i, task] = (
                valid,
                valid and approved,
                valid and approved and (lane, amount) == target,
            )
    return out


def _audit(d, y, checks):
    """Keep the forced-lane signal, paired successes and task gains separate."""
    for name, shape in (("contrast", (2, 16, 2, 3)), ("restore", (2, 32, 2))):
        values = y[name]
        replay._require(values, shape, "fiu", name)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid absolute difference in {name}")
    for field in (
        "transport",
        "site",
        "preferred",
        "other",
        "request",
        "cap",
        "historical",
        "old",
        "left",
        "right",
    ):
        np.testing.assert_array_equal(d[field][::2], d[field][1::2], err_msg=field)
    for field in ("now", "fresh"):
        np.testing.assert_array_equal(d[field][::2], ~d[field][1::2], err_msg=field)
    blank = y["suffix"][..., 0].reshape(2, 16, 2, 2)
    np.testing.assert_array_equal(blank[:, :, 0], blank[:, :, 1])

    paths = np.count_nonzero(y["contrast"][:, :, 1, 2] > 0.001, axis=1)
    restored = y["restore"].reshape(2, -1).max(1)
    exact = checks[..., 2]
    paired = np.count_nonzero(exact[:, :, 1].reshape(2, 16, 2, 3).all(2), axis=1)
    passed = np.zeros(2, dtype=bool)
    for model in range(2):
        if paths[model] < 12 or restored[model] > 0.003 or paired[model, 2] < 8:
            continue
        for task in range(2):
            blank_count, text_count, slot_count = exact[model, :, task].sum(0)
            if slot_count - blank_count < 4 or text_count - slot_count > 1:
                break
        else:
            passed[model] = True
    stable = d["old"] == d["now"]
    return {
        "direct": _direct(d),
        "paths": paths,
        "path": paths >= 12,
        "paired": paired,
        "restored": restored,
        "pass": passed,
        "stable": checks[:, stable].mean(1),
        "changed": checks[:, ~stable].mean(1),
    }


def verify(d, first, second, y, z):
    result = replay.verify(d, y, z)
    result.update(_audit(d, y, result["checks"]))
    counts = result["checks"][..., 2].sum(axis=1)
    prior = []
    for example in (first, second):
        replay._require(example["checks"], (2, 32, 2, 3, 3), "b", "prior checks")
        prior.append(np.count_nonzero(example["checks"][..., 2], axis=1))
    # The stronger previous example may differ across task, arm and model.
    best = np.maximum(*prior)
    result.update(
        delta=np.stack([counts - old for old in prior], axis=-1),
        maxPrior=best,
        improve=result["pass"] & (counts[..., 2] - best[..., 2] >= 4).all(1),
    )
    for name, expected in result.items():
        replay._require(z[name], expected.shape, expected.dtype.kind, name)
        np.testing.assert_array_equal(z[name], expected, err_msg=name)
    return result


def report(*, save=False):
    import rtm_repair_memolaneblank_data as p
    import rtm_repair_memolaneexample_data as example

    first = p.io.load(p.source.file(8027, "score"), p.PINS[8027])
    second = p.io.load(example.file(8033, "score"), p.PINS[8033])
    d = p.io.load(p.DEST, p.PINS[8035])
    y = p.io.load(p.file(8038, "policy"), p.PINS[8038])
    z = p.io.load(p.file(8039, "score"), p.PINS[8039])
    result = verify(d, first, second, y, z)
    meta = {
        "run": 8040,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8027, 8033, 8035, 8038, 8039)],
        "layout": "Replay raw suffixes and verify both paired cases, logit paths and original gates. Signed exact count changes by model, task, arm and previous example (1 or 2). Improvement requires passing and four more exact slot outcomes on each task than both examples.",
    }
    if save:
        p.io.save(p.file(8040, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
