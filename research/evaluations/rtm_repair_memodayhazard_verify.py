"""R8666. Replay saved diagnostic replies without issuing further queries."""

import numpy as np
import rtm_repair_memodayhazard_data as data
from rtm_repair_memodayhazard_math import verify_intervals, verify_masks
from rtm_repair_memodayhazard_service import generate


def _receipts(public, private, saved, scored):
    for name, x in public.items():
        np.testing.assert_array_equal(saved[name], x, strict=True, err_msg=name)
    mask = verify_masks(public)
    np.testing.assert_array_equal(saved["mask"], mask, strict=True)
    np.testing.assert_array_equal(scored["calls"], mask.sum(axis=(2, 3)), strict=True)
    # Only the responding SKU changes under a carrier intervention. An
    # erroneous report points to its complement, shared by all readers.
    reported = private["channel"] ^ private["error"]
    observed = scored["observed"]
    np.testing.assert_array_equal(observed, np.where(mask, reported, -1), strict=True)
    if (mask.sum(-1) > 2).any():
        raise ValueError("Probe budget exceeded")
    return observed


def _targets(public, private, permutation):
    rules = permutation[public["prompt"]] % 4
    carrier, warehouse = private["status"].transpose(3, 0, 1, 2)
    use_promise = np.choose(
        rules, (carrier == 0, carrier == 1, warehouse == 0, warehouse == 1)
    )
    promise, standard = public["dates"].transpose(3, 0, 1, 2)
    return np.where(use_promise, promise, standard)


def _predict(public, observed, raw, hidden, text):
    """Only the recorded intervention, not the true channel, can override history."""
    prompt = public["prompt"].ravel()
    rows = np.arange(prompt.size)
    dates = public["dates"].reshape(-1, 2)
    visible = public["changes"].reshape(-1, 2)
    previous = public["history"][..., -1].ravel()
    result = np.empty((3, 9, len(rows)), dtype=np.int64)
    days = raw["values"].argmax(axis=-1)
    for arm in range(9):
        reply = observed[arm if arm < 6 else 0].ravel()
        chosen = previous.copy()
        active = reply != -1
        chosen[active] = reply[active]
        c = visible[rows, chosen]
        w = visible[rows, 1 - chosen]
        state = 2 * c + w
        if arm >= 7:
            beta = (hidden if arm == 7 else text)[prompt]
            margin = beta[:, 0] * (1 - 2 * c) + beta[:, 1] * (1 - 2 * w)
            result[:, arm] = dates[rows, (margin < 0).astype(int)]
            continue
        slopes = raw["direct" if arm == 6 else "score"]
        for seed in range(3):
            margin = slopes[seed, prompt, state]
            pick = dates[rows, (margin < 0).astype(int)]
            result[seed, arm] = days[seed, prompt, pick] if arm < 6 else pick
    return result.reshape(3, 9, 2, 512, 8)


def report():
    saved, scored = data.read(8664), data.read(8665)
    public, private = generate(data.SEED)
    observed = _receipts(public, private, saved, scored)
    target = _targets(public, private, data.prior.permutation())
    np.testing.assert_array_equal(target, scored["target"], strict=True)
    coef = data.prior.read(8661)
    pred = np.stack(
        [
            _predict(
                public,
                observed,
                data.prior.read(8659 + j),
                coef["hidden"][j, 0],
                coef["text"][0],
            )
            for j in range(2)
        ]
    )
    np.testing.assert_array_equal(pred, scored["pred"], strict=True)
    hits = pred == target
    rate = hits.mean(axis=(1, 4, 5)).swapaxes(1, 2)
    interval = verify_intervals(hits)
    np.testing.assert_allclose(scored["rate"], rate, rtol=0, atol=1e-12)
    np.testing.assert_allclose(scored["interval"], interval, rtol=0, atol=1e-12)
    delta = rate[:, :, :1] - rate[:, :, 1:]
    np.testing.assert_allclose(scored["delta"], delta, rtol=0, atol=1e-12)
    better = (delta >= 0.02) & (interval[..., 0] > 0)
    np.testing.assert_array_equal(scored["historyBenefit"], better[:, :, :3].all(2))
    np.testing.assert_array_equal(scored["unique"], better[:, :, 5:].all(2))
    saving = (10 * scored["calls"][0] <= 9 * scored["calls"][4]) & (
        interval[:, :, 3, 0] > -0.01
    )
    np.testing.assert_array_equal(scored["saving"], saving)
    # With two status bits, swapping them matters iff they disagree.
    mismatch = private["status"][..., 0] != private["status"][..., 1]
    route = np.where(observed == -1, public["history"][..., -1], observed)
    wrong_route = route != private["channel"]
    np.testing.assert_array_equal(
        scored["correctFlag"], 1 - (wrong_route & mismatch).mean((2, 3))
    )
    reported_errors = ((observed >= 0) & wrong_route).sum((2, 3))
    np.testing.assert_array_equal(scored["errors"], reported_errors)
    # Count changes relative to always trusting the most recent verified map.
    stale = hits[:, :, 1:2]
    np.testing.assert_array_equal(
        scored["fixed"], (hits[:, :, 0] & ~hits[:, :, 1]).sum((3, 4))
    )
    np.testing.assert_array_equal(
        scored["broken"], (~hits[:, :, 0] & hits[:, :, 1]).sum((3, 4))
    )
    fixed = (hits & ~stale).sum(axis=(1, 4, 5)).swapaxes(1, 2)
    broken = (~hits & stale).sum(axis=(1, 4, 5)).swapaxes(1, 2)
    np.testing.assert_array_equal(
        fixed - broken, np.rint((rate - rate[:, :, 1:2]) * 3 * 512 * 8).astype(np.int64)
    )
    return {
        "run": 8666,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8659, 8660, 8661, 8664, 8665)],
        "layout": "Reconstruct selected reports and paired bootstrap from saved inputs. Fixed and broken use the stale arm as reference, summed across three seeds. No SQL replay.",
    }, {
        "rateError": np.asarray(np.max(np.abs(scored["rate"] - rate))),
        "intervalError": np.asarray(np.max(np.abs(scored["interval"] - interval))),
        "reportedErrors": reported_errors,
        "fixed": fixed,
        "broken": broken,
    }


if __name__ == "__main__":
    data.io.save(data.file(8666, "verify"), *report())
