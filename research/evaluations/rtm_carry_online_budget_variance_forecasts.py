"""R5255–5258. Freeze decisions after the answer, then after the next observation."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_gate_fit as fit
import rtm_carry_online_budget_odds_forecasts as old
import rtm_carry_online_budget_variance_duration as duration
import torch

from research.runtime.rtm_masked_phase_trust import MaskedPhaseTrust

value = duration.value
export, pred = value.archive, value.pred
raw, budget, archived = old.raw, old.budget, old.archived
ROOT = pred.ROOT
CANDIDATES, SCHEDULES = raw.CANDIDATES, raw.SCHEDULES
SEEDS = (526401, 526402)
LEARNED = (
    "internal",
    "direct",
    "off",
    "relationOff",
    "linearized",
    "mlp",
    "untied",
    "internalMean",
    "directMean",
    "unpenalized",
)
METHODS = (*LEARNED, "first", "F", "odds")
WEIGHTS = ROOT / "rtm-autoresearch-5196-gate-cellvariance.json"
BOUNDARIES = ROOT / "rtm-autoresearch-5186-gate-maskfit.json"
LOCK = "60146d07a0a2399a48aae5fc871dcad8a8b253b38e708992f5042a390f1f42c2"
CUT_LOCK = "9d9bb93a7c044f60d980a2cfc04ae9ac7659eaeb9953f7e14e1099bad6bab5d1"
assert len(METHODS) == 13 and len(set(METHODS)) == 13


def path(i):
    return ROOT / f"rtm-autoresearch-{5255 + i}-variance-forecasts.json"


def inputs(i, doc):
    with patch.object(archived, "value", value):
        return archived.inputs(i, doc)


def coefficients(i):
    assert i in range(4)
    assert pred.sha(WEIGHTS) == LOCK and pred.sha(BOUNDARIES) == CUT_LOCK
    learned = json.loads(WEIGHTS.read_text())
    origin = json.loads(BOUNDARIES.read_text())
    assert learned["source"] == CUT_LOCK and origin["masks"]["after"] == 6
    out = {}
    for a, arm in enumerate(CANDIDATES):
        for mode in LEARNED:
            name = "internal" if mode == "unpenalized" else mode.removesuffix("Mean")
            reader = "relationOff" if name == "off" else name
            entry = origin["results"][arm]["records"]["after"][name][2]
            key = entry["certificate"]
            assert entry["fit"] == list(range(8)) and entry["test"] == [8, 9, 10, 11]
            assert key == learned["results"][arm]["records"][name][2]["certificate"]
            train = learned["training"][key]
            model = "unpenalized" if mode == "unpenalized" else "penalized"
            point = train[model]["point"]
            z = torch.zeros(1080, dtype=torch.float64)
            assert len({j for j, _ in point}) == len(point)
            for j, v in point:
                assert 0 <= j < len(z) and v >= 0
                z[j] = v
            z = z.reshape(24, 9, 5)
            assert float(z.sum(-1).max()) <= 1 + 1e-12
            z = z / z.sum(-1, keepdim=True).clamp_min(1.0)
            if mode.endswith("Mean"):
                n = torch.tensor(train["counts"])
                w = n.double() / n.sum(-1, keepdim=True).clamp_min(1)
                w[n.sum(-1) == 0, 4] = 1
                z = (z * w.repeat(2, 1)[..., None]).sum(1, keepdim=True).expand_as(z)
            dist = torch.cat(((1 - z.sum(-1, keepdim=True)).clamp_min(0), z), -1)
            logits = dist.clamp_min(torch.finfo(z.dtype).tiny).log()
            out[a, mode] = (reader, z.new_tensor(entry["cuts"]), logits)
        for j in (1, 2):
            assert torch.equal(out[a, "off"][j], out[a, "internal"][j])
    return out


def changes(doc, t, prob, values, weights):
    # Compute only observable times. A later read is never used before its timestamp.
    steps = doc["steps"]
    due = steps[:, 5] + 2
    h, f, k = np.where(
        np.broadcast_to(np.arange(64) >= due[:, None, None], (256, 9, 64))
    )
    fresh = (steps[h, 6] > due[h]) & (steps[h, 6] <= k)
    seen = ((steps[h] > due[h, None]) & (steps[h] <= k[:, None])).any(1)
    assert not (fresh & ~seen).any()
    at = np.where(fresh, steps[h, 6], due[h])
    assert (at <= k).all()
    hit = (doc["flips"][h, f] & 32) != 0
    first_prob, now = [
        np.where(hit, prob[h, f, j], 1 - prob[h, f, j]) for j in (due[h], at)
    ]
    assert now.min() > 0 and now.max() < 1
    p, q, ba, ab = [doc[key][t, h, f, k] for key in ("one", "two", "ba", "ab")]
    fast = np.clip(p + (values[1, 1, t, h, f, k] - values[1, 0, t, h, f, k]), 0, 1)
    F = ab + 0.8 * (q - ab)
    odds = p + np.minimum(1, (1 - now) / now) * (F - p)
    diff = np.column_stack((q, fast, ba, ab, F, odds)) - p[:, None]
    agree = ((q > p) & (fast > p)) | ((q < p) & (fast < p))
    common = np.column_stack(
        (np.ones_like(p), hit, seen, fresh, agree, 2 * now - 1, now - first_prob)
    )
    initial = doc["indices"][0, t, h, f]
    current = doc["indices"][fresh.astype(int), t, h, f]
    # The gate uses the elapsed bin only. The model never uses donor IDs or targets.
    elapsed = k - due[h]
    common = np.column_stack((common, elapsed))
    assert (elapsed >= 0).all()
    _, keep, inv = np.unique(
        np.column_stack((common, initial, current)),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    inv = inv.ravel()
    np.testing.assert_array_equal(common[keep][inv], common)
    np.testing.assert_array_equal(initial[keep][inv], initial)
    np.testing.assert_array_equal(current[keep][inv], current)
    obs = torch.from_numpy(common[keep])
    indices = initial[keep], current[keep]
    assert np.array_equal(initial[~fresh], current[~fresh])
    for seed in range(5):
        out = np.zeros((3, len(METHODS), 256, 9, 64))
        for a in range(3):
            for mode in LEARNED:
                reader, cuts, logits = weights[a, mode]
                signal = np.tanh(
                    doc["signals"][a, seed, fit.data.METHODS.index(reader)]
                )
                u, v = [torch.from_numpy(signal[j]) for j in indices]
                if reader == "relationOff":
                    assert not u.any() and not v.any()
                gate = MaskedPhaseTrust(cuts[:, seed], mask=6)
                with torch.no_grad():
                    gate.logits.copy_(logits)
                    probs = gate.probabilities(obs, u, v)
                    if mode.endswith("Mean"):
                        assert torch.equal(
                            probs,
                            gate.probabilities(
                                obs, torch.zeros_like(u), torch.zeros_like(v)
                            ),
                        )
                assert (
                    probs.shape == (len(keep), 6)
                    and (probs.sum(-1) - 1).abs().max() < 1e-12
                )
                delta = (probs.numpy()[inv, 1:] * diff[:, 1:]).sum(-1)
                out[a, METHODS.index(mode), h, f, k] = delta
            out[a, METHODS.index("F"), h, f, k] = F - p
            out[a, METHODS.index("odds"), h, f, k] = odds - p
        yield out


def commitment(i, doc, values):
    prob, _ = inputs(i, doc)
    weights = coefficients(i)
    hashes, checks, clocks = [], [], []
    retained = METHODS.index("first")
    for t in range(2):
        clocks.append(old.clock_check(prob[t], doc["steps"], doc["flips"]))
        for delta in changes(doc, t, prob[t], values, weights):
            rows = doc["one"][t] + delta
            assert rows.shape == (3, 13, 256, 9, 64)
            assert rows.min() > -1e-12 and rows.max() < 1 + 1e-12
            assert not delta[:, retained].any()
            np.testing.assert_array_equal(rows[0, retained:], rows[1, retained:])
            np.testing.assert_array_equal(rows[1, retained:], rows[2, retained:])
            count, err = raw.common.factor.panel.prefix.audit(
                np.moveaxis(rows.reshape(39, 256, 9, 64), 0, -1),
                doc["steps"],
                doc["flips"],
            )
            assert count > 0 and err < 1e-10
            hashes.append(raw.digest(rows))
            checks.append(float(err))
    assert len(hashes) == 10
    return {
        "hashes": hashes,
        "clocks": clocks,
        "prefixMax": max(checks),
        "prob": raw.digest(doc["prob"]),
        "late": int((doc["steps"][:, 6] > doc["steps"][:, 5] + 2).sum()),
        "weights": LOCK,
        "boundaries": CUT_LOCK,
    }


def verify(i, gemma, create=False):
    d, f, cross, _ = export.load(i)
    doc = raw.combine(d, f, cross, gemma)
    with patch.object(budget, "pred", pred):
        audit = budget.audit(i)
    audit["trial"] = 5241 + i
    record = {
        "run": 5255 + i,
        "registration": value.REG,
        "source": pred.sha(value.path(i)),
        "gemma": pred.sha(export.RESULT),
        "budget": audit,
        "duration": pred.sha(duration.path(i)),
        **commitment(i, doc, duration.verify(i)),
    }
    assert audit["laterHistories"] == record["late"]
    if create:
        with path(i).open("x") as out:
            print(
                json.dumps(record, sort_keys=True, indent=2, allow_nan=False), file=out
            )
    assert record == json.loads(path(i).read_text())
    return doc, record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    torch.set_num_threads(1)
    gemma, meta = export.verify()
    assert meta["sha256"] == pred.sha(export.RESULT)
    for j, scores in enumerate(gemma):
        _, result = verify(j, scores, args.create)
        print(j, result["prefixMax"], pred.sha(path(j)), flush=True)
