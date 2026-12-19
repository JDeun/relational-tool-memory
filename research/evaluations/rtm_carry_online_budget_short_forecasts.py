"""R4527-4530. Reconstruct all decisions and hash each panel before requesting labels."""

import hashlib
import json

import numpy as np
import rtm_carry_online_budget_centered_port_score as port
import rtm_carry_online_budget_short_export as export
import torch

pred = export.pred
common = pred.common
old = common.factor.seal
sha = pred.sha
ROOT = pred.ROOT
CANDIDATES = ("Qwen4388", "Gemma4388", "Qwen4476")
METHODS = (
    "internal",
    "direct",
    "relationOff",
    "linearized",
    "mlp",
    "untied",
    "F",
    "first",
    "R4164",
)
EXTRA = ("heldInternal", "heldDirect")
SCHEDULES = old.SCHEDULES
SEEDS = (454001, 454002)


def combine(d, f, cross, gemma):
    assert sha(port.base.TABLE) == port.base.TABLE_LOCK
    table = np.asarray(
        json.loads(port.base.TABLE.read_text())["development"]["direction"]["beta"]
    )
    assert table.shape == (256,) and 0 <= table.min() <= table.max() <= 1
    assert sha(pred.routed.CONTROL) == pred.routed.LOCK
    coef = np.array(
        [r["fraction"] for r in json.loads(pred.routed.CONTROL.read_text())["fitted"]]
    )
    primary, routed, prior = f["scores"]
    full = np.stack([z[:, [0, 1, 5, 4, 3]] for z in (primary, primary, routed)])
    assert gemma.shape == (5, 3, len(f["x"]), 2)
    full[1][:, [0, 2, 3]] = gemma
    assert not full[:, :, 2].any()
    independent = f["independent"][[0, 0, 1]]
    raw = np.concatenate([full, independent[:, :, None]], axis=2)
    assert np.isfinite(raw).all()
    np.testing.assert_array_equal(raw[0][:, [1, 4, 5]], raw[1][:, [1, 4, 5]])
    first = f["initial_index"].reshape(2, 256, 9)
    last = first.copy()
    use = f["use"]
    np.testing.assert_array_equal(use, d["steps"][:, 6] > d["steps"][:, 5] + 2)
    last[:, use] = f["refresh_index"].reshape(2, -1, 9)
    error = f["grid"][..., 5, 0]
    return {
        "signals": raw,
        "indices": np.stack([first, last]),
        "steps": d["steps"],
        "flips": d["flips"],
        "one": f["one"],
        "two": f["pairs"][..., 5, :],
        "ab": cross[0],
        "ba": cross[1],
        "error": error,
        "prob": old.allocation(error),
        "table": table,
        "coef": coef,
        "reference": prior[:, 0],
    }


def forecasts(doc, t, seed):
    p, q, ab, ba = [doc[k][t] for k in ("one", "two", "ab", "ba")]
    fixed = ab + 0.8 * (q - ab)
    move = fixed - p
    u, v = doc["steps"][:, 5, None, None] + 2, doc["steps"][:, 6, None, None]
    time = np.arange(64)
    late = (v > u) & (time >= v)
    age = (time - np.where(late, v, u)).clip(0)
    base = doc["table"][2 * (age + 64 * late) + (move > 0)]
    first, last = doc["indices"][:, t]
    positions = np.where(late, last[..., None], first[..., None])
    sig = np.tanh(doc["reference"][seed])[positions, (move < 0).astype(int)]
    reference = p + move * (base * (1 - abs(sig)) + np.maximum(sig, 0))
    gate = pred.routed.route.conflict(p, q, ab, ba)
    z = doc["signals"][:, seed]
    frac = -np.tanh(z.clip(max=0))
    signal = np.tanh(z[2])
    frac[2] = doc["coef"] * (1 - abs(signal)) + np.maximum(signal, 0)
    assert frac.min() >= 0 and frac.max() <= 1

    def evaluate(rates, index):
        l, r = np.moveaxis(rates[:, :, index], -1, 0)
        y = l * (r * p + (1 - r) * ab) + (1 - l) * (r * ba + (1 - r) * q)
        y[2] = q + np.where(gate, l[2] * (ab - q), r[2] * (ba - q))
        return y

    active = evaluate(frac, positions)
    held = evaluate(frac[:, :2], first[..., None])
    constants = np.broadcast_to(np.stack([fixed, p, reference]), (3, 3, *p.shape))
    out = np.concatenate([active, constants, held], 1)
    assert (
        out.shape == (3, 11, 256, 9, 64)
        and out.min() >= -1e-12
        and out.max() <= 1 + 1e-12
    )
    assert np.max(np.abs(np.where(time < u, out - p, 0))) < 1e-14
    assert not np.where(late, 0.0, out[:, :2] - held).any()
    np.testing.assert_array_equal(out[0, [1, 4, 5, 10]], out[1, [1, 4, 5, 10]])
    np.testing.assert_array_equal(active[:2, 2], np.stack([q, q]))
    np.testing.assert_allclose(
        active[2, 2],
        q + np.where(gate, doc["coef"][0] * (ab - q), doc["coef"][1] * (ba - q)),
        atol=1e-15,
        rtol=0,
    )
    return out


def digest(values):
    return hashlib.sha256(
        np.ascontiguousarray(values, dtype="<f8").tobytes()
    ).hexdigest()


def commitment(doc):
    hashes = []
    checks = []
    for t in range(2):
        for seed in range(5):
            rows = forecasts(doc, t, seed)
            count, err = common.factor.panel.prefix.audit(
                np.moveaxis(rows.reshape(33, 256, 9, 64), 0, -1),
                doc["steps"],
                doc["flips"],
            )
            assert count > 0 and err < 1e-10
            checks.append(float(err))
            hashes.append(digest(rows))
    return {
        "hashes": hashes,
        "prefixMax": max(checks),
        "prob": digest(doc["prob"]),
        "late": int((doc["steps"][:, 6] > doc["steps"][:, 5] + 2).sum()),
    }


def replay():
    # No independent outcomes. Reconstruct known R3456 rows with the new forecast code.
    with (
        np.load(common.old.data.PATH) as z,
        np.load(common.old.PATH) as f,
        np.load(common.factor.output(2)) as c,
    ):
        d, base, cross = dict(z), dict(f), c["cross"]
    x = common.compact(d, base, cross[0])
    base.update(x)
    with np.load(pred.NORMAL) as f:
        channels = pred.transform(x["x"], f)
    with np.load(pred.dual.train.PATH) as f:
        order = np.full(len(x["x"]), -1, int)
        for stage in ("initial", "refresh"):
            key = stage + "_index"
            order[x[key]] = f["3456_" + key]
            np.testing.assert_array_equal(order[x[key]], f["3456_" + key])
        assert order.min() >= 0
        np.testing.assert_array_equal(channels.reshape(-1, 16), f["x"][order])
    scores = []
    pred.locks()
    for training in pred.MODELS:
        blocks = []
        for seed in pred.dual.train.SEEDS:
            with np.load(training.output(seed)) as f:
                blocks.append(f["scores"][:, order])
        scores.append(np.stack(blocks))
    base["scores"] = np.stack(scores)
    base["independent"] = pred.untied(channels)
    # Duplicate Qwen for a shape-only test, never use this stand-in in the trial.
    fixture = scores[0][:, [0, 5, 4]]
    return combine(d, base, cross, fixture)


def check():
    doc = replay()
    recorded = commitment(doc)
    panel = list(port.score.prior.panels())[2]
    assert panel[0] == 3456
    np.testing.assert_array_equal(doc["one"], panel[1])
    np.testing.assert_allclose(doc["prob"], panel[3], rtol=0, atol=1e-15)
    masks = list(port.score.study.old.metadata())[2][2]
    refs = [
        json.loads((ROOT / f"rtm-autoresearch-{s[0]}.json").read_text())
        for s in pred.SOURCES
    ]
    errors = []
    for t, s in enumerate(SCHEDULES):
        value = np.zeros((3, 11, 256, 64))
        y = panel[4][:, None]
        for seed in range(5):
            outputs = forecasts(doc, t, seed)
            np.testing.assert_array_equal(outputs[0], outputs[1])
            loss = (doc["one"][t] - y) ** 2 - (outputs - y) ** 2
            value += (loss * doc["prob"][t, :, :, None]).sum(3) / 5
        for j, env in enumerate(("usual", "shifted")):
            for name, flag in masks.items():
                key = f"3456/{env}/{s}/{name}"
                mask = flag & (np.arange(256)[:, None] // 128 == j)
                row = value[:, :, mask].mean(-1)
                for pos, r, cols in (
                    (0, refs[0], [0, 1, 5, 4, 3, 10, 9, 6, 11]),
                    (2, refs[1], [0, 1, 5, 4, 3, 6, 11, 10, 12]),
                ):
                    errors.append(
                        abs(row[pos, :9] - np.array(r["rows"][key])[cols]).max()
                    )
    assert len(errors) == 48 and max(errors) < 2e-15
    print(
        "R3456 two candidates and duplicated fixture",
        max(errors),
        recorded["prefixMax"],
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
