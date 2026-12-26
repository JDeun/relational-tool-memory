"""R4115-4118. Reconstruct all decisions and hash each panel before requesting labels."""

import hashlib
import json

import numpy as np
import rtm_carry_online_budget_centered_port_score as port
import rtm_carry_online_budget_frozen_export as export
import torch

pred = export.pred
common = pred.common
old = common.factor.seal
sha = pred.sha
ROOT = pred.ROOT
CANDIDATES = ("Qwen3944", "Gemma3944", "Qwen4052")
METHODS = ("internal", "direct", "relationOff", "linearized", "mlp", "F", "first")
SCHEDULES = old.SCHEDULES
SEEDS = (412401, 412402)


def combine(d, f, ab, gemma):
    assert sha(port.base.TABLE) == port.base.TABLE_LOCK
    table = np.asarray(
        json.loads(port.base.TABLE.read_text())["development"]["direction"]["beta"]
    )
    assert table.shape == (256,) and 0 <= table.min() <= table.max() <= 1
    source, learned = f["scores"]
    raw = np.stack([a[:, [0, 1, 5, 4, 3]] for a in (source, source, learned)])
    assert gemma.shape == (5, 3, len(f["x"]), 2)
    raw[1][:, [0, 2, 3]] = gemma
    assert not raw[:, :, 2].any() and np.isfinite(raw).all()
    np.testing.assert_array_equal(raw[0][:, [1, 4]], raw[1][:, [1, 4]])
    first = f["initial_index"].reshape(2, 256, 9)
    last = first.copy()
    use = f["use"]
    np.testing.assert_array_equal(use, d["steps"][:, 6] > d["steps"][:, 5] + 2)
    last[:, use] = f["refresh_index"].reshape(2, -1, 9)
    error = f["grid"][..., 5, 0]
    return {
        "signals": np.tanh(raw),
        "indices": np.stack([first, last]),
        "steps": d["steps"],
        "flips": d["flips"],
        "one": f["one"],
        "two": f["pairs"][..., 5, :],
        "ab": ab,
        "error": error,
        "prob": old.allocation(error),
        "table": table,
    }


def forecasts(doc, t, seed):
    p, q, ab = [doc[k][t] for k in ("one", "two", "ab")]
    fixed = ab + 0.8 * (q - ab)
    move = fixed - p
    u, v = doc["steps"][:, 5, None, None] + 2, doc["steps"][:, 6, None, None]
    time = np.arange(64)
    late = (v > u) & (time >= v)
    offset = (time - np.where(late, v, u)).clip(0)
    base = doc["table"][2 * (offset + 64 * late) + (move > 0)]
    first, last = doc["indices"][:, t]
    positions = np.where(late, last[..., None], first[..., None])
    # Direction slots are read together. The current observable move selects a slot.
    signal = doc["signals"][:, seed]
    s = signal[:, :, positions, (move < 0).astype(int)]
    beta = base + s * np.where(s < 0, base, 1 - base)
    updated = p + beta * move
    result = np.concatenate(
        (updated, np.broadcast_to(np.stack([fixed, p]), (3, 2, *p.shape))), axis=1
    )
    assert result.shape == (3, 7, 256, 9, 64)
    assert (
        0 <= beta.min() <= beta.max() <= 1
        and result.min() >= -1e-12
        and result.max() <= 1 + 1e-12
    )
    assert not np.where(time < u, result - p, 0).any()
    np.testing.assert_array_equal(
        result[:, 2], np.broadcast_to(p + base * move, result[:, 2].shape)
    )
    np.testing.assert_array_equal(result[0, [1, 4]], result[1, [1, 4]])
    return result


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
                np.moveaxis(rows.reshape(21, 256, 9, 64), 0, -1),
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
        d, base, ab = dict(z), dict(f), c["cross"][0]
    x = common.compact(d, base, ab)
    base.update(x)
    with np.load(pred.NORMAL) as f:
        channels = pred.transform(x["x"], f)
    with np.load(port.export.PATH) as f:
        data = dict(f)
    gemma, meta = port.read(export.MODEL, data)
    assert (
        meta["sha256"]
        == "1410d633eef673728e954735f2102399c0ffdce50eb632f42f33cebe6c3ed300"
    )
    with np.load(pred.dual.train.PATH) as f:
        order = np.empty(len(x["x"]), int)
        order.fill(-1)
        for stage in ("initial", "refresh"):
            key = stage + "_index"
            order[x[key]] = f["3456_" + key]
            np.testing.assert_array_equal(order[x[key]], f["3456_" + key])
        assert order.min() >= 0
    np.testing.assert_array_equal(channels[0], data["x"][order])
    scores = []
    pred.locks()
    for training in pred.MODELS:
        blocks = []
        for seed in pred.dual.train.SEEDS:
            with np.load(training.output(seed)) as f:
                blocks.append(f["scores"][:, order])
        scores.append(np.stack(blocks))
    base["scores"] = np.stack(scores)
    return combine(d, base, ab, gemma[:, :, order])


def check():
    doc = replay()
    forecast_hashes = commitment(doc)
    table = ROOT / "rtm-autoresearch-3960-centered-port.json"
    assert (
        sha(table) == "cbb269c468a81a1d69b7b8a689bf1b4f90d829860fc0781f97c3e03b5b43008e"
    )
    gemma = json.loads(table.read_text())["models"][export.MODEL]
    ref = [
        json.loads((ROOT / f"rtm-autoresearch-{s[0]}.json").read_text())
        for s in pred.SOURCES
    ]
    panel = list(port.score.prior.panels())[2]
    assert panel[0] == 3456
    np.testing.assert_array_equal(doc["one"], panel[1])
    np.testing.assert_allclose(doc["prob"], panel[3], rtol=0, atol=1e-15)
    masks = list(port.score.study.old.metadata())[2][2]
    errors = []
    for t, schedule in enumerate(SCHEDULES):
        first = doc["one"][t]
        y = panel[4][:, None]
        value = np.zeros((3, 7, 256, 64))
        for seed in range(5):
            forecasts_t = forecasts(doc, t, seed)
            loss = (first - y) ** 2 - (forecasts_t - y) ** 2
            value += (loss * doc["prob"][t, :, :, None]).sum(3) / 5
        for j, env in enumerate(("usual", "shifted")):
            for name, flag in masks.items():
                key = f"{env}/{schedule}/{name}"
                mask = flag & (np.arange(256)[:, None] // 128 == j)
                row = value[:, :, mask].mean(-1)
                for i, r in zip((0, 2), ref, strict=True):
                    source = np.array(r["trials"]["3456"]["rows"][key])
                    errors.append(abs(row[i] - source[[0, 1, 5, 4, 3, 9, 10]]).max())
                target = np.array(gemma["trials"]["3456"]["rows"][key])
                errors.append(
                    abs(row[1, [0, 1, 2, 3, 5, 6]] - target[[0, 1, 2, 3, 5, 6]]).max()
                )
    assert len(errors) == 72 and max(errors) < 2e-15
    print("R3456 replay", max(errors), forecast_hashes["prefixMax"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
