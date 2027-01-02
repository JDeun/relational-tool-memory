"""R8701. Independent receipt decoding, slot histories, panel replay and cost gates."""

import numpy as np
import rtm_repair_memodaycycle_data as data
from rtm_repair_memodaycycle_stats import recount
from rtm_repair_memodaystatus_check import _decode, _source
from rtm_repair_memodaysubject_swap import _exchange


def verify_sequence(x):
    align = np.argsort(x["slot"], axis=-1)
    for key in ("slot", "orders"):
        np.testing.assert_array_equal(
            np.sort(x[key], axis=-1), np.tile(np.arange(128), (8, 1))
        )
    ids = np.take_along_axis(x["notice"], align, axis=-1)
    if len(np.unique(ids)) != 256:
        raise AssertionError("Need 256 different policies")
    for j in (0, 4):
        for row in ids[j + 1 : j + 4]:
            np.testing.assert_array_equal(row, ids[j])
    for a, b in zip(*ids[::4], strict=True):
        assert _exchange(x["test"][a]) == x["test"][b]
    orders = np.take_along_axis(x["orders"], align, axis=-1)
    if np.any(orders[0] // 4 == orders[1] // 4):
        raise AssertionError("Account reused at second query")
    for j in range(2, 8):
        np.testing.assert_array_equal(orders[j], orders[int(j != 4)])
    for block in x["plan"].reshape(-1, 4, 4):
        for axis in (0, 1):
            np.testing.assert_array_equal(
                np.sort(block, axis=axis),
                np.broadcast_to(
                    np.arange(4).reshape((4, 1) if axis == 0 else (1, 4)), block.shape
                ),
            )


def decisions(raw, role, notice, correction, dates):
    flip = correction % 2 * 2 + correction // 2
    order = data.prior.prior.permutation()
    swap = np.argsort(order)[order[notice] ^ 2]
    scores = _source(raw["logits"][0])
    margin = scores[notice, correction] + scores[swap, flip]
    mask = margin < 0
    col = np.where(mask, dates[..., 1], dates[..., 0])
    written = raw["values"][0, notice, col].argmax(-1)
    readers = [written, col]
    for k in (3, 0):
        use_other = role[k, notice] < 0
        choose = np.where(use_other, correction % 2, correction // 2)
        readers.append(np.where(choose == 0, dates[..., 0], dates[..., 1]))
    return np.stack(readers)


def report():
    x, ep, p, out = [data.read(n) for n in (8695, 8696, 8699, 8700)]
    verify_sequence(x)
    grid = _decode(ep)[x["orders"]]
    notice = x["notice"]
    acct = x["orders"] // 4
    dates = ep["dates"][acct]
    rule = data.prior.prior.permutation()[notice] % 4
    same = np.where(rule < 2, grid // 2, grid % 2) == rule % 2
    target = np.where(same, dates[..., 0], dates[..., 1])
    np.testing.assert_array_equal(target, out["target"])
    past = ep["histFlags"][notice, acct]
    promise = ep["histDates"][notice, acct, 0]
    wrong = ep["damaged"][notice, acct]
    usual = ep["histDay"][notice, acct]
    np.testing.assert_array_equal(usual + wrong, ep["histDates"][notice, acct].sum(-1))
    np.testing.assert_array_equal(
        usual == promise, np.where(rule < 2, past[..., 0], past[..., 1]) == rule % 2
    )
    prior = 2 * past[..., 0] + past[..., 1]
    reverse = (promise != usual) ^ (np.arange(8)[:, None] % 4 == 2)
    code = grid ^ prior ^ (3 * reverse)
    slots = x["slot"]
    role = data.prior.prior.read(8685)["role"]
    gates = []
    for i in range(2):
        raw = data.read(8697 + i)
        model = data.prior.prior.read(8683 + i)
        rebuilt = decisions(model, role[i], notice, code, dates)
        np.testing.assert_array_equal(rebuilt, p["expected"][i])
        actual = np.stack(
            [np.concatenate(raw["timedPred"][:, j]) for j in range(4)]
        ).reshape(4, 8, 128)
        np.testing.assert_array_equal(actual, p["observed"][i])
        np.testing.assert_array_equal(raw["plan"], x["plan"])
        np.testing.assert_array_equal(raw["calls"].sum(axis=0), np.full(4, 3072))
        if raw["payload"][0] <= 1024 or not (raw["payload"][1:] == 1024).all():
            raise AssertionError("Unexpected retained scalar precision")
        saved = {}
        for r in range(8):
            missing = np.zeros(16, dtype=int)
            for j, slot in enumerate(slots[r]):
                text = x["test"][notice[r, j]]
                if saved.get(slot) != text:
                    missing[j // 8] += 1
                    saved[slot] = text
            np.testing.assert_array_equal(
                raw["misses"][16 * r : 16 * r + 16],
                np.repeat(missing[:, None], 4, axis=1),
            )
        old = notice[0, slots[0].argsort()[slots[4]]]
        stale = decisions(model, role[i], old, code[4], dates[4])
        np.testing.assert_array_equal(stale, p["stale"][i])
        for j, (start, end) in enumerate(((0, 1), (2, 3), (0, 4))):
            changes, hits = np.zeros((2, 4), dtype=int)
            for r in [end] if end == 4 else [end, end + 4]:
                t = r - end + start
                past_answer = (
                    stale if end == 4 else actual[:, t][:, slots[t].argsort()[slots[r]]]
                )
                hits += (past_answer == target[r]).sum(1)
                changes += (past_answer != actual[:, r]).sum(1)
            np.testing.assert_array_equal(hits, out["staleHits"][i, j])
            np.testing.assert_array_equal(changes, out["staleChanges"][i, j])
        q = recount(raw, rebuilt, target)
        for k, v in q.items():
            np.testing.assert_allclose(v, out[k][i], rtol=1e-12, atol=1e-10)
        restored = np.ones(4, dtype=bool)
        for r in (1, 5):
            restored &= (
                actual[:, r] == actual[:, r + 2][:, slots[r + 2].argsort()[slots[r]]]
            ).all(axis=-1)
        np.testing.assert_array_equal(restored, out["restored"][i])
        ok = restored & (q["mismatch"][0] == 0)
        np.testing.assert_array_equal(ok, out["valid"][i])
        gates.append(
            ok.all()
            and all(
                q["interval"][g, j - 1, 1] < 1
                and q["batchMs"][g, 0, 1] <= q["batchMs"][g, j, 1]
                and q["correctPerSecond"][g, 0] > q["correctPerSecond"][g, j]
                and q["incrementMiB"][g, 0] <= q["incrementMiB"][g, j]
                for g in (0, 6)
                for j in (2, 3)
            )
        )
    np.testing.assert_array_equal(gates, out["efficient"])
    return {
        "run": 8701,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8683, 8684, 8685, *range(8695, 8701))],
        "layout": "Check all slot changes, receipt interventions, stale policies, dates, group totals, resource gates and bootstrap intervals.",
    }, {
        "valid": out["valid"],
        "restored": out["restored"],
        "efficient": np.asarray(gates),
        "verified": np.asarray(True),
    }


if __name__ == "__main__":
    data.io.save(data.file(8701, "verify"), *report())
