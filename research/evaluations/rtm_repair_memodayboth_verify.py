"""R8647. Rebuild fitted heads, native writes, source interventions and matched costs."""

import numpy as np
import rtm_repair_memodayboth_data as data
from rtm_repair_memodayboth_cost import recount as meter
from rtm_repair_memodayboth_grade import recount
from rtm_repair_memodayboth_lex import margins
from rtm_repair_memodayboth_math import audit
from rtm_repair_memodaycontext_recount import _recover
from rtm_repair_memodayscope_math import _compare
from rtm_repair_memodayscope_score import stack


def native(raw, ep):
    gaps = raw["logits"][..., 0] - raw["logits"][..., 1]
    margin = gaps[:, 0] - gaps[:, 1]
    np.testing.assert_array_equal(margin, raw["margin"])
    idx = np.arange(120)
    pos = idx * 512 // 120
    choice = ep["test"][idx % 32, (margin[:, pos] < 0).astype(int)]
    v = raw["values"]
    sample = v[np.arange(3)[:, None], pos, choice]
    ref = np.concatenate([raw["logits"][:, :, pos], sample[:, None]], axis=1)
    err, changed = _compare(ref, raw["live"])
    e = 0
    diff = 0
    for i, key in enumerate(("wrong", "restored")):
        days = ep[key][:, (margin < 0).astype(int)].transpose(1, 2, 0)
        written = v[np.arange(3)[:, None, None], np.arange(512)[:, None], days]
        reported = raw["receipt"][:, i]
        e = max(e, float(np.max(np.abs(written - reported))))
        diff += np.count_nonzero(written.argmax(-1) != reported.argmax(-1))
    return {
        "liveError": err,
        "liveChanges": changed,
        "receiptError": np.array(e),
        "receiptChanges": np.array(diff),
        "liveValid": np.asarray(
            e < 0.003 and err.max() < 0.003 and not changed.any() and diff == 0
        ),
    }


def regenerate(raw, pairs, lex):
    dates = raw["values"].argmax(-1)
    z = raw["u"] + raw["v"]
    rows = []
    signs = []
    for i in range(3):
        m = np.stack(
            [
                raw["margin"][i],
                raw["prior"][i],
                z[:, 0],
                raw["single"][:, 0],
                raw["difference"][i],
                raw["shared"][i],
                z[:, 1],
                lex,
            ]
        )
        pred = np.empty((9, 512, 32), dtype=np.int64)
        for j, x in enumerate(m):
            choice = pairs[:, np.where(x >= 0, 0, 1)].T
            pred[j if j < 7 else 8] = (
                dates[i, np.arange(512)[:, None], choice]
                if j in (0, 1, 4, 5)
                else choice
            )
        pred[7] = raw["off"].argmax(-1)[:, None]
        rows.append(pred)
        signs.append(m >= 0)
    return np.stack(rows), np.stack(signs)


def report():
    public, ep, locked, score = [data.read(i) for i in (8641, 8642, 8645, 8646)]
    from rtm_repair_memodayboth_cases import TEST

    index = {s: i for i, s in enumerate(data.render(TEST)["prompts"])}
    order = np.array([index[x] for x in public["prompts"]])
    np.testing.assert_array_equal(order, data.permutation())
    pairs = _recover(ep, "test")
    old = data.old.prior.read(8624)
    lex = margins(public["train"], ep["label"], public["marked"])
    check = recount(locked["prediction"][:, :, :, np.argsort(order)], pairs)
    for k, v in check.items():
        np.testing.assert_allclose(score[k], v, atol=1e-10, rtol=0, err_msg=k)
    rows = []
    for i, name in enumerate(data.MODELS):
        raw = data.read(8643 + i)
        for k in ("learned", "internal_v", "orientation"):
            np.testing.assert_array_equal(ep[name + "_" + k], old[name + "_" + k])
        report = audit(raw, ep, name)
        report.update(native(raw, ep))
        pred, signs = regenerate(raw, pairs, lex)
        np.testing.assert_array_equal(pred, locked["prediction"][i])
        np.testing.assert_array_equal(signs, locked["score"][i] >= 0)
        changed = np.zeros(4, dtype=np.int64)
        for b, orders in enumerate(raw["timedOrder"]):
            for j, oid in enumerate(orders):
                changed += pred[0, :4, 8 * b + j, oid] != raw["timedPred"][b, :, j]
        np.testing.assert_array_equal(changed, locked["timedChanges"][i])
        for k, x in meter(raw, check["target"][order[:256]], changed == 0).items():
            np.testing.assert_allclose(x, score["cost_" + k][i], atol=1e-10, rtol=1e-12)
        restore = raw["receipt"][:, 1].argmax(-1)
        np.testing.assert_array_equal(
            (restore != pred[:, 0]).sum((1, 2)), score["restoration"][i]
        )
        rows.append(report)
    out = stack(rows)
    valid = (
        out["mathValid"]
        & out["liveValid"]
        & ~score["restoration"].any(1)
        & ~score["disabled"].any(1)
        & score["cost_valid"].all(1)
    )
    out.update(
        valid=valid,
        advance=valid & score["improved"],
        intrinsic=valid & score["unique"],
        efficient=valid & score["efficient"],
        aboveLex=valid & score["unique"] & score["lexical"],
    )
    return {
        "run": 8647,
        "registration": data.REG,
        "sources": [data.PINS[i] for i in (8624, *range(8641, 8647))],
        "layout": "Independent eigensolve, signed decisions, fresh native checks, changed receipts and integer counter audit.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8647, "verify"), *report())
