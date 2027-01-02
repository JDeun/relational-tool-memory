"""REDSTART. Fit on the disjoint tool split, before current reports exist."""

import numpy as np
import rtm_repair_memodaydory_redstart_policy as p
import torch
from rtm_repair_memodaydory_eider_read import estimate, lexical_estimate
from rtm_repair_memodaydory_pintail_policy import adjusted, calibration
from rtm_repair_memodaydory_pochard_fit import as_dict, same


def join(a, b, repeats):
    return torch.cat([a.reshape(-1, repeats, 2), b.reshape(-1, repeats, 2)], -1)


def heads(cache, train, tools, arrays):
    n = len(tools)
    ids = torch.tensor(tools)
    y = torch.tensor(train["parts"], dtype=torch.double)
    data, oof = {}, {}

    def learn(name, x, quadratic=True):
        copies = x.shape[1]
        groups = ids.repeat_interleave(copies)
        targets = y.repeat_interleave(copies, 0)
        rows = x.flatten(0, 1)
        estimator = lexical_estimate if name in ("lex", "tri") else estimate
        a = estimator(
            name + "Cmd",
            rows[:, :2].flatten(0, 1),
            targets[:, :2].flatten(),
            groups.repeat_interleave(2),
            quadratic,
            arrays,
            copies=copies,
        )
        b = estimator(
            name + "End",
            rows[:, 2],
            targets[:, 2:],
            groups,
            quadratic,
            arrays,
            copies=copies,
        )
        for j, dest in enumerate((data, oof)):
            v = join(a[j], b[j], copies)
            dest[name] = (v[:, 0] if copies == 1 else v).tolist()

        def read(x):
            z = x.flatten(0, 1)
            return join(a[2](z[:, :2].flatten(0, 1)), b[2](z[:, 2]), copies).tolist()

        return read

    learn("tri", torch.from_numpy(cache["tri"])[:, None])
    cal = calibration(oof["tri"], train["parts"])
    arrays["calibration"] = np.asarray(cal)
    data["word"] = [
        [adjusted(row[j], j, cal) for j in (0, 1)] + row[2:] for row in data["tri"]
    ]
    raw = torch.from_numpy(cache["fields"])
    for j, k in enumerate(("emb", "l0", "l2", "l4")):
        learn(k, raw[j, :, None])
    learn("lin4", raw[3, :, None], False)
    for k in ("isolated", "position", "masked"):
        data[k] = estimate(k, torch.from_numpy(cache[k]), y[:, 2:], ids, False, arrays)[
            0
        ].tolist()
    native = learn("small", torch.from_numpy(cache["small"]))
    learn("group", torch.from_numpy(cache["group"]))
    learn("retrain", torch.from_numpy(cache["removed"]))
    for key in ("fixed", "removed", "value", "output", "fold"):
        data[key] = native(torch.from_numpy(cache[key][n:]))
    data["unknown"] = cache["unknown"][n:].tolist()
    if any(len(v) != len(data["tri"]) for v in data.values()):
        raise ValueError("Misaligned readings")
    return data


def compile_rows(data, hv, info):
    contexts = [
        [
            p.belief(hv["audit"][t][m], hv["paired"][t][m], hv["triples"][t][m])
            for m in (0, 1)
        ]
        for t in range(8)
    ]
    return [
        (
            {k: v[i] for k, v in data.items()},
            contexts[t],
            tuple(map(int, info[i, :, 1])),
        )
        for i, t in enumerate(hv["tools"])
    ]


def decisions(rows, name, roles, parent=None):
    answers = []
    scores = []
    costs = []
    for i, (values, ctx, sign) in enumerate(rows):
        result = [
            p.compile_one(
                name,
                values,
                ctx[m],
                int(roles[i, m]),
                sign[m],
                None if parent is None else parent["action"][i][m],
            )
            for m in (0, 1)
        ]
        a, b, c = zip(*result, strict=True)
        answers.append(a)
        scores.append(b)
        costs.append(c)
    return (
        as_dict(answers),
        np.asarray(scores, dtype=np.float64),
        np.asarray(costs, dtype=np.int16),
    )


@torch.no_grad()
def fit(cache, train, histories):
    from rtm_repair_memodaydory_redstart_grade import ARMS

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ht, hv = histories
    n = len(ht["tools"])
    info = cache["info"]
    if len(info) != n + len(hv["tools"]) or not np.array_equal(
        np.take_along_axis(np.asarray(train["forced"]), info[:n, :, 0], axis=1),
        np.asarray(train["observed"]),
    ):
        raise ValueError("Training source mismatch")
    arrays = {"nonzero": cache["nonzero"], "lengths": cache["lengths"][n:]}
    data = heads(cache, train, ht["tools"], arrays)
    rows = compile_rows(data, hv, info[n:])
    roles, new, undo, again = cache["roles"]
    if not same(roles, info[n:, :, 0]) or not same(1 - roles, new):
        raise ValueError("Unexpected re-inferred source")
    pred = {}
    for name in ARMS:
        pred[name], arrays["score_" + name], arrays["cost_" + name] = decisions(
            rows, name, roles, pred[p.LOCK[name]] if name in p.LOCK else None
        )
    independent = undone = reapplied = True
    for name, control in (("internal", "offNext"), ("full", "removed")):
        revised, score, cost = decisions(rows, name, new)
        after, _, _ = decisions(rows, control, new, revised)
        for label, table in (
            ("revised_" + name, revised),
            ("revised_" + control, after),
        ):
            for k in ("action", "route", "bits"):
                arrays[label + "_" + k] = np.asarray(table[k], dtype=np.int64)
        if name == "internal":
            arrays["editNew"] = score
            for tag, table in (
                ("New", revised),
                ("Undo", decisions(rows, name, undo)[0]),
                ("Again", decisions(rows, name, again)[0]),
            ):
                for k in ("action", "route", "bits"):
                    arrays["edit" + tag + "_" + k] = np.asarray(
                        table[k], dtype=np.int64
                    )
        prev, r, c = decisions(rows, name, undo)
        undone &= (
            pred[name] == prev
            and same(r, arrays["score_" + name])
            and same(c, arrays["cost_" + name])
        )
        rep, r, c = decisions(rows, name, again)
        reapplied &= revised == rep and same(score, r) and same(cost, c)
        # Recompute on each isolated tool/mode. Each row has its own source,
        # observation channel and choice. Only alternatives are shared.
        for t in range(8):
            for m in (0, 1):
                subset = (np.asarray(hv["tools"])[:, None] == t) & (np.arange(2) == m)
                if not subset.any():
                    raise ValueError("Missing tool-mode")
                one, raw, work = decisions(rows, name, np.where(subset, new, roles))
                independent &= same(raw[subset], score[subset]) and same(
                    raw[~subset], arrays["score_" + name][~subset]
                )
                independent &= same(work[subset], cost[subset]) and same(
                    work[~subset], arrays["cost_" + name][~subset]
                )
                for k in one:
                    expected = np.asarray(pred[name][k]).copy()
                    expected[subset] = np.asarray(revised[k])[subset]
                    independent &= bool(np.array_equal(np.asarray(one[k]), expected))
    flags = {
        "otherRead": bool(independent),
        "restoredRead": bool(undone),
        "reappliedRead": bool(reapplied),
        "scoresMove": not same(arrays["score_internal"], arrays["editNew"]),
        "foldAgreement": bool(
            np.max(np.abs(arrays["score_internal"] - arrays["score_fold"])) < 1e-8
        ),
        "foldFallback": bool(
            np.max(np.abs(arrays["score_full"] - arrays["score_fullFold"])) < 1e-8
        ),
        "fullAllEqual": pred["full"] == pred["fullFold"],
        "anyFallback": bool((arrays["cost_full"] & 12).any()),
        "anyTinyOnly": bool(((arrays["cost_full"] & 13) == 1).any()),
        "gateUsed": bool((arrays["cost_internal"] == 16).any()),
    }
    return pred, arrays, flags
