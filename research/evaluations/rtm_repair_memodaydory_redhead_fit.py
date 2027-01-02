"""REDHEAD. Fit without current reports or test labels. Group by training tool."""

import numpy as np
import rtm_repair_memodaydory_redhead_policy as r
import torch
from rtm_repair_memodaydory_gaff_ops import unit
from rtm_repair_memodaydory_goldeneye_fit import context, estimate, laws
from rtm_repair_memodaydory_pochard_fit import as_dict, same
from rtm_repair_memodaydory_redhead_grade import ARMS


def matches(fields, ids):
    """Rebuild the dictionary for every excluded tool or tool pair."""
    n = len(ids)
    cols = []
    for x in (fields[:, :2], fields[:, 2:3]):
        u = unit(x.double())
        k = x.shape[1]
        dot = u.flatten(0, 1) @ u[:n].flatten(0, 1).T
        match = (dot >= 1 - 1e-9).reshape(len(x), k, n, k).any(-1)
        pooled = [
            (match[:n] & (group[:, None, None] != group[None, None, :])).any(-1)
            for group in (ids, ids % 4)
        ]
        cols.append(torch.cat([match[n:].any(-1), *pooled]))
    result = torch.cat([*cols, cols[1]], dim=1)
    return result[: len(fields) - n], result[len(fields) - n :]


def join(a, b, repeats):
    return torch.cat([a.reshape(-1, repeats, 2), b.reshape(-1, repeats, 2)], -1)


def compile_heads(cache, train, tools):
    ids = torch.tensor(tools)
    n = len(ids)
    y = torch.tensor(train["parts"], dtype=torch.double)
    h = torch.from_numpy(cache["fields"])
    arrays, data, oof = {}, {}, {}

    def learn(name, x, quadratic):
        copies = x.shape[1]
        groups = ids.repeat_interleave(copies)
        targets = y.repeat_interleave(copies, 0)
        rows = x.flatten(0, 1)
        a = estimate(
            name + "Cmd",
            rows[:, :2].flatten(0, 1),
            targets[:, :2].flatten(),
            groups.repeat_interleave(2),
            quadratic,
            arrays,
        )
        b = estimate(
            name + "End", rows[:, 2], targets[:, 2:], groups, quadratic, arrays
        )
        for j, dest in enumerate((data, oof)):
            v = join(a[j], b[j], copies)
            dest[name] = (v[:, 0] if copies == 1 else v).tolist()

        def read(x):
            z = x.flatten(0, 1)
            return join(a[2](z[:, :2].flatten(0, 1)), b[2](z[:, 2]), copies).tolist()

        return read

    for j, (lin, quad) in enumerate(
        zip(("linear", "lin0", "lin2", "lin4"), ("quad", "l0", "l2", "l4"), strict=True)
    ):
        learn(lin, h[j, :, None], False)
        learn(quad, h[j, :, None], True)
    for name, dest, mask in zip(
        ("test", "oof"), (data, oof), matches(h[0], ids), strict=True
    ):
        arrays["match_" + name] = mask.numpy()
        dest["emb"] = np.where(mask.numpy(), dest["quad"], dest["linear"]).tolist()
    written = torch.from_numpy(cache["written"])
    # The late direct control transplants the change in the layer-zero field
    # means into the unaltered layer-two fields, omitting propagation.
    learn("output", h[2, :, None] + (written - h[1, :, None]), True)
    learn("written", written, True)
    reader = learn("native", torch.from_numpy(cache["native"]), True)
    data["removed"] = reader(h[2, n:, None].expand(-1, 2, -1, -1))
    return data, arrays, oof, reader


@torch.no_grad()
def fit(cache, train, histories):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ht, hv = histories
    n = len(ht["tools"])
    info = cache["info"]
    if len(info) != n + len(hv["tools"]) or not np.array_equal(
        np.take_along_axis(np.asarray(train["forced"]), info[:n, :, 0], axis=1),
        np.asarray(train["observed"]),
    ):
        raise ValueError("unexpected split or learned relation")
    data, arrays, oof, native_read = compile_heads(cache, train, ht["tools"])
    train_law, valid_law = laws(ht), laws(hv)
    eps = r.radii(train_law)
    arrays["eps"] = np.asarray(eps)
    arrays["nonzero"] = cache["nonzero"]
    arrays["lengths"] = cache["cost"][n:, 0].copy()
    examples = []
    for i, t in enumerate(2 * ht["tools"]):
        j = i % n
        values = {k: v[i] for k, v in oof.items()}
        for m in (0, 1):
            ctx = context(train_law[t][m], *info[j, m, :2])
            examples.append((values, train["parts"][j], ctx, int(cache["cost"][j, 0])))
    plans, stats = r.train(examples, eps)
    for k, v in stats.items():
        arrays["training_" + k] = np.asarray(v)
    roles = info[n:, :, 0]

    def decisions(kind, role, changed=None):
        answers, scores, used = [], [], []
        for i, t in enumerate(hv["tools"]):
            answer_pair, score_pair, uses = [], [], []
            for m in (0, 1):
                values = {k: v[i] for k, v in data.items()}
                source = int(role[i, m])
                if changed is not None:
                    values["native"] = list(values["native"])
                    values["native"][source] = changed[i][m]
                ctx = context(valid_law[t][m], source, info[n + i, m, 1])
                record, raw, detail = r.compile_one(values, ctx, kind, plans, eps)
                answer_pair.append(record)
                score_pair.append(raw)
                uses.append(detail)
            answers.append(answer_pair)
            scores.append(score_pair)
            used.append(uses)
        return (
            as_dict(answers),
            np.asarray(scores, dtype=np.float64),
            np.asarray(used, dtype=np.int64),
        )

    pred = {}
    for name in ARMS:
        pred[name], arrays["score_" + name], arrays["chosen_" + name] = decisions(
            name, roles
        )
    mask = cache["edited"]
    updated = roles.copy()
    updated[mask] ^= 1
    alternate = {}
    for name, current in (
        ("editNew", updated),
        ("editUndo", roles),
        ("editAgain", updated),
    ):
        fresh = native_read(torch.from_numpy(cache[name]))
        alternate[name], arrays[name], arrays["chosen_" + name] = decisions(
            "internal", current, fresh
        )
    base = pred["internal"]
    old = arrays["score_internal"]
    new = arrays["editNew"]
    moved = np.asarray(base["bits"]) != np.asarray(alternate["editNew"]["bits"])

    cost = sum(stats["expectedRows_internal"])
    direct = sum(stats["expectedRows_direct"])
    checks = {
        "boundPositive": min(eps) > 0,
        "trainFewerRows": cost < direct - 1e-10,
        "directFewerRows": direct < cost - 1e-10,
        **{
            f"train_{arm}_{k}": any(
                r.category(choice) == k and stats["mass"][j] > 0
                for j, choice in enumerate(plan)
            )
            for arm, plan in plans.items()
            for k in r.PLANS
        },
        "otherRead": same(old[~mask], new[~mask]),
        "scoresMove": not same(old[mask], new[mask]),
        "decisionsMove": bool(moved[mask].any()),
        "actionMove": base["action"] != alternate["editNew"]["action"],
        "routeMove": base["route"] != alternate["editNew"]["route"],
        "restoredRead": same(old, arrays["editUndo"])
        and base == alternate["editUndo"]
        and same(arrays["chosen_internal"], arrays["chosen_editUndo"]),
        "reappliedRead": same(new, arrays["editAgain"])
        and alternate["editNew"] == alternate["editAgain"]
        and same(arrays["chosen_editNew"], arrays["chosen_editAgain"]),
        "foldAgreement": bool(np.max(np.abs(old - arrays["score_fold"])) < 1e-10),
    }
    for name, tables in alternate.items():
        for k, v in tables.items():
            arrays[name + "_" + k] = np.asarray(v, dtype=np.int64)
    return pred, arrays, checks
