"""GOLDENEYE. Fit only on the training partition before buying current signals."""

import numpy as np
import rtm_repair_memodaydory_goldeneye_policy as g
import torch
from rtm_repair_memodaydory_gaff_ops import unit
from rtm_repair_memodaydory_goldeneye_grade import ARMS
from rtm_repair_memodaydory_pochard_fit import SHALLOW, SLOPES, as_dict, same


def estimate(key, x, y, ids, quad, arrays):
    n = len(ids)
    if n != len(y) or n >= len(x) or len((ids % 4).unique()) < 2:
        raise ValueError("incomplete training groups")
    x0 = unit(x[:n].double())
    label = 2 * y.double() - 1

    def kernel(z):
        similarity = z @ x0.T
        return ((1 + similarity) / 2).square() if quad else similarity

    gram = kernel(x0)
    reg = gram + (0.001 if quad else 0.1) * torch.eye(n, dtype=x0.dtype)
    out = []
    for groups in (ids, ids % 4):
        held = torch.empty_like(label)
        for k in groups.unique():
            mask = groups == k
            fit = torch.linalg.solve(reg[~mask][:, ~mask], label[~mask])
            held[mask] = gram[mask][:, ~mask] @ fit
        out.append(held)
    scores = torch.stack(out)
    losses = torch.stack(
        [((torch.sigmoid(s * scores) - y) ** 2).mean() for s in SLOPES]
    )
    slope = SLOPES[int(losses.argmin())]
    head = torch.linalg.solve(reg, label)
    if quad:
        arrays["basis_" + key] = x0.numpy()
    else:
        head = x0.T @ head

    def apply(rows):
        z = unit(rows.double())
        logits = (kernel(z) if quad else z) @ head
        return torch.sigmoid(slope * logits)

    held_prob = torch.sigmoid(slope * scores)
    test_prob = apply(x[n:])
    for name, values in (
        ("w", head),
        ("scale", torch.tensor([slope])),
        ("oof", held_prob),
        ("estimate", test_prob),
        ("loss", losses),
    ):
        if not values.isfinite().all():
            raise ArithmeticError("invalid readout")
        arrays[name + "_" + key] = values.numpy()
    return test_prob, held_prob, apply


def read_deep(x, command, finish):
    return torch.cat(
        (
            command(x[:, :, 0].flatten(0, 1)).reshape(-1, 2, 1),
            finish(x[:, :, 1].flatten(0, 1)).reshape(-1, 2, 2),
        ),
        dim=-1,
    ).tolist()


def compile_heads(cache, train, tools):
    ids = torch.tensor(tools)
    paired = ids.repeat_interleave(2)
    n = len(ids)
    y = torch.tensor(train["parts"], dtype=torch.double)
    h = torch.from_numpy(cache["fields"])
    arrays, data, oof = {}, {}, {}
    for name, x in [*zip(SHALLOW, h, strict=True), ("linear", h[0])]:
        a = estimate(
            name + "Cmd",
            x[:, :2].flatten(0, 1),
            y[:, :2].flatten(),
            paired,
            name != "linear",
            arrays,
        )
        b = estimate(name + "End", x[:, 2], y[:, 2:], ids, name != "linear", arrays)
        for i, dest in enumerate((data, oof)):
            dest[name] = torch.cat(
                (a[i].reshape(-1, 2), b[i].reshape(-1, 2)), dim=1
            ).tolist()
    for name in ("output", "mlp", "written", "native"):
        if name == "output":
            first, last = torch.from_numpy(cache["edges"]).double().unbind(2)
            command = torch.cat((first, last, first * last), dim=-1)
            finish = h[1, :, 2:3].expand(-1, 2, -1)
        else:
            command, finish = torch.from_numpy(cache[name]).unbind(2)
        a = estimate(
            name + "Cmd",
            command.flatten(0, 1),
            y[:, :2].flatten(),
            paired,
            False,
            arrays,
        )
        b = estimate(
            name + "End",
            finish.flatten(0, 1),
            y[:, 2:].repeat_interleave(2, 0),
            paired,
            False,
            arrays,
        )
        for i, dest in enumerate((data, oof)):
            dest[name] = torch.cat(
                (a[i].reshape(-1, 2, 1), b[i].reshape(-1, 2, 2)), dim=-1
            ).tolist()
        if name == "native":

            def native_read(rows, cmd=a[2], end=b[2]):
                return read_deep(rows, cmd, end)

            bare = torch.stack(
                (torch.from_numpy(cache["last2"])[n:], h[2, n:, 2:3].expand(-1, 2, -1)),
                dim=2,
            )
            data["removed"] = native_read(bare)
    return data, arrays, oof, native_read


def laws(history):
    return [
        [
            (g.p.drift(a), g.p.channel(b), g.p.channel(c))
            for a, b, c in zip(*group, strict=True)
        ]
        for group in zip(
            history["audit"], history["paired"], history["reference"], strict=True
        )
    ]


def context(triple, r, sign):
    drift, estimate, actual = triple
    return g.Context(1 - drift if r else drift, estimate, actual, int(sign))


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
    examples = []
    for i, t in enumerate(ht["tools"] * 2):
        j = i % n
        values = {k: v[i] for k, v in oof.items()}
        for m in (0, 1):
            ctx = context(train_law[t][m], *info[j, m, :2])
            examples.append((values, train["parts"][j], ctx))
    permits, more, stats = g.train(examples)
    for prefix, table in (("permit_", permits), ("deep_", more), ("stat_", stats)):
        for k, v in table.items():
            arrays[prefix + k] = np.asarray(v)
    arrays["inspection"] = np.array(
        [[[d, *law, *ref] for d, law, ref in rows] for rows in valid_law]
    )
    roles = info[n:, :, 0]

    def decisions(kind, role, changed=None):
        answers, scores = [], []
        allow = permits[g.rule_key(kind)]
        depth = more.get(kind, more["internal"])
        for i, t in enumerate(hv["tools"]):
            answer_pair, score_pair = [], []
            for m in (0, 1):
                values = {k: v[i] for k, v in data.items()}
                r = int(role[i, m])
                if changed is not None:
                    values["native"] = list(values["native"])
                    values["native"][r] = changed[i][m]
                ctx = context(valid_law[t][m], r, info[n + i, m, 1])
                record, raw = g.compile_one(values, ctx, kind, allow, depth)
                answer_pair.append(record)
                score_pair.append(raw)
            answers.append(answer_pair)
            scores.append(score_pair)
        return as_dict(answers), np.asarray(scores, dtype=np.float64)

    pred = {}
    for name in ARMS:
        pred[name], arrays["score_" + name] = decisions(name, roles)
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
        alternate[name], arrays[name] = decisions("internal", current, fresh)
    base = pred["internal"]
    old = arrays["score_internal"]
    new = arrays["editNew"]
    moved = np.asarray(base["bits"]) != np.asarray(alternate["editNew"]["bits"])

    checks = {
        "cmdBetterLinear": bool(
            arrays["loss_embCmd"].min() < arrays["loss_linearCmd"].min()
        ),
        "endBetterLinear": bool(
            arrays["loss_embEnd"].min() < arrays["loss_linearEnd"].min()
        ),
        "allowWeakPositive": permits["emb"][0],
        "allowWeakNegative": permits["emb"][1],
        "allowStrongPositive": permits["emb"][2],
        "allowStrongNegative": permits["emb"][3],
        "allowDeep": any(more["internal"]),
        "allowDeepWithoutCheck": any(more["internal"][:3]),
        "allowDeepAfterSource": any(more["internal"][3:6]),
        "allowDeepAfterCommand": any(more["internal"][6:]),
        "otherRead": same(old[~mask], new[~mask]),
        "scoresMove": not same(old[mask], new[mask]),
        "decisionsMove": bool(moved[mask].any()),
        "actionMove": base["action"] != alternate["editNew"]["action"],
        "routeMove": base["route"] != alternate["editNew"]["route"],
        "restoredRead": same(old, arrays["editUndo"]) and base == alternate["editUndo"],
        "reappliedRead": same(new, arrays["editAgain"])
        and alternate["editNew"] == alternate["editAgain"],
        "foldAgreement": bool(np.max(np.abs(old - arrays["score_fold"])) < 1e-10),
    }
    for name, tables in alternate.items():
        for k, v in tables.items():
            arrays[name + "_" + k] = np.asarray(v, dtype=np.int64)
    return pred, arrays, checks
