"""WIGEON. Fit only on the training partition before buying current signals."""

import numpy as np
import rtm_repair_memodaydory_goldeneye_policy as g
import torch
from rtm_repair_memodaydory_gaff_ops import unit
from rtm_repair_memodaydory_goldeneye_fit import context, estimate, laws
from rtm_repair_memodaydory_goldeneye_grade import ARMS
from rtm_repair_memodaydory_pochard_fit import SHALLOW, as_dict, same


def familiar(x, ids):
    """A and B share a dictionary. Endings do not. Held-out tools are excluded."""
    n = len(ids)
    known = []
    for fields in (x[:, :2], x[:, 2:3]):
        raw = unit(fields.double())
        count = fields.shape[1]
        scores = raw.flatten(0, 1) @ raw[:n].flatten(0, 1).T
        match = (scores >= 1 - 1e-9).view(len(x), count, n, count).any(-1)
        folds = [
            (match[:n] & (group[:, None, None] != group[None, None, :])).any(-1).all(-1)
            for group in (ids, ids % 4)
        ]
        known.append(torch.cat((match[n:].any(-1).all(-1), *folds)))
    both = known[0] & known[1]
    return both[: len(x) - n], both[len(x) - n :]


def direct(h):
    features = []
    for x in h[:2]:
        delta = (x[:, :2] - x[:, :2].flip(1)) / 2
        features.extend(
            [unit(delta.double()), unit(x[:, 2:3].expand(-1, 2, -1).double())]
        )
    return torch.cat(features, -1)


def stable(first, second):
    return min(first, second) >= -g.p.TOL and first + second > g.p.TOL


def policy(examples):
    permits, more, stats = g.train(examples)
    mid = len(examples) // 2
    for kind in more:
        gains = []
        for j, part in enumerate((examples[:mid], examples[mid:])):
            a, b = g.downstream(part, kind, permits[g.rule_key(kind)])
            gains.append([x - y for x, y in zip(a, b, strict=True)])
            stats["balance_" + kind + str(j)] = gains[-1]
        more[kind] = [stable(x, y) for x, y in zip(*gains, strict=True)]
    return permits, more, stats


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
    for prefix, dest, seen in zip(
        ("test", "oof"), (data, oof), familiar(h[0], ids), strict=True
    ):
        arrays["matched_" + prefix] = seen.numpy()
        dest["emb"] = [
            a if ok else b
            for a, b, ok in zip(dest["emb"], dest["linear"], seen.tolist(), strict=True)
        ]
    targets = torch.cat(
        (y[:, :2].reshape(-1, 1), y[:, 2:].repeat_interleave(2, dim=0)), dim=1
    )
    for name in ("output", "mlp", "written", "native"):
        x = direct(h) if name == "output" else torch.from_numpy(cache[name])
        a = estimate(name, x.flatten(0, 1), targets, paired, True, arrays)
        for i, dest in enumerate((data, oof)):
            dest[name] = a[i].reshape(-1, 2, 3).tolist()
        if name == "native":

            def native_read(rows, reader=a[2]):
                return reader(rows.flatten(0, 1)).reshape(-1, 2, 3).tolist()

            data["removed"] = native_read(h[1, n:, 2:3].expand(-1, 2, -1))
    arrays["nonzero"] = cache["nonzero"]
    return data, arrays, oof, native_read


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
    permits, more, stats = policy(examples)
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
