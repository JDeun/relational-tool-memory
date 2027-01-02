"""POCHARD. Learn calibrated inspections and conditional outcome readouts.

Each decision is compiled for both possible reports before either report is
available. Held-out device outcomes and responses are never inputs to fit().
"""

import numpy as np
import rtm_repair_memodaydory_pochard_policy as p
import torch
from rtm_repair_memodaydory_gaff_ops import unit
from rtm_repair_memodaydory_pochard_grade import ARMS

SHALLOW = ("emb", "l0", "l2", "l4")
SLOPES = (1, 2, 4, 8, 16)


def calibrated(x, y, ids):
    """Fit ridge on all training tools. Choose slope only from held-out-tool fits."""
    x = unit(x.double())
    n = len(ids)
    if len(y) != n or n >= len(x) or len(ids.unique()) < 2:
        raise ValueError("training and prediction groups required")
    x0 = x[:n]
    gram = x0 @ x0.T
    y = y.double()
    label = 2 * y - 1
    regularized = gram + 0.1 * torch.eye(n, dtype=x.dtype)
    scores = torch.empty_like(label)
    for k in ids.unique():
        mask = ids == k
        coefs = torch.linalg.solve(regularized[~mask][:, ~mask], label[~mask])
        scores[mask] = gram[mask][:, ~mask] @ coefs
    losses = torch.stack(
        [((torch.sigmoid(s * scores) - y) ** 2).mean() for s in SLOPES]
    )
    scale = SLOPES[int(losses.argmin())]
    plain = (((1 + scores.clamp(-1, 1)) / 2 - y) ** 2).mean()
    head = x0.T @ torch.linalg.solve(regularized, label)
    logits = x[n:] @ head
    if not all(bool(a.isfinite().all()) for a in (head, scores, logits, losses)):
        raise ArithmeticError("nonfinite head")
    return (
        torch.sigmoid(scale * logits),
        (1 + logits.clamp(-1, 1)) / 2,
        torch.sigmoid(scale * scores),
        head,
        scale,
        torch.cat((losses, plain.view(1))),
    )


def combine(x):
    end = x[:, 2:3].expand(-1, 2, -1)
    cmd = x[:, :2]
    return torch.cat((unit(cmd), unit(end), unit(cmd * end)), dim=-1)


def compile_heads(cache, train, tools):
    ids = torch.tensor(tools)
    paired = ids.repeat_interleave(2)
    parts = torch.tensor(train["parts"], dtype=torch.double)
    forced = torch.tensor(train["forced"], dtype=torch.double)
    h = torch.from_numpy(cache["fields"])
    values = {}
    arrays = {}

    def estimate(key, x, y, groups):
        cal, raw, oof, w, s, brier = calibrated(x, y, groups)
        for ident, v in (
            ("w", w),
            ("s", torch.tensor([s])),
            ("loss", brier),
            ("oof", oof),
            ("estimate", cal),
        ):
            arrays[ident + "_" + key] = v.numpy()
        return cal, raw, oof, w, s

    for x, name in zip(h, SHALLOW, strict=True):
        a = estimate(
            name + "Cmd", x[:, :2].flatten(0, 1), parts[:, :2].flatten(), paired
        )
        b = estimate(name + "End", x[:, 2], parts[:, 2:], ids)

        def join(i, cmd=a, finish=b):
            return torch.cat((cmd[i].reshape(-1, 2), finish[i]), dim=1).tolist()

        values[name] = join(0)
        if name == "emb":
            values["uncalibrated"] = join(1)
            training = join(2)
    for name in ("output", "mlp", "written", "native"):
        x = (
            combine(h[1].double())
            if name == "output"
            else torch.from_numpy(cache[name])
        )
        cal, _, _, w, s = estimate(name, x.flatten(0, 1), forced.flatten(), paired)
        values[name] = cal.reshape(-1, 2).tolist()
        if name == "native":
            # Identical dot-product reduction shape for both alternatives and edits.
            def native_read(rows, head=w, scale=s):
                a = unit(rows.double().flatten(0, 1)) @ head
                return torch.sigmoid(scale * a).reshape(-1, 2).tolist()

            values["removed"] = native_read(h[2, len(tools) :, 2:3].expand(-1, 2, -1))
    return values, arrays, training, native_read


def revised(values, kind, parts, posterior, role):
    """Blend a forced outcome only for the most probable physical source."""
    current = list(p.outcomes(posterior))
    k = 1 - role if kind == "opposite" else role
    field = kind if kind in ("written", "mlp", "output", "removed") else "native"
    conditional = values[field][k]
    change = current[role] - p.outcomes(parts)[role]
    updated = max(0.0, min(1.0, conditional + change))
    current[role] = (current[role] + updated) / 2
    return current, (3 if kind in ("output", "removed") else k + 1)


def branch(kind, values, prior, rate, sign, law):
    q = rate if prior == 0 else 1 - rate
    if kind == "flat":
        q = 0.5
    if kind == "frozen":
        q = float(prior)
    if kind == "positive":
        law = p.POSITIVE
    parts = tuple(values[kind] if kind in (*SHALLOW, "uncalibrated") else values["emb"])

    def decide(prob):
        return int(prob > 0.5 + p.TOL) ^ sign

    start = p.weighted(p.outcomes(parts), q)
    result = {"base": decide(start), "early": [], "action": [], "bits": [], "route": []}
    if kind == "internal":
        a, b, off, on = parts
        result.update(
            clear=int(min(a, b) <= 0.25 and max(a, b) >= 0.75),
            sensitive=int((off > 0.5) != (on > 0.5)),
        )
    scores = [start]
    for passive in (0, 1):
        post = p.posterior(q, passive, p.PASSIVE)
        prob = p.weighted(p.outcomes(parts), post)
        result["early"].append(decide(prob))
        scores.append(prob)
        action = p.choose(parts, post, law, kind)
        result["action"].append(action)
        bits = []
        routes = []
        for bit in (0, 1):
            current, source = p.observe(parts, post, law, action, bit)
            pair = p.outcomes(current)
            code = 0
            if kind in SHALLOW:
                code = 0 if kind == "emb" else 3
            elif action or kind == "full":
                if kind in ("direct0", "direct2"):
                    other, _ = p.observe(
                        tuple(values["l" + kind[-1]]), post, law, action, bit
                    )
                    pair = p.outcomes(other)
                    code = 3
                else:
                    pair, code = revised(
                        values, kind, parts, current, int(source > 0.5 + p.TOL)
                    )
            prob = (
                pair[0] + source * (pair[1] - pair[0])
                if kind == "fold"
                else p.weighted(pair, source)
            )
            bits.append(decide(prob))
            routes.append(code)
            scores.append(prob)
        result["bits"].append(bits)
        result["route"].append(routes)
    return result, scores


def as_dict(rows):
    return {k: [[mode[k] for mode in pair] for pair in rows] for k in rows[0][0]}


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def beliefs(history):
    return [
        [(p.drift(a), p.channel(b)) for a, b in zip(first, second, strict=True)]
        for first, second in zip(history["audit"], history["paired"], strict=True)
    ]


def training_check(training, history, info):
    laws = beliefs(history)
    actions = []
    for i, t in enumerate(history["tools"]):
        parts = tuple(training[i])
        row = []
        for m in range(2):
            d, law = laws[t][m]
            q = d if info[i, m, 0] == 0 else 1 - d
            for z in (0, 1):
                post = p.posterior(q, z, p.PASSIVE)
                values = [p.value(parts, post, law, k) for k in range(4)]
                selected = p.choose(parts, post, law)
                if max(values) - values[selected] > 1e-10:
                    raise ArithmeticError("inconsistent shortcut")
                row.append([selected, *values])
        actions.append(row)
    return np.asarray(actions, dtype=np.float64)


@torch.no_grad()
def fit(cache, train, histories):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ht, hv = histories
    n = len(ht["tools"])
    info = cache["info"]
    if n != len(hv["tools"]) or not np.array_equal(
        np.take_along_axis(np.asarray(train["forced"]), info[:n, :, 0], axis=1),
        np.asarray(train["observed"]),
    ):
        raise ValueError("unexpected split or learned relation")
    data, arrays, oof, native_read = compile_heads(cache, train, ht["tools"])
    arrays["trainingPolicy"] = training_check(oof, ht, info)
    laws = beliefs(hv)
    arrays["inspection"] = np.asarray(
        [[[d, *c] for d, c in entries] for entries in laws], dtype=np.float64
    )
    roles = info[n:, :, 0]

    def decisions(kind, role, changed=None):
        answers = []
        scores = []
        for i, t in enumerate(hv["tools"]):
            answer_pair = []
            score_pair = []
            for m in (0, 1):
                values = {k: v[i] for k, v in data.items()}
                r = int(role[i, m])
                if changed is not None:
                    values["native"] = list(values["native"])
                    values["native"][r] = changed[i][m]
                rate, law = laws[t][m]
                record, raw = branch(kind, values, r, rate, int(info[n + i, m, 1]), law)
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

    def better(key):
        loss = arrays["loss_emb" + key]
        return bool(loss[:-1].min() < loss[-1])

    checks = {
        "trainSource": bool((arrays["trainingPolicy"][..., 0] == 1).any()),
        "trainCmdCalibrated": better("Cmd"),
        "trainEndCalibrated": better("End"),
        "otherRead": same(old[~mask], new[~mask]),
        "scoresMove": not same(old[mask], new[mask]),
        "decisionsMove": bool(moved[mask].any()),
        "actionMove": base["action"] != alternate["editNew"]["action"],
        "routeMove": base["route"] != alternate["editNew"]["route"],
        "restoredRead": same(old, arrays["editUndo"]) and base == alternate["editUndo"],
        "reappliedRead": same(new, arrays["editAgain"])
        and alternate["editNew"] == alternate["editAgain"],
        "foldAgreement": bool(np.max(np.abs(old - arrays["score_fold"])) < 1e-10),
        "stopsSkip": all(
            a or route == [0, 0]
            for actions, routes in zip(base["action"], base["route"], strict=True)
            for x, y in zip(actions, routes, strict=True)
            for a, route in zip(x, y, strict=True)
        ),
    }
    for name, tables in alternate.items():
        for k, v in tables.items():
            arrays[name + "_" + k] = np.asarray(v, dtype=np.int64)
    return pred, arrays, checks
