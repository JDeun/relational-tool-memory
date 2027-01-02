"""SCAUP. Fit four field probabilities and precommit every reachable branch.

No lookup depends on an outcome from another translation or mode. The full
branch table is an audit device. A deployed policy would lazily request the
one feature set selected by action and observed signal, if needed at all.
"""

import numpy as np
import rtm_repair_memodaydory_scaup_policy as p
import torch
from rtm_repair_memodaydory_gaff_ops import unit
from rtm_repair_memodaydory_scaup_grade import ARMS

SHALLOW = ("emb", "l0", "l2", "l4")
NATIVE = ("native", "mlp", "pooled")


def ridge(x, y):
    x = unit(x.double())
    dual = torch.linalg.solve(
        x @ x.T + 0.1 * torch.eye(len(x), dtype=x.dtype), y.double()
    )
    return x.T @ dual


def probs(x, head):
    return (1 + (unit(x.double()) @ head).clamp(-1, 1)) / 2


def estimate(x, parts, routed):
    n = len(parts)
    # The command head is shared across sources. The finish head consumes
    # either the common contextual field or the chosen conditioned suffix.
    commands = x[:, :, 0] if routed else x[:, :2]
    ends = x[:, :, 1] if routed else x[:, 2]
    cmd = ridge(commands[:n].flatten(0, 1), parts[:, :2].flatten())
    z = parts[:, 2:]
    end = (
        ridge(ends[:n].flatten(0, 1), z.repeat_interleave(2, 0))
        if routed
        else ridge(ends[:n], z)
    )
    a = probs(commands[n:], cmd)
    b = probs(ends[n:], end)
    result = (
        torch.cat((a[..., None], b), dim=-1) if routed else torch.cat((a, b), dim=-1)
    )
    return result, (cmd, end)


def deep(x, weights):
    a, b = weights
    return torch.cat((probs(x[:, :, 0], a)[..., None], probs(x[:, :, 1], b)), dim=-1)


def blend(parts, index, new):
    values = list(parts)
    for i, z in zip((index, 2, 3), new, strict=True):
        values[i] = (values[i] + z) / 2
    return tuple(values)


def revise(kind, values, parts, role):
    """Return a pre-observation estimate; the active report is applied later."""
    if kind in ("direct0", "direct2"):
        x = values["l" + kind[-1]]
        fresh = x[role], x[2], x[3]
        code = 3
    elif kind == "removed":
        fresh = values["neutral"]
        code = 3
    else:
        chosen = (1 - role) if kind == "opposite" else role
        key = kind if kind in NATIVE else "native"
        fresh = values[key][chosen]
        code = chosen + 1
    return blend(parts, role, fresh), code


def branch(kind, values, prior, rate, sign):
    """Enumerate one request's choices, including both outcomes of its test."""
    q = rate if prior == 0 else 1 - rate
    if kind == "flat":
        q = 0.5
    if kind == "frozen":
        q = float(prior)
    parts = values[kind] if kind in SHALLOW else values["emb"]
    mean = p.fold if kind == "fold" else p.mean

    def decide(prob):
        return int(prob > 0.5 + p.TOL) ^ sign

    result = {
        "base": decide(mean(parts, q)),
        "early": [],
        "action": [],
        "bits": [],
        "route": [],
    }
    scores = [mean(parts, q)]
    for passive in (0, 1):
        post = p.posterior(q, passive, 0.25)
        margin = mean(parts, post)
        result["early"].append(decide(margin))
        scores.append(margin)
        action = p.select(parts, post, kind)
        result["action"].append(action)
        bits, routes = [], []
        for bit in (0, 1):
            if kind in SHALLOW:
                fresh, code = parts, (0 if kind == "emb" else 3)
            elif action or kind == "full":
                # Only a source report can alter which suffix to run.
                corrected = p.posterior(post, bit, p.ERROR[1]) if action == 1 else post
                r = int(corrected > 0.5)
                fresh, code = revise(kind, values, parts, r)
            else:
                fresh, code = parts, 0
            current, role = p.update(fresh, post, action, bit)
            prob = mean(current, role)
            scores.append(prob)
            bits.append(decide(prob))
            routes.append(code)
        result["bits"].append(bits)
        result["route"].append(routes)
    return result, scores


def rate(rows):
    if len(rows) != 16 or any(a not in (0, 1) or b not in (0, 1) for a, b in rows):
        raise ValueError("complementary audit history")
    return sum(a != b for a, b in rows) / len(rows)


def as_dict(rows):
    return {k: [[mode[k] for mode in pair] for pair in rows] for k in rows[0][0]}


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


@torch.no_grad()
def fit(cache, train, histories):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ht, hv = histories
    n = len(ht["tools"])
    if n != len(hv["tools"]):
        raise ValueError("split sizes")
    info = cache["info"]
    if not np.array_equal(
        np.take_along_axis(np.asarray(train["forced"]), info[:n, :, 0], axis=1),
        np.asarray(train["observed"]),
    ):
        raise ValueError("inconsistent learned role")
    parts = 2 * torch.tensor(train["parts"], dtype=torch.float64) - 1
    arrays = {}
    data = {}

    def read(name):
        return torch.from_numpy(cache[name])

    fields = read("fields")
    for i, name in enumerate((*SHALLOW, *NATIVE)):
        x = fields[i] if i < len(SHALLOW) else read(name)
        result, weights = estimate(x, parts, name in NATIVE)
        arrays["cmd_" + name] = weights[0].numpy()
        arrays["end_" + name] = weights[1].numpy()
        arrays["estimate_" + name] = result.numpy()
        data[name] = result.tolist()
        if name == "native":
            learned = weights
    # Ablate selected tokens without retraining: unaltered full layer-two
    # output, with a neutral average in place of the selected command.
    source = fields[2, n:, :2].mean(1)
    neutral = torch.stack((source, fields[2, n:, 2]), dim=1)[:, None]
    data["neutral"] = deep(neutral, learned)[:, 0].tolist()
    rates = [[rate(pair) for pair in tools] for tools in hv["audit"]]
    roles = info[n:, :, 0]

    def decisions(kind, role, changed=None):
        answers = []
        scores = []
        for i, tool in enumerate(hv["tools"]):
            answer_pair = []
            score_pair = []
            for m in (0, 1):
                values = {k: v[i] for k, v in data.items()}
                r = int(role[i, m])
                if changed is not None:
                    # Replace only the replayed historical slot in this request.
                    values["native"] = list(values["native"])
                    values["native"][r] = changed[i][m]
                record, raw = branch(
                    kind, values, r, rates[tool][m], int(info[n + i, m, 1])
                )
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
        fresh = deep(read(name), learned).tolist()
        alternate[name], arrays[name] = decisions("internal", current, fresh)
    base = pred["internal"]
    old = arrays["score_internal"]
    new = arrays["editNew"]
    moved = np.asarray(base["bits"]) != np.asarray(alternate["editNew"]["bits"])
    checks = {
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
