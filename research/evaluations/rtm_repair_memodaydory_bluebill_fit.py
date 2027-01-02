"""BLUEBILL. Learn calibrated inspections and conditional outcome readouts.

Each decision is compiled for both possible reports before either report is
available. Held-out device outcomes and responses are never inputs to fit().
"""

import numpy as np
import torch
from rtm_repair_memodaydory_gaff_ops import unit
from rtm_repair_memodaydory_pochard_fit import (
    SHALLOW,
    SLOPES,
    as_dict,
    beliefs,
    branch,
    calibrated,
    combine,
    same,
    training_check,
)
from rtm_repair_memodaydory_pochard_grade import ARMS


def quadratic(x, y, ids):
    """Fit ridge on all training tools. Choose slope only from held-out-tool fits."""
    x = unit(x.double())
    n = len(ids)
    if len(y) != n or n >= len(x) or len(ids.unique()) < 2:
        raise ValueError("training and prediction groups required")
    x0 = x[:n]
    gram = ((1 + x0 @ x0.T) / 2).square()
    y = y.double()
    label = 2 * y - 1
    regularized = gram + 0.001 * torch.eye(n, dtype=x.dtype)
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
    head = torch.linalg.solve(regularized, label)
    logits = ((1 + x[n:] @ x0.T) / 2).square() @ head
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


def compile_heads(cache, train, tools):
    ids = torch.tensor(tools)
    paired = ids.repeat_interleave(2)
    parts = torch.tensor(train["parts"], dtype=torch.double)
    forced = torch.tensor(train["forced"], dtype=torch.double)
    h = torch.from_numpy(cache["fields"])
    values = {}
    arrays = {}

    def estimate(key, x, y, groups):
        field = key.endswith(("Cmd", "End"))
        routine = quadratic if field else calibrated
        cal, raw, oof, w, s, brier = routine(x, y, groups)
        if field:
            arrays["basis_" + key] = unit(x[: len(y)].double()).numpy()
            if key.startswith("emb"):
                arrays["linear_" + key] = calibrated(x, y, groups)[-1].numpy()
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
        "cmdBetterLinear": bool(
            arrays["loss_embCmd"][:-1].min() < arrays["linear_embCmd"][:-1].min()
        ),
        "endBetterLinear": bool(
            arrays["loss_embEnd"][:-1].min() < arrays["linear_embEnd"][:-1].min()
        ),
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
