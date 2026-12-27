"""DUNNOCK. Fixed heads. Independent per-tool and per-mode history edits."""

import numpy as np
import torch
from rtm_repair_memodaydory_eider_read import estimate
from rtm_repair_memodaydory_goldeneye_fit import context, laws
from rtm_repair_memodaydory_pintail_fit import compile_heads
from rtm_repair_memodaydory_pochard_fit import as_dict, same
from rtm_repair_memodaydory_skylark_fit import leading as first_index
from rtm_repair_memodaydory_skylark_policy import plan


def extra(cache, train, tools, data, arrays, native_read):
    """Calibrate the isolated ending and keep one common head on the ablations."""
    n = len(tools)
    ids = torch.tensor(tools)
    y = torch.tensor(train["parts"], dtype=torch.float64)
    alone = torch.from_numpy(cache["isolated"])
    if alone.shape != cache["fields"][0, :, 2].shape:
        raise ValueError("bad ending shape")
    data["isolated"] = estimate("isolatedEnd", alone, y[:, 2:], ids, False, arrays)[
        0
    ].tolist()
    for label in ("folded", "late", "frozen"):
        data[label] = native_read(torch.from_numpy(cache[label][n:]))
    for label, src in (
        ("residual", "residual"),
        ("lateFit", "late"),
        ("fixedFit", "frozen"),
    ):
        training = torch.from_numpy(cache[src])[:, :, :2].flatten(0, 2)
        prob = estimate(
            label + "Cmd",
            training,
            y[:, :2].repeat_interleave(2, 0).flatten(),
            ids.repeat_interleave(4),
            True,
            arrays,
            copies=2,
        )[0]
        data[label] = prob.reshape(-1, 2, 2).tolist()
    data["removed"] = native_read(
        torch.from_numpy(cache["unwritten"][n:, None]).expand(-1, 2, -1, -1)
    )
    for field in ("isolatedLengths", "isolatedIndex"):
        arrays[field] = cache[field][n:].copy()
    errors = cache["foldError"]
    if (
        errors.shape != (len(alone), 2, 3, 2)
        or not np.isfinite(errors).all()
        or (errors < 0).any()
    ):
        raise ValueError("bad fold audit")
    return bool((errors[..., 0] <= 1e-5 + 1e-4 * errors[..., 1]).all())


@torch.no_grad()
def fit(cache, train, histories):
    import rtm_repair_memodaydory_dunnock_policy as r
    from rtm_repair_memodaydory_dunnock_grade import ARMS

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
    data, arrays, oof, native_read, _ = compile_heads(cache, train, ht["tools"])
    feature_ok = extra(cache, train, ht["tools"], data, arrays, native_read)
    valid_law = laws(hv)
    data["first"] = first_index(cache["fieldMask"][n:])
    policy = plan(oof["tri"], train["parts"])
    cal = policy.cal
    arrays["calibration"] = np.asarray(cal, dtype=np.float64)
    if arrays["calibration"].ndim != 1 or not len(arrays["calibration"]):
        raise ValueError("Expected a flat calibration tuple")
    arrays["nonzero"] = cache["nonzero"]
    arrays["lengths"] = cache["cost"][n:, 0].copy()
    roles = info[n:, :, 0]

    def decisions(kind, role, changed=None):
        answers, scores, used = [], [], []
        for i, t in enumerate(hv["tools"]):
            answer_pair, score_pair, uses = [], [], []
            for m in (0, 1):
                values = {k: v[i] for k, v in data.items()}
                source = int(role[i, m])
                if changed is not None:
                    # The rerun cache is indexed by edited mode, whereas
                    # candidate feature tables are indexed by physical role.
                    for key, replay in changed.items():
                        values[key] = list(values[key])
                        values[key][source] = replay[i][m]
                ctx = context(valid_law[t][m], source, info[n + i, m, 1])
                record, raw, detail = r.compile_one(values, ctx, kind, policy)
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
    if not mask.all() or mask.shape != roles.shape:
        raise ValueError("Missing isolated edit")
    updated = roles.copy()
    updated[mask] ^= 1
    alternate = {}
    for tag, current in (("New", updated), ("Undo", roles), ("Again", updated)):
        name = "edit" + tag
        fresh = {"native": native_read(torch.from_numpy(cache["edit" + tag]))}
        alternate[name], arrays[name], arrays["chosen_" + name] = decisions(
            "internal", current, fresh
        )

    # Compare both policies and their same-head no-write controls on the
    # same edited history. Never substitute a written row for an ablation.
    revised = {
        "native": native_read(torch.from_numpy(cache["editNew"])),
    }
    new_full, new_scores, new_routes = decisions("full", updated, revised)

    def replay_full(tag, current, reference, scores, routes):
        replay = {"native": native_read(torch.from_numpy(cache["edit" + tag]))}
        rec, s, routes2 = decisions("full", current, replay)
        return rec == reference and same(s, scores) and same(routes2, routes)

    for field in ("action", "bits", "route"):
        arrays["revised_full_" + field] = np.asarray(new_full[field], dtype=np.int64)
    for name in ("removed", "offNext"):
        tab, _, _ = decisions(name, updated, revised)
        for field in ("action", "bits", "route"):
            arrays["revised_" + name + "_" + field] = np.asarray(
                tab[field], dtype=np.int64
            )
    base = pred["internal"]
    old = arrays["score_internal"]
    new = arrays["editNew"]
    moved = np.asarray(base["bits"]) != np.asarray(alternate["editNew"]["bits"])

    # Each edited cell must match its own batched potential outcome,
    # with every other tool and the paired mode bitwise unchanged.
    independent = True
    cells = np.asarray(hv["tools"])
    for tool in range(8):
        for mode in (0, 1):
            subset = (cells[:, None] == tool) & (np.arange(2) == mode)
            if not subset.any():
                raise ValueError("no instances of an edited tool and mode")
            isolated = roles.copy()
            isolated[subset] ^= 1
            for kind, edited_pred, edited_score in (
                ("internal", alternate["editNew"], new),
                ("full", new_full, new_scores),
            ):
                result, score, _ = decisions(kind, isolated)
                independent &= same(score[subset], edited_score[subset]) and same(
                    score[~subset], arrays["score_" + kind][~subset]
                )
                for field in ("action", "route", "bits"):
                    actual = np.asarray(result[field])
                    expected = np.asarray(pred[kind][field]).copy()
                    expected[subset] = np.asarray(edited_pred[field])[subset]
                    independent &= bool(np.array_equal(actual, expected))
    checks = {
        "calibrated": bool(np.isfinite(cal).all()),
        "exactEarly": True,
        "otherRead": bool(independent),
        "scoresMove": not same(old[mask], new[mask]),
        "decisionsMove": bool(moved[mask].any()),
        "actionMove": base["action"] != alternate["editNew"]["action"],
        "routeMove": base["route"] != alternate["editNew"]["route"],
        "restoredRead": replay_full(
            "Undo", roles, pred["full"], arrays["score_full"], arrays["chosen_full"]
        )
        and same(old, arrays["editUndo"])
        and base == alternate["editUndo"]
        and same(arrays["chosen_internal"], arrays["chosen_editUndo"]),
        "reappliedRead": replay_full("Again", updated, new_full, new_scores, new_routes)
        and same(new, arrays["editAgain"])
        and alternate["editNew"] == alternate["editAgain"]
        and same(arrays["chosen_editNew"], arrays["chosen_editAgain"]),
        "foldAgreement": bool(np.max(np.abs(old - arrays["score_fold"])) < 1e-4),
        "foldIntegrated": bool(
            np.max(np.abs(arrays["score_full"] - arrays["score_intFold"])) < 1e-4
        ),
        "foldFeatures": feature_ok,
        "uncutAgreement": pred["uncut"]["action"] == pred["finish"]["action"]
        and pred["uncut"]["bits"] == pred["finish"]["bits"],
    }
    for name, tables in alternate.items():
        for k, v in tables.items():
            arrays[name + "_" + k] = np.asarray(v, dtype=np.int64)
    return pred, arrays, checks
