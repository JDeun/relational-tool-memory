"""PINTAIL. Training-only nested calibration and a policy sealed before responses."""

import numpy as np
import torch
from rtm_repair_memodaydory_dowitcher_read import landmark_estimate
from rtm_repair_memodaydory_eider_read import estimate, lexical_estimate
from rtm_repair_memodaydory_goldeneye_fit import context, laws
from rtm_repair_memodaydory_pochard_fit import as_dict, same


def join(a, b, repeats):
    return torch.cat([a.reshape(-1, repeats, 2), b.reshape(-1, repeats, 2)], -1)


def project(x):
    """A fixed ordered interaction of three relative field bins.

    Each projection folds coordinates modulo 32. Third j alternates
    block signs every 2**j blocks and shifts the result by j coordinates.
    The three linear projections are fixed by dimension alone. The
    elementwise product precedes the shared unit-normalized ridge fit.
    """
    if x.ndim < 1 or not x.is_floating_point() or not x.size(-1) or x.size(-1) % 3:
        raise ValueError("Expected three equal-width floating point bins")
    d = x.size(-1) // 3
    width = min(32, d)
    blocks = (d + width - 1) // width
    index = torch.arange(blocks, device=x.device)
    output = []
    for j, third in enumerate(x.double().chunk(3, dim=-1)):
        padded = torch.nn.functional.pad(third, (0, blocks * width - d))
        signs = 1 - 2 * ((index >> j) & 1)
        value = (padded.unflatten(-1, (blocks, width)) * signs[:, None]).sum(-2)
        output.append(value.roll(j, dims=-1))
    return output[0] * output[1] * output[2]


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
        estimator = (
            lexical_estimate
            if name in ("lex", "tri")
            else landmark_estimate
            if name == "lowrank"
            else estimate
        )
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

    for j, (lin, quad) in enumerate(
        zip(("linear", "lin0", "lin2", "lin4"), ("emb", "l0", "l2", "l4"), strict=True)
    ):
        learn(lin, h[j, :, None], False)
        learn(quad, h[j, :, None], True)
    learn("position", torch.from_numpy(cache["position"])[:, None], True)
    learn("lex", torch.from_numpy(cache["lexical"])[:, None], True)
    for name in ("tri", "triple", "lowrank"):
        learn(name, torch.from_numpy(cache[name])[:, None], True)
    learn("project", project(torch.from_numpy(cache["lowrank"]))[:, None], True)
    learn("l1", torch.from_numpy(cache["plain1"])[:, None], True)
    learn("mlp", torch.from_numpy(cache["mlp"]), True)
    written = torch.from_numpy(cache["written"])
    # The late direct control transplants the change in the layer-zero field
    # means into the unaltered layer-two fields, omitting propagation.
    learn("output", h[2, :, None] + (written - h[1, :, None]), True)
    written_read = learn("written", written, True)
    reader = learn("native", torch.from_numpy(cache["native"]), True)
    data["removed"] = reader(h[2, n:, None].expand(-1, 2, -1, -1))
    data["off0"] = written_read(h[1, n:, None].expand(-1, 2, -1, -1))
    flags = cache["unknown"]
    lengths = cache["fieldMask"][:, :2].sum(-1)
    if (
        flags.shape != (h.size(1), 3)
        or flags.dtype != np.bool_
        or lengths.shape != (h.size(1), 2)
        or (lengths <= 0).any()
    ):
        raise ValueError("Missing field metadata")
    for key, x in (("unknown", flags), ("lengths", lengths)):
        data[key] = x[n:].tolist()
        oof[key] = x[:n].tolist()
    return data, arrays, oof, reader, written_read


@torch.no_grad()
def fit(cache, train, histories):
    import rtm_repair_memodaydory_pintail_policy as r
    from rtm_repair_memodaydory_pintail_grade import ARMS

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
    data, arrays, oof, native_read, written_read = compile_heads(
        cache, train, ht["tools"]
    )
    valid_law = laws(hv)
    cal = r.calibration(oof["tri"], train["parts"])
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
                record, raw, detail = r.compile_one(values, ctx, kind, cal)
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
    for tag, current in (("New", updated), ("Undo", roles), ("Again", updated)):
        name = "edit" + tag
        fresh = {"written": written_read(torch.from_numpy(cache["written" + tag]))}
        alternate[name], arrays[name], arrays["chosen_" + name] = decisions(
            "internal", current, fresh
        )

    # Compare both depths and their same-head no-write controls on the
    # same edited history. Never substitute a written row for an ablation.
    revised = {
        "native": native_read(torch.from_numpy(cache["editNew"])),
        "written": written_read(torch.from_numpy(cache["writtenNew"])),
    }
    new_full, new_scores, new_routes = decisions("full", updated, revised)

    def replay_full(tag, current, reference, scores, routes):
        replay = {"native": native_read(torch.from_numpy(cache["edit" + tag]))}
        rec, s, routes2 = decisions("full", current, replay)
        return rec == reference and same(s, scores) and same(routes2, routes)

    for field in ("action", "bits", "route"):
        arrays["revised_full_" + field] = np.asarray(new_full[field], dtype=np.int64)
    for name in ("removed", "off0"):
        tab, _, _ = decisions(name, updated, revised)
        for field in ("action", "bits", "route"):
            arrays["revised_" + name + "_" + field] = np.asarray(
                tab[field], dtype=np.int64
            )
    base = pred["internal"]
    old = arrays["score_internal"]
    new = arrays["editNew"]
    moved = np.asarray(base["bits"]) != np.asarray(alternate["editNew"]["bits"])

    checks = {
        "calibrated": bool(np.isfinite(cal).all()),
        "exactEarly": True,  # compile_one checks the fixed-first stopping certificate
        "otherRead": same(old[~mask], new[~mask])
        and same(arrays["score_full"][~mask], new_scores[~mask]),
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
        "foldAgreement": bool(np.max(np.abs(old - arrays["score_fold"])) < 1e-10),
    }
    for name, tables in alternate.items():
        for k, v in tables.items():
            arrays[name + "_" + k] = np.asarray(v, dtype=np.int64)
    return pred, arrays, checks
