"""SARDINE. Recover an earlier source from one late hidden vector."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_needlefish as f
import torch

o, D = f.o, f.D
GAPS = (0, 2, 6)
SITES = ("0", "2", "4")
FEATURES = (*SITES, "output", "input", "first", "both")
PENALTIES = (0.001, 0.1, 10.0)
SPLITS = ("train", "valid", "test")


def schedule(base, count=16):
    rows, seeds = [], []
    for start in range(base, base + count * 50, 50):
        row = {"net": start, "direction": start + 1}
        seeds.extend(row.values())
        for i, gap in enumerate(GAPS):
            slots = {}
            for j, name in enumerate(SPLITS):
                offset = start + 2 + 4 * (3 * i + j)
                part = dict(
                    zip(
                        ("source", "first", "middle", "last"),
                        range(offset, offset + 4),
                        strict=True,
                    )
                )
                slots[name] = part
                seeds.extend(part.values())
            row[str(gap)] = slots
        rows.append(row)
    if len(seeds) != len(set(seeds)) or not all(
        base <= seed < base + 1000 for seed in seeds
    ):
        raise ValueError("overlapping seed schedule")
    return rows


def direction(seed):
    v = f.rand(f.rng(seed), 8)
    return v / v.norm()


def draw(seeds, axis, gap, n):
    c = (2 * torch.randint(2, (n,), generator=f.rng(seeds["source"])) - 1).to(D)
    first = 3 * c[:, None] * axis + f.rand(f.rng(seeds["first"]), n, 8)
    middle = f.rand(f.rng(seeds["middle"]), n, gap, 8)
    last = f.rand(f.rng(seeds["last"]), n, 8)
    return torch.cat((first[:, None], middle, last[:, None]), 1), c


class View(NamedTuple):
    cache: tuple
    taps: dict
    features: dict


def extract(stack, words):
    """Read a batch (N,T,8) at its last token. Each tap is value head zero."""
    if words.dtype != D or words.ndim != 3 or words.shape[1] < 1 or words.shape[2] != 8:
        raise ValueError("expected FP64 (N,T,8), T >= 1")
    cache = f.prefix(stack, len(words))
    for word in words[:, :-1].unbind(1):
        cache = f.plain(stack, cache, word)
    last = words[:, -1]
    # f.ticket's previous input is only used for its two-token control.
    saved, all_taps, raw = f.ticket(stack, cache, last, torch.zeros_like(last))
    taps = {site: all_taps[site + "_0"] for site in SITES}
    features = {site: tap.h for site, tap in taps.items()}
    features.update(
        output=raw["output"],
        input=last,
        first=words[:, 0],
        both=torch.cat((words[:, 0], last), 1),
    )
    if not f.equal(features["0"], last):
        raise ArithmeticError("unexpected first residual")
    return View(saved, taps, features)


def check(stack, words, view):
    """Replay the unmodified network after all temporary reads. Compare bytes."""
    cache = f.prefix(stack, len(words))
    for word in words.unbind(1):
        cache = f.plain(stack, cache, word)
    f.check(view.cache, cache)


def write(tap, score, polarity=1):
    """Temporary normalized query [score,0,0] and a fixed first unit column.

    polarity None preserves the original column. Zero clears it. A negative
    polarity reverses it. The returned (N,) score compensates the gate sign
    after the output projection. No state or query is modified in place.
    """
    net, h, step, j = tap
    if score.shape != (len(h),) or score.dtype != D or polarity not in (None, 0, 1, -1):
        raise ValueError(
            "expected a scalar FP64 score per event and a signed unit column"
        )
    q = step.q.clone()
    unit = torch.zeros_like(q[:, j])
    unit[:, 0] = 1
    q[:, j] = o.g.s.unit(unit * score[:, None])
    cache = step.cache
    if polarity is not None:
        state = cache.state.clone()
        state[:, j, :, 0] = polarity * unit
        cache = cache._replace(state=state)
    raw = o.b.raw(step._replace(q=q), cache)
    # The layer 4 post branch stops at the projection, before a following MLP.
    out = o.g.post(net, 4, h, step.gate, raw, Counter())
    return ((out - h) @ f.read_vector(net, j)) * torch.sign(step.gate[:, 2 * j])


def fit(train, valid):
    """Each argument is (feature dictionary, FP64 source vector)."""
    features, y = train
    holdout, t = valid
    weights, meta = {}, {}
    for name in features:
        x = features[name]
        eye = torch.eye(x.size(1), dtype=D)
        gram = x.T @ x
        reg = torch.tensor(PENALTIES, dtype=D)[:, None, None]
        candidates = torch.linalg.solve(
            gram + reg * eye, (x.T @ y)[None, :, None]
        ).squeeze(-1)
        loss = (holdout[name] @ candidates.T - t[:, None]).square().mean(0)
        index = int(loss.argmin())
        weights[name] = candidates[index].clone()
        meta[name] = {"mse": float(loss[index]), "penalty": PENALTIES[index]}
    selected = min(SITES, key=lambda site: meta[site]["mse"])
    return weights, meta, selected


def metrics(predictions, target):
    ok = predictions["native"] == target
    rows = {}
    for label, pred in predictions.items():
        hit = pred == target
        rows[label] = {
            "hit": int(hit.sum()),
            "fixed": int((ok & ~hit).sum()),
            "lost": int((~ok & hit).sum()),
            "different": int((pred != predictions["native"]).sum()),
        }
    return rows


def trial(stack, axis, gap, seeds, train=768, valid=256, test=512):
    def samples(split, n):
        words, target = draw(seeds[split], axis, gap, n)
        return extract(stack, words).features, target

    weights, meta, selected = fit(samples("train", train), samples("valid", valid))
    words, target = draw(seeds["test"], axis, gap, test)
    view = extract(stack, words)
    raw = {k: view.features[k] @ weights[k] for k in FEATURES}
    score = raw[selected]
    tap = view.taps[selected]
    native = write(tap, score)
    inverse = write(tap, score, -1)
    erase = write(tap, score, 0)
    no_write = write(tap, score, None)
    check(stack, words, view)
    # Drop all earlier words. Keep this query and the already selected readout.
    last = words[:, -1:]
    isolated = extract(stack, last)
    dropped = isolated.features[selected] @ weights[selected]
    without = write(isolated.taps[selected], dropped)
    check(stack, last, isolated)
    predictions = {k: f.sign(v) for k, v in raw.items()}
    predictions.update(
        native=f.sign(native),
        direct=f.sign(score),
        negative=f.sign(inverse),
        no_write=f.sign(no_write),
        last_only=f.sign(without),
        last_direct=f.sign(dropped),
        erase=f.sign(torch.where(erase.abs() <= 1e-10, 0.0, erase)),
        erase_raw=f.sign(erase),
    )
    if not f.equal(predictions["0"], predictions["input"]):
        raise ArithmeticError("same raw features, different decisions")
    return {
        "selected": selected,
        "validation": meta,
        "arms": metrics(predictions, target),
        "tools": test,
        "protected": test,
        "isolated_protected": test,
        "source_positive": int((target > 0).sum()),
        "gate_zero": int((tap.step.gate[:, 0] == 0).sum()),
        "max_erase_residual": float(erase.abs().max()),
        "max_reverse_residual": float((native + inverse).abs().max()),
        "reverse_mismatch": int((f.sign(inverse) != f.sign(-score)).sum()),
        "isolated_mismatch": int((f.sign(without) != f.sign(dropped)).sum()),
    }


def summary(rows):
    arms = {}
    for name in rows[0]["arms"]:
        per = [r["arms"][name] for r in rows]
        differences = [p["fixed"] - p["lost"] for p in per]
        result = {key: sum(p[key] for p in per) for key in per[0]}
        result.update(
            gap=sum(differences),
            loo=sum(differences) - max(differences),
            wins=sum(d > 0 for d in differences),
            losses=sum(d < 0 for d in differences),
        )
        arms[name] = result
    return {
        "positions": dict(Counter(r["selected"] for r in rows)),
        "arms": arms,
        "rows": rows,
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "tools",
                "protected",
                "isolated_protected",
                "gate_zero",
                "source_positive",
                "reverse_mismatch",
                "isolated_mismatch",
            )
        },
        **{
            k: max(r[k] for r in rows)
            for k in ("max_erase_residual", "max_reverse_residual")
        },
    }


def study(schedule_rows):
    groups = {g: [] for g in GAPS}
    for env in schedule_rows:
        stack = o.t.make(env["net"])
        axis = direction(env["direction"])
        for gap in GAPS:
            groups[gap].append(trial(stack, axis, gap, env[str(gap)]))
    return {
        "seeds": schedule_rows,
        "groups": {str(g): summary(rows) for g, rows in groups.items()},
        "note": "Gap counts intervening words. Each environment shares its network and direction across gaps. All splits and roles have distinct seeds. Validation selects one site and each ridge penalty. Input equals site 0. Last_only evaluates the selected readout on the last query alone. No_write preserves the ordinary column. Erase treats an absolute projection residual at most 1e-10 as a zero tie (+1). Erase_raw uses the unthresholded residual. Direct is the selected score before projection. Fixed, lost, gap and minimum leave-one-environment-out counts favor native. The normalized query already contains the learned sign. This diagnostic covers context retention alone.",
    }


if __name__ == "__main__":
    o.t.setup()
    print(
        json.dumps(
            study(schedule(2601001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
