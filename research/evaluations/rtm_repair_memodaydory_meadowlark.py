"""MEADOWLARK. Weak supervision and selective reading of relation markers."""

import json

import rtm_repair_memodaydory_yellowthroat as y
import torch
from rtm_repair_memodaydory_yellowthroat import c, g, i

SEEDS = {
    "keep": range(14101001, 14101021),
    "flip": range(14101301, 14101321),
    "gone": range(14101601, 14101621),
}


def fit(x, frame, weight):
    raw = x @ i.perpendicular(frame.axes)
    cross = (raw[:, 0].T * weight) @ raw[:, 1] / weight.square().sum()
    values, basis = torch.linalg.eigh((cross + cross.T) / 2)
    return values[-1].clamp_min(0).sqrt() * basis[:, -1]


def calibrate(seed, axes, frame, table, vector):
    data, _, labels = c.t.world(seed + 1610000, 4096, axes)
    inputs = i.mark(data, labels.source, vector, seed + 1620000, False)
    estimate = table[1][c.w.a.cell(inputs.history), 0, 0]
    return fit(inputs.x, frame, estimate), fit(inputs.x, frame, labels.source.double())


class Tool:
    def __init__(self, seed, vector, mode):
        self.rng = torch.Generator().manual_seed(seed + 1900000)
        self.v = vector
        self.mode = mode
        self.n = 0

    def __call__(self):
        a = 1 - 2 * (self.n % 2)
        j = 2 * torch.randint(2, (), generator=self.rng) - 1
        s = (1, -1, 0)[self.mode]
        z = torch.randn(2, 8, dtype=g.D, generator=self.rng)
        self.n += 1
        return a, z + torch.stack((j * abs(s), j * a * s))[:, None] * self.v


def sample(tool, est):
    rows = []

    def record():
        return y.Record(
            torch.tensor([a for a, _ in rows]), torch.stack([z for _, z in rows])
        )

    while len(rows) < 32:
        rows.append(tool())
        p = y.adapt(record(), est, len(rows))
        if p.max() >= 0.98:
            break
    selected = record()
    assert tool.n == len(rows)
    while len(rows) < 32:
        rows.append(tool())
    return selected, record()


def corrupt(record):
    setting = record.setting.clone()
    setting[0] *= -1
    return record._replace(setting=setting)


def votes(data, frame, table, belief, receipt):
    like, z = c.w.evidence(data, frame)
    m = table[1][c.w.a.cell(data.history), 0, 0]
    out = torch.zeros_like(like)
    for origin in (0, 1):
        for j, (selection, meaning, _) in enumerate(c.LAWS):
            source = origin if selection > 0 else 1 - origin
            axis = source if meaning > 0 else 1 - source
            w = (
                belief[j]
                * c.LIKE[j, receipt]
                * like[:, axis]
                * (1 + (2 * origin - 1) * m)
            )
            out[:, origin] += w * z[:, source, axis]
    return out


def selective(data, est, p, v):
    # This only certifies a binary decision. Keep near-zero rows for checking.
    guard = 1e-10 * (1 + v.abs().sum(1))
    pos = (v > guard[:, None]).all(1)
    neg = (v < -guard[:, None]).all(1)
    need = ~(pos | neg)
    guess = pos.clone()
    if need.any():
        l = y.likelihood(data.x[need], est, -1)
        scores = torch.stack((l @ p, l[:, [1, 0, 2]] @ p), 1)
        guess[need] = (v[need] * scores).sum(1) > 0
    return guess, need


def evaluate(ep, frame, table, est, record, full):
    belief, receipt, direct = y.inspect(ep, frame, table)

    def read(prob):
        plan = y.joint(ep.data, frame, table, belief, est, prob)
        return c.read(plan, receipt).score

    def replay(log):
        p = y.adapt(log, est, len(log.setting))
        return p, read(p)

    p = y.adapt(record, est, len(record.setting))
    guess, need = selective(
        ep.data, est, p, votes(ep.data, frame, table, belief, receipt)
    )
    # The full path and the 32-event policy below are for evaluation only.
    old = replay(corrupt(record))
    repaired = replay(record)
    assert c.w.b.restored(old, replay(corrupt(record))) and c.w.b.restored(
        repaired, replay(record)
    )
    assert torch.equal(repaired[1] > 0, guess)
    arms = {
        "early": guess,
        "full": replay(full)[1] > 0,
        "damaged": old[1] > 0,
        "ignore": direct > 0,
        "trust": read(y.KNOWN[0]) > 0,
    }
    return arms, {
        "n": len(guess),
        "inspected": int((receipt != 0).sum()),
        "read": int(need.sum()),
        "score_changes": int((old[1] != repaired[1]).sum()),
        "answer_changes": int((arms["damaged"] != guess).sum()),
    }


def grade(pred, meta, t):
    arms = {}
    for k, v in pred.items():
        ok = v == t.y
        arms[k] = {
            "correct": int(ok.sum()),
            "pairs": int(ok.reshape(-1, 2).all(1).sum()),
            "correction": c.w.b.contrast(v, pred["early"], t.y, torch.ones_like(ok)),
        }
    return {"arms": arms, **meta}


def study(seeds, mode):
    rows = {label: [] for label in c.LABELS}
    wires = []
    for seed in seeds:
        axes, frame, table, _ = c.w.train(seed, 25)
        direction = i.direction(seed, axes)
        vector = 1.5 * direction
        est, teacher = calibrate(seed, axes, frame, table, vector)
        record, full = sample(Tool(seed, vector, mode), est)
        n = len(record.setting)
        p = y.adapt(record, est, n)
        bad = y.adapt(corrupt(record), est, n)
        batch = []
        for j, label in enumerate(c.LABELS):
            ep, t = y.task(seed, j, axes, frame, table, vector, False, mode)
            row = grade(*evaluate(ep, frame, table, est, record, full), t)
            rows[label].append(row)
            batch.append(row)
        wires.append(
            {
                "seed": seed,
                "weighted": i.weighted(batch),
                "checks": n,
                "alignment": abs(float(direction @ c.t.normalize(est))),
                "teacher_alignment": abs(float(direction @ c.t.normalize(teacher))),
                "identified": int(p.argmax() == mode),
                "belief_changed": int(not torch.equal(p, bad)),
                "mode_changed": int(p.argmax() != bad.argmax()),
                "prob": float(p[mode]),
            }
        )
    by_law = {k: c.aggregate(v) for k, v in rows.items()}
    scores = i.weighted(list(by_law.values()))
    total = c.aggregate(list(by_law.values()))

    def contrast(k, m):
        delta = scores["early"][m] - scores[k][m]
        gains = [w["weighted"]["early"][m] - w["weighted"][k][m] for w in wires]
        return {
            "rate_difference": delta / len(wires) / (512 if m == "correct" else 256),
            "delta": delta,
            "wins": sum(v > 0 for v in gains),
            "min_leave_wiring": delta - max(gains),
        }

    comp = {k: {m: contrast(k, m) for m in ("correct", "pairs")} for k in scores}
    found = sum(w["identified"] for w in wires)
    cost = sum(w["checks"] for w in wires) / len(wires)
    stop = (
        found >= 19
        and cost < 16
        and all(v["rate_difference"] >= -0.005 for v in comp["full"].values())
    )
    reference = ("ignore", "trust", "ignore")[mode]
    transfer = (
        comp["ignore"]["correct"]["rate_difference"] >= -0.001
        if mode == 2
        else all(v["min_leave_wiring"] > 0 for v in comp[reference].values())
    )
    return {
        "seeds": list(seeds),
        "by_law": by_law,
        "raw": total,
        "weighted": scores,
        "wires": wires,
        "ids": found,
        "mean_checks": cost,
        "restored": True,
        "comparison": comp,
        "stop_pass": stop,
        "transfer_pass": transfer,
        "skip_pass": total["read"] < total["n"],
        "mismatches": 0,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {k: study(seeds, m) for m, (k, seeds) in enumerate(SEEDS.items())},
            sort_keys=True,
            separators=(",", ":"),
        )
    )
