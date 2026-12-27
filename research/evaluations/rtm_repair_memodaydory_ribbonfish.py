"""RIBBONFISH. Causal probes of a tool with an unknown eight-bit response table."""

import json
from itertools import product
from typing import NamedTuple

import torch

D = torch.float64
INPUTS = tuple(product((-1, 1), repeat=2))
TABLE = torch.tensor(list(product((-1, 1), repeat=8)), dtype=D)
LABELS = ("old", "shared", "exception", "other")
HORIZONS = (4, 16, 32, 64)
RULES = ("old", "free", "mix", "gate")
PRIMARY = "mix_active"
EPS = 1e-12
KEYS = ("frequency", "archive", "calibration", "noise", "wiring", "questions", "errors")


def masks():
    def family(share):
        rows = []
        for r, a, b in product(range(2), (-1, 1), (-1, 1)):
            t = r if share else 1 - r
            rows.append([s for x in INPUTS for s in (a * x[r], b * x[t])])
        matches = (TABLE[:, None, :] == torch.tensor(rows)).all(2)
        if int(matches.sum()) != 8:
            raise ArithmeticError("invalid wiring")
        return matches.any(1)

    old = family(False)
    shared = family(True)
    single = (TABLE[:, None, :] != TABLE[old][None]).sum(2).eq(1).any(1)
    if bool((old & shared | single & (old | shared)).any()):
        raise ArithmeticError("overlap")
    return old, shared, single, ~(old | shared | single)


OLD, SHARED, SINGLE, OTHER = masks()
PAST = TABLE[OLD]


def schedule(base=2702001, count=16):
    return [
        dict(zip(KEYS, range(i, i + len(KEYS)), strict=True))
        for i in range(base, base + count * 50, 50)
    ]


def rng(seed):
    return torch.Generator().manual_seed(seed)


def signs(seed, *shape):
    return torch.where(torch.randint(8, shape, generator=rng(seed)) == 0, -1, 1).to(D)


def learn(reports, steps=32):
    # The archive supplies eight observed bits per tool, never the clean table.
    likelihood = 7.0 ** ((reports @ PAST.T + 8) / 2)
    p = torch.ones(8, dtype=D) / 8
    for _ in range(steps):
        z = p * likelihood
        p = (1 + (z / z.sum(1, keepdim=True)).sum(0)) / (len(z) + 8)
    return p


class Trial(NamedTuple):
    p: torch.Tensor
    truth: torch.Tensor
    questions: torch.Tensor
    errors: torch.Tensor


def make(env, size=64, horizon=64, cal=256):
    freq = (1 + torch.randperm(8, generator=rng(env["frequency"]))).to(D)
    archive = PAST[
        torch.multinomial(freq, cal, replacement=True, generator=rng(env["archive"]))
    ]
    p = learn(archive * signs(env["noise"], cal, 8))
    g = rng(env["wiring"])

    def old():
        return PAST[torch.multinomial(freq, size, replacement=True, generator=g)]

    def pick(mask):
        return TABLE[mask][torch.randint(int(mask.sum()), (size,), generator=g)]

    exceptional = old().clone()
    exceptional[torch.arange(size), torch.randint(8, (size,), generator=g)] *= -1
    truth = torch.cat([old(), pick(SHARED), exceptional, pick(OTHER)])
    questions = torch.randint(8, (len(truth), horizon), generator=rng(env["questions"]))
    return Trial(p, truth, questions, signs(env["errors"], len(truth), horizon))


class Belief(NamedTuple):
    mean: torch.Tensor
    opened: torch.Tensor


def beliefs(p, rule, w, opened, step):
    """w is the unnormalized likelihood, common powers of 1/8 suppressed."""
    previous = w[:, OLD]
    mass = previous * p
    old = mass @ PAST / mass.sum(1, keepdim=True)
    if rule == "old":
        return Belief(old, opened)
    if rule == "mix":
        extra = mass * (7 * 256)
        return Belief(
            (w @ TABLE + extra @ PAST)
            / (w.sum(1, keepdim=True) + extra.sum(1, keepdim=True)),
            opened,
        )
    free = w @ TABLE / w.sum(1, keepdim=True)
    if rule == "free":
        return Belief(free, opened)
    if rule != "gate":
        raise ValueError(rule)
    signal = w.sum(1) >= 20 * 256 * previous.amax(1)
    opened = torch.where(signal & (opened == 0), step, opened)
    return Belief(torch.where((opened != 0)[:, None], free, old), opened)


def select(mean, counts):
    uncertainty = (1 - mean.square()) / 4
    tied = uncertainty >= uncertainty.amax(1, keepdim=True) - EPS
    return torch.where(tied, counts, torch.iinfo(counts.dtype).max).argmin(1)


class Log(NamedTuple):
    actions: torch.Tensor
    obs: torch.Tensor
    answers: torch.Tensor
    final: torch.Tensor
    opened: torch.Tensor
    unseen: torch.Tensor


def observe(trial, i, action):
    return trial.truth[torch.arange(len(action)), action] * trial.errors[:, i]


def sign(score):
    if not torch.isfinite(score).all():
        raise ArithmeticError("nonfinite score")
    return torch.where(score < -EPS, -1, 1)


def run(trial, rule, active):
    n, h = trial.questions.shape
    rows = torch.arange(n)
    counts = torch.zeros(n, 8, dtype=torch.long)
    w = torch.ones(n, 256, dtype=D)
    mean, opened = beliefs(trial.p, rule, w, torch.zeros(n, dtype=torch.long), 0)
    actions, observed, answers = [], [], []
    for i in range(h):
        action = (
            select(mean, counts)
            if active
            else torch.full((n,), i % 8, dtype=torch.long)
        )
        y = observe(trial, i, action)
        counts[rows, action] += 1
        w *= 4 + 3 * y[:, None] * TABLE.T[action]
        mean, opened = beliefs(trial.p, rule, w, opened, i + 1)
        actions.append(action)
        observed.append(y)
        answers.append(sign(mean[rows, trial.questions[:, i]]))
    return Log(
        *(torch.stack(v, 1) for v in (actions, observed, answers)),
        sign(mean),
        opened,
        (counts == 0).sum(1),
    )


def evaluate(panel, trial, section):
    target = trial.truth.gather(1, trial.questions)[section]
    ref = panel[PRIMARY]
    base = ref.answers[section] == target
    full = (ref.final[section] == trial.truth[section]).all(1)
    out = {}
    for key, log in panel.items():
        hit = log.answers[section] == target
        final = (log.final[section] == trial.truth[section]).all(1)
        opened = log.opened[section]
        out[key] = {
            "tools": len(hit),
            "hits": int(hit.sum()),
            "fixed": int((base & ~hit).sum()),
            "lost": int((~base & hit).sum()),
            "complete": int(final.sum()),
            "complete_fixed": int((full & ~final).sum()),
            "complete_lost": int((final & ~full).sum()),
            "opened": int((opened > 0).sum()),
            "sum_open_time": int(opened.sum()),
            "unseen": int(log.unseen[section].sum()),
            **{
                "hits" + str(t): int(hit[:, :t].sum())
                for t in HORIZONS
                if t <= hit.shape[1]
            },
        }
    return out


def study(env, size=64, horizon=64, cal=256):
    data = make(env, size, horizon, cal)
    panel = {
        rule + ("_active" if flag else "_cycle"): run(data, rule, flag)
        for rule in RULES
        for flag in (False, True)
    }
    groups = {
        k: evaluate(panel, data, slice(i * size, (i + 1) * size))
        for i, k in enumerate(LABELS)
    }
    return {
        "seeds": env,
        "prior": data.p.tolist(),
        "groups": groups,
        "full": evaluate(panel, data, slice(None)),
    }


def combine(rows):
    out = {}
    for key in rows[0]:
        totals = {k: sum(d[key][k] for d in rows) for k in rows[0][key]}
        for metric in ("hits", "complete"):
            diff = [d[PRIMARY][metric] - d[key][metric] for d in rows]
            totals[metric + "_loo"] = sum(diff) - max(diff)
        out[key] = totals
    return out


def report():
    rows = [study(env) for env in schedule()]
    return {
        "rows": rows,
        "summary": combine([d["full"] for d in rows]),
        "groups": {k: combine([d["groups"][k] for d in rows]) for k in LABELS},
        "note": "Probes are committed before seeing the question. Only the selected noisy outcome is incorporated. 64 questions on the same tool are not independent. Fixed/lost compare mix_active with the indicated policy. Only gate has an opening time. The audit bank is the full set of 256 binary truth tables on four inputs and two sensors.",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        print(json.dumps(report(), sort_keys=True, allow_nan=False))
