"""Separate trust projection error from the effect of a shared transition."""

import json

import numpy as np
from rtm_repair_memodaydory_fairmistowl import (
    a,
    assignment,
    certify,
    collect,
    d,
    h,
    m,
    online,
    own,
    q,
    start,
    x,
)

SEEDS = range(292501001, 292501009)


def project(states, weights):
    joint = np.stack(states[:2]) * weights[:, None, None, None, None]
    b = joint.sum(0)
    v = b.sum((0, 3))
    rho = np.divide(joint[0].sum((0, 3)), v, out=np.full_like(v, 0.5), where=v > 0)
    assert np.all((rho >= 0) & (rho <= 1 + 1e-12))
    return b, rho, joint


def diagnose(b, rho, joint):
    pred = b * rho[None, :, :, None]
    truth = joint[0]
    gap = float(abs(pred.sum() - truth.sum()))
    tv = float(abs(pred - truth).sum())
    assert (
        gap <= tv + 1e-10
        and abs(tv - 0.5 * abs(np.stack([pred, b - pred]) - joint).sum()) < 1e-10
    )
    assert abs(b - joint.sum(0)).max() < 1e-10 and abs(b.sum() - 1) < 1e-10
    return [float(pred.sum()), float(truth.sum()), tv, gap]


def trace(archive, entries, coef, certain=False, write=False):
    states, w, signs = start(archive, coef, certain=certain)
    b, rho, joint = project(states, w)
    ref = b.copy()
    diagnostics = [diagnose(b, rho, joint)]
    snap = []
    for row, mask, pack, pred, *_ in entries:
        signs.append(row[6])
        agree = d.match(signs)
        obs = m.expand(d.like(row, mask))
        post = b * obs
        ans = m.read(post / post.sum(), mask, pack)
        check = ref * obs
        direct = m.read(check / check.sum(), mask, pack)
        recovered = joint.sum(0) * obs
        merged = m.read(recovered / recovered.sum(), mask, pack)
        assert abs(ans - merged).max() < 1e-10 and abs(ans - direct).max() < 1e-10
        assert q.rank(ans) == q.rank(direct) == q.rank(merged)
        b, rates = m.transition(b, obs, agree, coef)
        ref = m.external(ref, obs, agree, coef)
        mass = (joint * obs).sum((1, 2, 3, 4))
        pair = []
        for s, z in zip(joint, mass, strict=True):
            pair.append(m.direct(s, obs, rates) * z if z > 0 else np.zeros_like(b))
        joint = np.stack(pair) / mass.sum()
        assert abs(b - ref).max() < 1e-10
        diagnostics.append(diagnose(b, rho, joint))
        if write:
            pred["separate"] = pred["memory"]
            pred["separate_matrix"] = pred["direct"]
            pred["frozen"] = w[0] * pred["retain"] + w[1] * pred["invert"]
            pred["memory"] = ans
            pred["direct"] = direct
            pred["common"] = merged
        if certain:
            assert abs(ans - pred["oracle"]).max() < 1e-10
        snap.append((b.tobytes(), rho.tobytes(), tuple(signs), ans.tobytes()))
    return snap, diagnostics


def run(seed, k, kind, interrupt, coef, corrupt):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    archive, logs = collect(events, k % 2, corrupt)
    entries, trust = online(events, archive, k % 2, coef)
    base = [
        (row, mask, pack, pred.copy(), g, snap)
        for row, mask, pack, pred, g, snap in entries
    ]
    original, curve = trace(archive, entries, coef, write=True)
    own.grade([logs + [(v[0], v[3]) for v in entries]])
    for line in (base, entries):
        for v in line:
            v[3]["oracle"] = v[3]["invert" if corrupt else "retain"]
    damage = certify(archive, base, coef, corrupt)
    fixed = [(t, y ^ int(corrupt), bit) for t, y, bit in archive]
    good, _ = trace(fixed, entries, coef, True)
    assert (
        original == trace(archive, entries, coef)[0]
        and good == trace(fixed, entries, coef, True)[0]
    )
    routes = {key: (0, key) for key in entries[0][3]}
    rows = [
        q.v.c.record([(v[0], v[3])], routes, False, n) for n, v in enumerate(entries)
    ]
    out = q.a.summary(rows, tuple(routes))
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=corrupt,
        damage=damage,
        trust=trust,
        projection=curve,
    )
    return out


def batch(first, i, coef):
    return [
        run(
            first + i,
            k,
            q.u.KINDS[(i + k) % 4],
            (i + k) % 8 >= 4,
            coef,
            assignment(first, k)[i],
        )
        for k in range(8)
    ]


def study(seeds):
    assert len(seeds) == 8 and list(seeds) == list(range(seeds[0], seeds[0] + 8))
    models = m.fit(seeds[0] + 50000)
    reports = [batch(seeds[0], i, models[1]) for i in range(8)]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in models],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
