"""Transfer the unmodified whole-flip training procedure to one unseen bad record."""

import json

from rtm_repair_memodaydory_highwillowchat import (
    RUN,
    Filter,
    Gate,
    a,
    assignment,
    d,
    grade,
    h,
    learn,
    live,
    m,
    neural,
    q,
    read,
    restore,
    x,
)
from rtm_repair_memodaydory_redcliffauk import live as partial_live
from rtm_repair_memodaydory_redcliffauk import partial, transfer

SEEDS = range(295301001, 295301009)


def run(seed, k, kind, interrupt, coef, corrupt, models):
    paths = {}
    errors = []
    flips = partial(seed, k, corrupt)
    for tag in (*RUN, "matched"):
        events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        archive, logs = transfer(events, k % 2, flips)
        if tag in ("plain", "separate", "discard"):
            e, err = live(events, archive, k % 2, coef, tag)
        elif tag == "matched":
            e, err = partial_live(events, archive, k % 2, coef, "memory")
        else:
            e, err = neural(events, archive, k % 2, models, tag, coef)
        paths[tag] = (archive, logs, e)
        errors.append(err)
    archive, _, main = paths["memory"]
    plain = Filter(archive, coef, "memory", verify=False)
    iso = Gate(archive, coef, models, "isolated")
    for row, mask, pack, pred, _ in main:
        pred["shared_plain"] = read(
            plain.advance([d.like(row, mask)], row[6]), mask, pack
        )
        pred["shared_isolated"] = iso.predict(row, mask, pack)[0]["isolated"]
    out = grade(paths)
    changes = restore(archive, main, models, flips, [v[-1] for v in main], coef)
    first = {
        tag: next((j + 5 for j in range(20) if p[2][j][0][2] != main[j][0][2]), 0)
        for tag, p in paths.items()
    }
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=corrupt,
        error=max(errors),
        revised=changes,
        first=first,
        affected=flips,
    )
    return out


def batch(first, i, coef, models):
    return [
        run(
            first + i,
            k,
            q.u.KINDS[(i + k) % 4],
            (i + k) % 8 >= 4,
            coef,
            assignment(first, k)[i],
            models,
        )
        for k in range(8)
    ]


def study(seeds):
    assert len(seeds) == 8 and list(seeds) == list(range(seeds[0], seeds[0] + 8))
    fit = m.fit(seeds[0] + 50000)
    models, stats = learn(seeds[0] + 60000, fit[1])
    reports = [batch(seeds[0], i, fit[1], models) for i in range(8)]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in fit],
        "stats": stats,
        "models": {k: [v.tolist() for v in vs] for k, vs in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
