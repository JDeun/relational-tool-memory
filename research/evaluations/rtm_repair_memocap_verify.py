"""R7517. Rebuild slip copying, shared routing and attainable margins."""

import numpy as np
from rtm_repair_apimemo_verify import _check


def _rebuild(d, x):
    path, gate = x["paths"], x["gates"]
    if path.shape != (2, 32, 2, 2, 2, 2, 2, 16) or not np.isin(path, [-1, 0, 1]).all():
        raise ValueError("Invalid signed paths")
    if gate.shape != (2, 32, 2, 2, 2, 4) or gate.dtype.kind != "b":
        raise ValueError("Invalid source decisions")
    source = np.empty((*gate.shape[:-1], 5), dtype=bool)
    source[..., :4] = gate
    source[..., 4] = np.eye(2, dtype=bool)
    copy = np.empty((32, 2), dtype=np.int8)
    mention = np.empty((32, 2, 2), dtype=np.int64)
    for i in range(32):
        answers = d["runs"][i, 2, 1:]
        if len(answers) != 2 or len(set(answers)) != 2:
            raise ValueError("Printed value must match exactly one choice")
        for s, printed in enumerate(answers):
            copy[i, s] = 1 if printed == answers[0] else -1
        aliases = list(d["aliases"][i])
        for lang, request in np.ndindex(2, 2):
            parts = d["instructions"][i, lang, request].split('"')
            if (
                len(parts) != 5
                or len(set(aliases)) != 2
                or set(parts[1::2]) != set(aliases)
            ):
                raise ValueError("Expected the two aliases in quotes")
            mention[i, lang, request] = aliases.index(parts[1])
    return {
        "read": np.stack([path[..., j] for j in (0, 2, 3, 4, 5)], axis=-1),
        "source": source,
        "copy": copy,
        "mention": mention,
    }


def _recount(z, styles):
    """Accumulate integer half-points by each admissible decision cell."""
    if not np.array_equal(styles, np.tile(np.arange(16), 2)):
        raise ValueError("Expected the sixteen paired writing styles")
    credit = np.zeros((2, 5, 5), dtype=np.int64)
    style = np.zeros((16, 2, 2, 2, 4), dtype=np.int64)
    cells = [{}, {}, {}]
    for key in np.ndindex(32, 2, 2, 2, 2, 2):
        i, lang, m, k, slip, world = key
        sign = 1 - 2 * (world if m == k else slip)
        read = z["read"][(slice(None), *key)].astype(np.int64)
        active = z["source"][:, i, lang, m, k, :, None]
        credit += 1 + sign * np.where(active, read[:, None, :], z["copy"][i, slip])
        delta = sign * (read[:, :1] - read[:, 1:])
        # A style chooses a mention position, opening memory only if the
        # alias at this position names the function. It can also stay shut.
        position = int(z["mention"][i, lang, k] != m)
        style[styles[i], lang, position] += delta
        for size, table in enumerate(cells, 4):
            item = key[:size]
            table[item] = table.get(item, 0) + delta
    gains = [style.max(axis=2).clip(min=0).sum(axis=(0, 1))]
    for table in cells:
        gains.append(sum(np.maximum(0, gain) for gain in table.values()))
    upper = np.stack(gains, axis=1)
    perfect = credit[:, 4, :1] - credit[:, 4, 1:]
    return {
        "accuracy": credit / 2048,
        "upper": upper / 2048,
        "excluded": upper.min(axis=-1) * 100 < 2 * 2048,
        "perfectFails": perfect.min(axis=-1) * 100 < 2 * 2048,
    }


def verify(d, x, z, y):
    recovered = _rebuild(d, x)
    _check({key: z[key] for key in recovered}, recovered)
    scores = _recount(recovered, d["styles"])
    _check({key: y[key] for key in scores}, scores)
    return scores


def report():
    import rtm_repair_memocap_policy as p

    runs = (7503, 7506, 7515, 7516)
    files = (
        p.src.DEST,
        p.src.file(7506, "policy"),
        p.file(7515, "policy"),
        p.file(7516, "score"),
    )
    scores = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(files, runs, strict=True))
    )
    return {
        "run": 7517,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in runs],
        "layout": "Independent integer recount of shared slip copies and four nested routing bounds.",
    }, scores


if __name__ == "__main__":
    import rtm_repair_memocap_policy as p

    p.io.save(p.file(7517, "verify"), *report())
