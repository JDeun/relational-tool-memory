"""Candidate-local features and a bank of prior directed transfers."""

from functools import lru_cache

import numpy as np
import rtm_hop_direct as d


def encoder(tag):
    # Only token embeddings. No decoded text, hidden states or reference answers.
    from rtm_qwen3_stream import load, weight

    config, tok, tensors = load(tag)
    table = tensors["token_embd.weight"]

    @lru_cache(maxsize=4096)
    def embed(text):
        ids = tok.encode(text, add_special_tokens=False)[:96]
        if not ids:
            return np.zeros(config.hidden_size, np.float64)
        vec = weight(table, np.array(ids)).numpy().mean(0, dtype=np.float64)
        return vec / max(np.linalg.norm(vec), 1e-12)

    return embed


def field_text(tool):
    fields = d._fields(tool)
    mandatory = [(name, spec) for name, spec, required in fields if required]
    return (
        " ".join(
            name + " " + (spec.get("description") or "") for name, spec in mandatory
        ),
        len(mandatory),
        len(fields),
    )


def feature_rows(event, embed):
    q, s, v, opts = (event[k] for k in ("question", "producer", "observed", "options"))
    priors = d.rank(q, s, v, opts)
    lexical_scale = max(1e-12, max(priors["lexical"]))
    meaning = d._meaning(s)
    rows = []
    for i, t in enumerate(opts):
        req, required, fields = field_text(t)
        pairs = (
            (q, t["description"]),
            (q, t["name"]),
            (meaning, req),
            (meaning, t["description"]),
            (v, req),
            (s["name"], t["name"]),
        )
        x = [
            priors["name"][i],
            priors["lexical"][i] / lexical_scale,
            priors["schema"][i],
        ]
        x.extend(d._similarity(d._view(a), d._view(b)) for a, b in pairs)
        x.extend(float(embed(a) @ embed(b)) for a, b in pairs)
        x.extend(
            (
                min(required, 6) / 6,
                min(fields, 12) / 12,
                required / max(1, fields),
                min(80, len(d._terms(req))) / 80,
                min(80, len(d._terms(t["description"]))) / 80,
                d._kind(v) == "date",
                min(len(v), 80) / 80,
                float(embed(q) @ embed(req)),
                float(embed(v) @ embed(t["description"])),
            )
        )
        assert len(x) == 24
        # Banks see the incident role representations, never a choice index.
        rows.append((x, (embed(meaning), embed(req), embed(q), embed(v))))
    return rows, priors


def arrays(events, embed):
    n = len(events)
    valid = np.zeros((n, 6), bool)
    own = np.zeros((n, 6, 24))
    direct = {
        k: np.full((n, 6), -1.0e6)
        for k in ("name", "lexical", "schema", "embedding", "first")
    }
    embeddings = []
    for j, event in enumerate(events):
        rows, ranks = feature_rows(event, embed)
        m = len(rows)
        if not 2 <= m <= 6:
            raise ValueError("need 2 to 6 candidates")
        valid[j, :m] = True
        for k, v in ranks.items():
            direct[k][j, :m] = v
        direct["first"][j, :m] = 0
        for col, (x, v) in enumerate(rows):
            own[j, col] = x
            direct["embedding"][j, col] = x[11]
            embeddings.append(v)
    return own, valid, direct, np.asarray(embeddings)


class Bank:
    def __init__(self, roles, valid, answers, families):
        self.roles = roles
        self.valid = valid
        self.answers = np.array(answers, dtype=np.int64)
        self.row, self.col = valid.nonzero()
        self.families = np.asarray(families, dtype=object)[self.row]
        if not valid[np.arange(len(valid)), self.answers].all():
            raise ValueError("masked training label")

    def read(self, roles, valid, exclude=None, wrong=False):
        row, _ = valid.nonzero()
        if len(roles) != len(row):
            raise ValueError("candidate axis")

        def similarity(i):
            return np.clip(roles[:, i] @ self.roles[:, i].T, 0, 1)

        # Both ends must resemble those of the stored edge.
        pair = similarity(0) * similarity(1)
        contextual = pair * similarity(2) * similarity(3)
        allowed = np.ones_like(pair, dtype=bool)
        if exclude is not None:
            allowed &= (
                np.asarray(exclude, dtype=object)[row, None] != self.families[None]
            )
        y = self.answers
        if wrong:
            y = (y + 1) % self.valid.sum(1)
        hit = self.col == y[self.row]
        features = []
        for affinity in (pair, contextual):
            for label in (hit, ~hit):
                active = allowed & label[None]
                if active.sum(1).min() < 3:
                    raise ValueError("insufficient independent evidence")
                scores = np.where(active, affinity, -1)
                top = np.partition(scores, -3, axis=1)[:, -3:]
                features.extend((top.max(1), top.mean(1)))
        z = np.zeros((*valid.shape, 8))
        z[valid] = np.stack(features, axis=-1)
        return z


def direct_bank(rel, valid):
    return np.where(valid, rel @ np.array([1, 1, -1, -1] * 2), -1e6)
