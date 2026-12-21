"""R6817. Unseen priority paraphrases and public paid observations for both models."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "17a1ffc42bc31dd472320a990d2e3c2077b83dc5"
MODELS = ("qwen", "gemma")
BANK = ("internal", "uniform", "episode", "relation", "bad", "restored")
ARMS = (*BANK, "off", "tangent", "average", "neutral", "lexical")
SEEDS = (681701, 681702, 681703)
SOURCES = (6412, 6441, 6546, 6566, 6773, 6806)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-keymatch-{label}.json"


DEST = file(6817, "data")


def trigram(body):
    s = body.split("\n")[0].casefold()
    return {s[i : i + 3] for i in range(len(s) - 2)}


def lexical(prompt, anchor, index):
    old = [trigram(x) for x in anchor[::2]]
    scores = []
    for i, t in enumerate(prompt[::2]):
        u = trigram(t)
        scores.append([len(u & old[k]) / len(u | old[k]) for k in index[i]])
    w = np.exp(4 * np.array(scores))
    return w / w.sum(-1, keepdims=True)


def render(display):
    from rtm_repair_keymatch_en import EN
    from rtm_repair_keymatch_ko import KO

    bodies = np.stack((EN, KO), axis=1)
    if (
        bodies.shape != (6, 2, 2, 2)
        or len(set(bodies.flat)) != 48
        or any("\n" in t for t in bodies.flat)
    ):
        raise ValueError("Unbalanced new tickets")
    anchor = display["full"][192:240].reshape(-1)
    references = display["full"][384:432]
    f, l = display["family"], display["language"]
    for style in (2, 4):
        np.testing.assert_array_equal(
            display["row"][style * 96 : style * 96 + 48],
            display["heldIndex"][l, style, 0],
        )
    order = np.random.default_rng(SEEDS[0]).permutation(48)
    prompts, keys = [], []
    for n in order:
        family, lang, phrase, target = np.unravel_index(n, bodies.shape)
        ids = np.flatnonzero((f == family) & (l == lang))
        if ids.shape != (4,):
            raise ValueError("Incomplete anchor set")
        keys.append(ids)
        for side in range(2):
            text = references[ids[0], side]
            name = text.split(" update. ", 1)[0]
            suffix = text[text.index("\n") :]
            if any(not references[k, side].endswith(suffix) for k in ids):
                raise ValueError("Inconsistent instruction or option ordering")
            prompts.append(
                name + " update. " + bodies[family, lang, phrase, target] + suffix
            )
    prompt, index = np.asarray(prompts), np.stack(keys)
    if (
        len(set(prompt)) != 96
        or set(prompt) & set(display["full"].flat)
        or {s.split("\n")[0] for s in prompt} & {s.split("\n")[0] for s in anchor}
    ):
        raise ValueError("Overlap in the current and past bodies")
    return {
        "prompt": prompt,
        "anchor": anchor,
        "order": np.tile([0, 1], 48),
        "index": index,
        "lexical": lexical(prompt, anchor, index),
    }


def occurrences(tickets):
    if tickets.shape != (2, 16, 720):
        raise ValueError("Expected two populations and sixteen paths")
    which = np.random.default_rng(SEEDS[2]).integers(15, size=(2, 16))
    g, k = np.ogrid[:2, :16]
    rows = tickets.reshape(2, 16, 15, 48)[g, k, which]
    np.testing.assert_array_equal(
        np.sort(rows, -1), np.broadcast_to(np.arange(48), rows.shape)
    )
    return 48 * which[..., None] + rows.argsort(-1)


def observations(env, v):
    from rtm_repair_centered_traces import reconstruct
    from rtm_repair_outcome_stream import inspect

    obs = inspect(env, v["part"])
    selected, reply = obs["selected"], obs["reply"]
    w = reconstruct(selected, reply)
    all_parts = v["part"][env["observed"][[2, 4]]] * w[..., None]
    np.testing.assert_allclose(
        all_parts.sum(-1), np.stack([obs["x"], obs["y"]], axis=-1), rtol=0, atol=1e-12
    )
    t = occurrences(env["ticket"])
    d, g, k = np.ogrid[:2, :2, :16]
    bank = all_parts[d[..., None], g[..., None], k[..., None], t[None]]
    return {
        "selected": selected,
        "reply": reply,
        "time": t,
        "history": np.moveaxis(bank, 3, 0),
    }


def prepare():
    import rtm_repair_cautious_data as prompts
    import rtm_repair_outcome_stream as old

    dist = io.load(old.sim.mass.DEST, PINS[6441])
    v = io.load(old.sim.mass.previous.score.channel.DEST, PINS[6412])
    env = old.sim.simulate(dist, v["reverse"], seed=SEEDS[1])
    past = io.load(old.src.DEST, PINS[6806])
    display = io.load(prompts.DEST, PINS[6773])
    return {**render(display), **observations(env, v), "p": past["p"]}


def report():
    public = prepare()
    if public["history"].shape != (48, 2, 2, 16, 2, 2):
        raise ValueError("Missing trace observations")
    return {
        "run": 6817,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "seeds": SEEDS,
        "models": MODELS,
        "layout": "New and historical prompts each with paired A/B displays. Index by new ticket and four old tickets in the same tool and language. p by model and historical ticket. History by new ticket, damage, population, path, source and channel. One round per population and path. No clean payoffs, priority labels or paired ids.",
    }, public


if __name__ == "__main__":
    io.save(DEST, *report())
