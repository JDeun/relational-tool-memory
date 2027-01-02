"""R6828. Matched priority probes and unseen bilingual tool requests."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "d1a4e8dd1b45dcf5b20600f134bc56e61f86a74b"
MODELS = ("qwen", "gemma")
SEEDS = (682801, 682802, 682803)
SOURCES = (6412, 6441, 6546, 6566, 6773, 6806, 6817)
READERS = (
    "contrast",
    "single",
    "late",
    "rotated",
    "direct",
    "output",
    "outSearch",
    "lexical",
    "uniform",
    "neutral",
)
QUESTIONS = (
    (
        "Which feature does this ticket say to check first?",
        "Which feature does this ticket say to check last?",
    ),
    (
        "이 요청서에서 먼저 점검하라고 한 기능은 무엇인가요?",
        "이 요청서에서 나중에 점검하라고 한 기능은 무엇인가요?",
    ),
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-contrast-{label}.json"


DEST = file(6828, "data")


def question(display, lang):
    head, _, tail = display.partition("\nA. ")
    body = head.partition("\n")[0]
    options, sep, end = tail.partition("\nAnswer:")
    if not sep or end or options.count("\nB. ") != 1 or not body:
        raise ValueError("Ambiguous choice layout")
    return [body + "\nA. " + options + "\n" + q + "\nAnswer:" for q in QUESTIONS[lang]]


def prepare():
    import rtm_repair_cautious_data as base
    import rtm_repair_keymatch_data as data
    import rtm_repair_outcome_stream as old
    from rtm_repair_contrast_en import EN
    from rtm_repair_contrast_ko import KO

    archive = io.load(data.DEST, PINS[6817])
    meta = io.load(base.DEST, PINS[6773])
    bodies = np.stack((EN, KO), axis=1)
    if bodies.shape != (6, 2, 2, 2) or len(set(bodies.flat)) != 48:
        raise ValueError("Expected 24 distinct pairs")
    family, lang = meta["family"], meta["language"]
    anchor = archive["anchor"]
    groups = np.stack(
        [np.flatnonzero((family == a) & (lang == b)) for a, b in np.ndindex(6, 2)]
    )
    order = np.random.default_rng(SEEDS[0]).permutation(48)
    prompts = []
    for i in range(48):
        prompts.append([question(t, lang[i]) for t in anchor[2 * i : 2 * i + 2]])
    index = []
    for row in order:
        a, b, c, d = np.unravel_index(row, bodies.shape)
        ids = groups[2 * a + b]
        index.append(ids)
        pair = []
        for side in range(2):
            oldtext = anchor[2 * ids[0] + side]
            name = oldtext.split(" update. ", 1)[0]
            body = name + " update. " + bodies[a, b, c, d]
            if "\n" in body:
                raise ValueError("Injected instruction")
            pair.append(question(body + "\n" + oldtext.partition("\n")[2], b))
        prompts.append(pair)
    all_text = np.array(prompts).transpose(0, 2, 1)
    histories = {x.split("\n")[0] for k in ("anchor", "prompt") for x in archive[k]}
    if (
        all_text.shape != (96, 2, 2)
        or len(set(all_text.flat)) != 384
        or any(t.split("\n")[0] in histories for t in all_text[48:].flat)
    ):
        raise ValueError("Repeated display or historical overlap")
    index = np.stack(index)
    lexical = data.lexical(all_text[48:, 0].ravel(), anchor, index)
    dist = io.load(old.sim.mass.DEST, PINS[6441])
    channel = io.load(old.sim.mass.previous.score.channel.DEST, PINS[6412])
    env = old.sim.simulate(dist, channel["reverse"], seed=SEEDS[1])
    from rtm_repair_centered_traces import reconstruct

    obs = old.inspect(env, channel["part"])
    selected, reply = obs["selected"], obs["reply"]
    w = reconstruct(selected, reply)
    part = channel["part"][env["observed"][[2, 4]]] * w[..., None]
    np.testing.assert_allclose(
        part.sum(-1), np.stack([obs["x"], obs["y"]], -1), rtol=0, atol=1e-12
    )
    block = np.random.default_rng(SEEDS[2]).integers(15, size=(2, 16))
    t = block[..., None] * 48 + np.arange(48)
    stamps = 48 * block[..., None] + np.take_along_axis(env["ticket"], t, -1).argsort(
        -1
    )
    d, g, k = np.ogrid[:2, :2, :16]
    bank = part[d[..., None], g[..., None], k[..., None], stamps[None]]
    return {
        "prompt": all_text,
        "p": archive["p"],
        "groups": groups,
        "index": index,
        "lexical": lexical,
        "selected": selected,
        "reply": reply,
        "time": stamps,
        "history": np.moveaxis(bank, 3, 0),
    }


def report():
    return {
        "run": 6828,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "seeds": SEEDS,
        "models": MODELS,
        "readers": READERS,
        "layout": "Historical then new prompts, first or last priority question, option order. Historical model probabilities by old ticket. New requests have four historical ids and lexical weights. History by new ticket, damage, population, path, source, channel. No priority keys, matched pairs or rewards.",
    }, prepare()


if __name__ == "__main__":
    io.save(DEST, *report())
