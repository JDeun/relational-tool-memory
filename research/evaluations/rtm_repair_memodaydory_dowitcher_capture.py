"""DOWITCHER. Verify the token bags, then add shallow controls to the frozen intervention."""

from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_dovekie_capture as d
import torch
from rtm_repair_memodaydory_dowitcher_device import verify_bags
from rtm_repair_memodaydory_dowitcher_read import bins, lexical3, triples
from rtm_repair_memodaydory_eider_read import lexical, position
from rtm_repair_memodaydory_pochard_capture import table_sequence
from rtm_repair_memodaydory_redhead_capture import panel


def controls(net, ids, masks, prompts):
    emb = net.w["model.embed_tokens.weight"]
    features = {"lexical": lexical(prompts), "tri": lexical3(prompts)}
    for method, reader in (
        ("position", position),
        ("triple", triples),
        ("lowrank", bins),
    ):
        h = torch.cat(
            [
                reader(emb[x], m)
                for x, m in zip(ids.split(d.BATCH), masks.split(d.BATCH), strict=True)
            ]
        )
        if not h.isfinite().all():
            raise ArithmeticError("invalid embedding control")
        features[method] = h.numpy()
    return features


@torch.no_grad()
def capture(checkpoint, prompts, histories, train):
    from rtm_repair_memodaydory_duet_capture import load_native
    from rtm_repair_memodaydory_gudgeon_policy import memory
    from tokenizers import Tokenizer

    del train
    ht, hv = histories
    if len(prompts) != 1280 or len(ht["tools"]) != 256 or len(hv["tools"]) != 1024:
        raise ValueError("unexpected batch count")
    torch.set_num_threads(6)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint = Path(checkpoint)
    net = load_native(checkpoint, prefill=True)
    if net.w["model.embed_tokens.weight"].size(1) != 3072:
        raise ValueError("expected Dory width 3072")
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    ids, masks, cost = d.tokens(tokenizer, prompts)
    info = np.concatenate((memory(ht), memory(hv)), axis=0)
    edited = (np.asarray(hv["tools"])[:, None] == 0) & (np.arange(2) == 0)
    if edited.sum() != 128:
        raise ValueError("unexpected edit count")
    # A failed check is retained in the verification record and bars promotion.
    same_bags = verify_bags(tokenizer, prompts)
    cache, proof = panel(net, ids, masks, cost[:, 0], info, edited, table_sequence(hv))
    cache.update(controls(net, ids, masks, prompts))
    proof["sameTokenBags"] = bool(same_bags)
    return cache, proof
