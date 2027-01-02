"""One research request using the learned adapter. Inputs are trusted Python literals."""

import json
from dataclasses import replace
from threading import Lock

import rtm_repair_memolive_data as src
import torch
from rtm_failure_log_read import alternatives
from rtm_repair_apimemo_run import part
from rtm_repair_memolive_export import ROOT
from rtm_repair_memolive_layer import Episode, Live

_DIGEST = {
    "qwen": "662b2e4853933c4eded707c24e066c9aed2c36eb4eed978c7e2dea5fee8b20ce",
    "gemma": "3ed3eda4913fc5dd3cc667acfd31326ea4accdf7b220a24956ae381d597b04db",
}
_SERIAL = Lock()


def load_adapter(name, device):
    """Load only the three trained matrices for the indicated frozen checkpoint."""
    if name not in src.MODELS:
        raise ValueError("Unknown frozen checkpoint")
    meta = ROOT / (name + ".json")
    saved = src.io.load(meta, _DIGEST[name])
    if set(saved) != set(src.WEIGHTS):
        raise ValueError("Unexpected checkpoint contents")
    with torch.random.fork_rng(devices=[]):
        module = Live(saved, device)
    module.info = json.loads(meta.read_text())
    return module


def prompt(tok, first, second, query, language):
    if language not in ("ko", "en"):
        raise ValueError("Expected ko or en")
    ko = language == "ko"
    blank = part(tok, " ") * 17 + part(tok, "?")
    if len(blank) != 18:
        raise ValueError("Expected a fixed result span")
    x, a, b = query
    return (
        part(tok, "F" + first + " = ", True)
        + blank
        + part(tok, "\n")
        + part(tok, "F" + second + " = ")
        + blank
        + part(tok, "\n")
        + part(
            tok,
            "같은 함수에서 다음 호출의 반환값을 고르세요.\n"
            if ko
            else "Choose the return value of the same function.\n",
        )
        + part(tok, "F" + x)
        + part(tok, "\nA. ")
        + part(tok, a)
        + part(tok, "\nB. ")
        + part(tok, b)
        + part(tok, "\n정답 (A 또는 B):" if ko else "\nAnswer (A or B):")
    )


@torch.no_grad()
def predict(net, tok, adapter, *, past, probe, query, language="ko", ignore_past=False):
    """Return the chosen literal and signed score. Never execute the target function."""
    if past is None or len(past) != 2 or len(probe) != 2 or len(query) != 3:
        raise ValueError(
            "Supply two observed calls and two candidate outputs for the new input"
        )
    x, a, b = query
    if a == b:
        raise ValueError("Identical choices")
    observation = Episode(None if ignore_past else past, probe, query)
    views = [observation, replace(observation, query=(x, b, a))]
    rows = [prompt(tok, past[0], probe[0], e.query, language) for e in views]
    device = net.lm_head.weight.device
    ids, _ = alternatives(tok)
    if hasattr(adapter, "info") and (
        adapter.info["ids"] != ids
        or adapter.adapter.write.weight.shape[0] != net.lm_head.weight.shape[1]
    ):
        raise ValueError("Incompatible tokenizer or model width")
    # Only callers through this entry point share the lock. Use a dedicated model.
    with _SERIAL:
        logits, _ = adapter.run(net, torch.tensor(rows, device=device), views)
    margin = logits[:, ids[0]].double() - logits[:, ids[1]].double()
    diff = float(margin[0] - margin[1])
    if not torch.isfinite(margin).all():
        raise ValueError("Nonfinite scores")
    return (None if abs(diff) <= 1e-12 else a if diff > 0 else b), diff
