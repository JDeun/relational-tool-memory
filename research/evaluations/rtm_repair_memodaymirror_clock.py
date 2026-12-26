"""Online reuse of exactly matching ordered or swapped policy pairs."""

import numpy as np
import rtm_repair_memodayrank_layer as rank
import rtm_repair_memodayscope_layer as scope
import torch
from rtm_repair_memodaygain_clock import _encode
from rtm_repair_memodayjoule_meter import measure
from rtm_repair_memodaylatency_run import RuleFront
from rtm_repair_memodayselect_clock import _linear_pair, design

STATE = ("h", "skip", "aux")


def plan(a, b, cache, arm):
    """Bind each request to its earliest eligible arrival, including this batch."""
    if len(a) != len(b) or not a or arm not in range(4):
        raise ValueError("Expected aligned nonempty views and a known reader")
    seen = set()
    steps = []
    missing = []
    for i, (left, right) in enumerate(zip(a, b, strict=True)):
        if left == right:
            raise ValueError("Indistinguishable policy views")
        key = (left, right)
        reverse = (right, left)
        flipped = arm in (0, 2) and (reverse in cache or reverse in seen)
        if flipped:
            key = reverse
        if arm == 3 or (key not in cache and key not in seen):
            missing.append(i)
            seen.add(key)
        steps.append((key, flipped))
    return steps, missing


def save_state(rec, i):
    return {key: rec[key][i].clone() for key in STATE}


def combine(rows):
    return {key: torch.stack([row[key] for row in rows]) for key in STATE}


class Reader:
    """One fixed model and version. The stored keys never contain order IDs or dates."""

    def __init__(self, tail, tok, w, arm, device):
        if arm not in range(4) or torch.count_nonzero(w["mean"]).item() != 0:
            raise ValueError(
                "Only a centered-at-zero direct reader can reverse the sign"
            )
        self.arm, self.tail, self.tok, self.w, self.device = arm, tail, tok, w, device
        self.cache = {}
        self.clear()
        self.state_bytes = 0

    def clear(self):
        self.cache.clear()
        self.payload = 0

    def decide(self, a, b):
        steps, missing = plan(a, b, self.cache, self.arm)
        miss = np.zeros(len(a), dtype=bool)
        calls = tokens = 0
        if missing:
            miss[missing] = True
            texts = [seq[i] for seq in (a, b) for i in missing]
            rec, calls, tokens = _encode(self.tail, self.tok, texts, self.device)
            n = len(missing)
            x = {k: v[:n] for k, v in rec.items()}
            y = {k: v[n:] for k, v in rec.items()}
            if self.arm == 2:
                score = _linear_pair(
                    x["final"], y["final"], self.w, {"final": self.w["mean"]}
                )
            else:
                score = rank.steer(self.tail, x, y, self.w["rank"])[0]
            if self.arm == 3:
                return score, x, miss, calls, tokens
            for j, i in enumerate(missing):
                key = steps[i][0]
                value = score[j].float().clone()
                states = ()
                if self.arm != 2:
                    states = tuple(
                        save_state(view, j)
                        for view in ((x, y) if self.arm == 0 else (x,))
                    )
                    self.state_bytes = sum(t.nbytes for t in states[0].values())
                self.cache[key] = (value, states)
                self.payload += value.nbytes + len(states) * self.state_bytes
        margins, states = [], []
        for key, flipped in steps:
            val, rows = self.cache[key]
            margins.append(-val if flipped else val)
            if rows:
                states.append(rows[int(flipped)])
        return (
            torch.stack(margins),
            combine(states) if states else None,
            miss,
            calls,
            tokens,
        )

    def read(self, front, pids, oids):
        a, b, days = front.fetch(pids, oids)
        margin, x, miss, calls, tokens = self.decide(a, b)
        selected = scope.lookup(margin, torch.as_tensor(days, device=self.device))
        if self.arm != 2:
            logits, _ = scope.write(
                self.tail, x, self.w["internal"], selected, "internal"
            )
            selected = logits.argmax(-1)
        return selected, margin, x, miss, calls, tokens


@torch.no_grad()
def benchmark(tail, tok, public, episodes, w, device):
    order = design()[0]
    ids = np.arange(256).reshape(32, 8)
    readers = [Reader(tail, tok, w, arm, device) for arm in range(4)]
    cache, forwards, tokens = np.zeros((3, 32, 4), dtype=np.int64)
    misses = np.zeros((32, 4, 8), dtype=bool)
    scores = np.empty((32, 4, 8), dtype=np.float32)
    count = [0] * 4

    def entry(arm):
        reader = readers[arm]

        def run(i):
            # Four warmup calls per arm. Release GPU storage before changing arms.
            warm = count[arm] < 4
            count[arm] += 1
            if i % 8 == 0:
                reader.clear()
            day, z, _, miss, calls, tok_count = reader.read(front, ids[i], order[i])
            cache[i, arm] = reader.payload
            forwards[i, arm], tokens[i, arm] = calls, tok_count
            misses[i, arm] = miss
            scores[i, arm] = z.cpu().numpy()
            if warm or i % 8 == 7:
                reader.clear()
            return day.cpu().numpy()

        return run

    with RuleFront(public, episodes) as front:
        raw = measure([entry(a) for a in range(4)], device)
        sql = front.calls
    if count != [36] * 4 or sql != 2304 or any(reader.cache for reader in readers):
        raise ValueError("Cache boundary or SQL budget failed")
    raw.update(
        timedOrder=order,
        miss=misses,
        timedMargin=scores,
        forwards=forwards,
        tokenCount=tokens,
        cache=cache,
        stateBytes=np.array(readers[0].state_bytes),
        calls=np.array(sql),
    )
    return raw


@torch.no_grad()
def repairs(tail, tok, public, episodes, w, device):
    """Rebuild the chronological cache outside timing, then serve changed and restored receipts."""
    order = design()[0]
    reader = Reader(tail, tok, w, 0, device)
    altered = {**episodes, "test_observed": episodes["test_changed"]}
    days = np.empty((3, 256), dtype=np.int64)
    margins = np.empty((3, 256), dtype=np.float32)
    values = []
    with RuleFront(public, episodes) as original, RuleFront(public, altered) as changed:
        for start in range(0, 256, 64):
            reader.clear()
            for stage, front in enumerate((original, changed, original)):
                for i in range(start, start + 64, 8):
                    ids = np.arange(i, i + 8)
                    day, z, x, miss, calls, tokens = reader.read(
                        front, ids, order[i // 8]
                    )
                    if stage and (miss.any() or calls or tokens):
                        raise ValueError(
                            "Receipt changes must not trigger policy recomputation"
                        )
                    if stage == 0:
                        values.append(
                            scope.all_days(tail, x, w["internal"], "internal")
                        )
                    margins[stage, ids] = z.cpu().numpy()
                    days[stage, ids] = day.cpu().numpy()
        sql = original.calls + changed.calls
    return {
        "hotPred": days,
        "hotMargin": margins,
        "hotValues": torch.cat(values).cpu().numpy(),
        "repairCalls": np.array(sql),
    }
