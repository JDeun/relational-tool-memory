"""Real tokenization calls. Only returned pieces cross the observation boundary."""

from functools import lru_cache

import tokenizers
from tokenizers.normalizers import BertNormalizer
from tokenizers.pre_tokenizers import BertPreTokenizer, WhitespaceSplit

PROBE = "A é 가中나 x-y"
LEFT, RIGHT = "Köln 서울漢강 a,b", "École 부산港길 z!w"
strings = ("A", "é", "가中나", "x-y", PROBE)


def call(config: int, text: str) -> tuple[str, ...]:
    if tokenizers.__version__ != "0.22.2":
        raise RuntimeError("Use tokenizers 0.22.2")
    if not 0 <= config < 16:
        raise ValueError("Unknown profile")
    normalized = BertNormalizer(
        clean_text=True,
        lowercase=bool(config & 1),
        strip_accents=bool(config & 2),
        handle_chinese_chars=bool(config & 4),
    ).normalize_str(text)
    split = BertPreTokenizer() if config & 8 else WhitespaceSplit()
    return tuple(piece for piece, _ in split.pre_tokenize_str(normalized))


@lru_cache(maxsize=8)
def table(text):
    return tuple(call(i, text) for i in range(16))
