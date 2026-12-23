"""Cross the delivery/locker wording with the two source alphabets."""

import rtm_repair_memodaybranch_text as delivery
import rtm_repair_memodaytransfer_text as locker
from rtm_repair_memodaybranch_text import _index, _piece, _symbol


class Prompts:
    """Select the wording and the alphabet independently (0 delivery, 1 locker)."""

    def __init__(self, wording, symbols):
        self.wording = _index(wording, 2)
        self.symbols = _index(symbols, 2)
        self._text = (delivery, locker)[self.wording]

    def _labels(self, i):
        return locker._LABELS[i // 16] if self.symbols else "AB"

    def prefix(self, tok, i, bit=None):
        """Keep donors in source order even when displayed in reverse."""
        i = _index(i, 64)
        labels = self._labels(i)
        opening, join, closing = self._text._TEMPLATES[i // 8][:3]
        ids = _piece(tok, opening, first=True)
        donor = [0, 0]
        for k, tail in ((i % 2, join), (1 - i % 2, closing)):
            donor[k] = len(ids)
            ids.append(_symbol(tok, labels[k]))
            ids.extend(_piece(tok, tail))
        dest = len(ids)
        ids.append(_symbol(tok, "?" if bit is None else labels[_index(bit, 2)]))
        return ids, tuple(donor), dest

    def suffix(self, tok, i, j, pair):
        """Only the two isolated label tokens depend on the alphabet."""
        i, j = _index(i, 64), _index(j, 4)
        if len(pair) != 2:
            raise ValueError("Expected two offers")
        numbers = [1 + _index(n, 8) for n in pair]
        if self.wording and numbers[0] == numbers[1]:
            raise ValueError("The tools must propose distinct lockers")
        labels = self._labels(i)
        intro, question = self._text._TEMPLATES[i // 8][3:5]
        ids = _piece(tok, "\n" + intro)
        for k in (1, 0) if (i // 2 + j) % 2 else (0, 1):
            ids.extend(_piece(tok, "\n"))
            ids.append(_symbol(tok, labels[k]))
            ids.extend(_piece(tok, ": "))
            ids.append(_symbol(tok, str(numbers[k])))
        ids.extend(_piece(tok, "\n" + question))
        ids.append(_symbol(tok, ":"))
        return ids

    def general(self, tok, i):
        return self._text.general(tok, i)
