"""Split a streamed model reply into sentences safe to speak.

A sentence ends at . ! ? or an ellipsis when whitespace follows, or at the
end of the reply. Abbreviations (Dr., Mr.), initials (J. R. R.), and decimals
(3.14) are not boundaries. The buffer only cuts once the character after the
punctuation is known, so a chunk that ends on "." waits for the next delta.
"""

from __future__ import annotations

_ENDERS = '.!?'
_ELLIPSIS = '\u2026'
_CLOSERS = set('"\'\u201d\u2019)]')
# Single-letter tokens (initials, "e.g.", "a.m.") are handled separately.
_ABBREVIATIONS = frozenset({
    'mr', 'mrs', 'ms', 'miss', 'dr', 'prof', 'sr', 'jr', 'st', 'vs', 'etc',
    'fig', 'gen', 'rev', 'hon', 'pres', 'gov', 'sen', 'rep', 'inc', 'ltd',
    'co', 'ave', 'blvd', 'rd', 'mt', 'capt', 'col', 'sgt', 'lt',
    'jan', 'feb', 'mar', 'apr', 'jun', 'jul', 'aug', 'sep', 'sept', 'oct',
    'nov', 'dec',
})


class SentenceBuffer:
    """Accumulate text deltas and release each finished sentence."""

    def __init__(self) -> None:
        self.buf = ''

    def push(self, delta: str) -> list[str]:
        if not delta:
            return []
        self.buf += delta
        return self._drain()

    def flush(self) -> list[str]:
        """Release a trailing fragment that never saw following whitespace."""
        found = self._drain()
        rest = self.buf.strip()
        self.buf = ''
        if rest:
            found.append(rest)
        return found

    def _drain(self) -> list[str]:
        found: list[str] = []
        while True:
            split_at = self._boundary()
            if split_at is None:
                return found
            sentence = self.buf[:split_at].strip()
            self.buf = self.buf[split_at:].lstrip()
            if sentence:
                found.append(sentence)

    def _boundary(self) -> int | None:
        index = 0
        size = len(self.buf)
        while index < size:
            char = self.buf[index]
            if char not in _ENDERS and char != _ELLIPSIS:
                index += 1
                continue
            # The first dots of "..." are not the boundary. The last one can be.
            if char == '.' and index + 1 < size and self.buf[index + 1] == '.':
                index += 1
                continue
            end = index + 1
            while end < size and self.buf[end] in _CLOSERS:
                end += 1
            if end >= size:
                # More text may still cancel this mark (3. then 14). Wait.
                return None
            if not self.buf[end].isspace():
                index += 1
                continue
            if char == '.' and self._false_period(index):
                index += 1
                continue
            return end
        return None

    def _false_period(self, period_index: int) -> bool:
        cursor = period_index - 1
        while cursor >= 0 and self.buf[cursor].isalpha():
            cursor -= 1
        word = self.buf[cursor + 1:period_index]
        if not word:
            return False
        if len(word) == 1:
            return True
        return word.lower() in _ABBREVIATIONS


def split_sentences(text: str) -> list[str]:
    """Split a finished reply. Empty input yields no sentences."""
    buffer = SentenceBuffer()
    parts = buffer.push(text or '')
    parts.extend(buffer.flush())
    return parts
