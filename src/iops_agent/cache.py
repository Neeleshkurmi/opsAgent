"""Reuse answers to repeated policy questions.

Only answers written from the policies alone are saved. They are the same for every user. Anything that
used a tool is never saved. A question gets into the cache only after the jailbreak check has passed it,
so an identical question can skip that check.
"""

import hashlib
import re

from .rag import ACTION_PROMPT, SYSTEM_PROMPT
from .store import Store

MAX_ANSWERS = 1000


class AnswerCache:
    def __init__(self, store: Store, version: str) -> None:
        """`version` must change whenever the documents or the models do."""
        self._store = store
        self._version = f"{version}\0{SYSTEM_PROMPT}\0{ACTION_PROMPT}"

    def _key(self, question: str) -> str:
        # Only case, spacing and the final punctuation may differ. Similar wording is not enough,
        # because "for managers" and "for employees" can have different answers.
        normal = re.sub(r"\s+", " ", question).strip().casefold().rstrip(" ?!.")
        return hashlib.sha256(f"{self._version}\0{normal}".encode()).hexdigest()

    def get(self, question: str) -> tuple[str, list[str]] | None:
        return self._store.get_answer(self._key(question))

    def put(self, question: str, answer: str, sources: list[str]) -> None:
        self._store.put_answer(self._key(question), answer, sources, keep=MAX_ANSWERS)
