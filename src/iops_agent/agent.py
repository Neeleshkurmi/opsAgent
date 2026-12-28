"""The whole agent: builds the graph from the settings, and logs every request."""

import json
import time
from functools import cache

from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore

from .cache import AnswerCache
from .config import Settings
from .embeddings import LocalEmbeddings
from .graph import State, ask, build_graph
from .guard import Guard
from .index import fingerprint
from .pii import redact
from .simple import SimpleQuestions
from .store import Store
from .usage import UsageRecorder


@cache
def _simple_questions() -> SimpleQuestions:
    """Reading the examples takes a few seconds, so every agent in the process shares them."""
    return SimpleQuestions(LocalEmbeddings())


class Agent:
    def __init__(
        self,
        settings: Settings,
        store: Store,
        documents: VectorStore,
        llm: BaseChatModel,
        small_llm: BaseChatModel,
        guard: Guard | None,
    ) -> None:
        self._store = store
        version = f"{fingerprint(settings)} {settings.model_name} {settings.small_model_name}"
        self._graph = build_graph(
            documents,
            llm,
            store,
            settings.top_k,
            guard,
            small_llm=small_llm,
            simple=_simple_questions() if settings.simple_path else None,
            cache=AnswerCache(store, version) if settings.answer_cache else None,
            parallel_guard=settings.parallel_guard,
        )

    def ask(self, question: str, user_id: str) -> State:
        usage = UsageRecorder()
        start = time.perf_counter()
        state: State = {}
        error = None
        try:
            state = ask(self._graph, question, user_id, [usage])
            return state
        except Exception as exception:
            error = type(exception).__name__
            raise
        finally:
            self._store.log_request(
                user_id=user_id,
                question=redact(question),
                path="error" if error else path_taken(state),
                tools=json.dumps([[r.tool, r.outcome] for r in state.get("results", [])]),
                seconds=round(time.perf_counter() - start, 3),
                model_calls=json.dumps(usage.calls),
                cost_usd=usage.cost_usd,
                error=error,
            )


def path_taken(state: State) -> str:
    if state["cached"]:
        return "cache"
    if state["blocked"]:
        return "blocked"
    return "full" if state.get("messages") else "simple"
