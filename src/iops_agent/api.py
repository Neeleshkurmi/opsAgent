import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from .agent import Agent, path_taken
from .auth import read_token
from .config import Settings
from .guard import Guard
from .index import open_index
from .llm import create_llm
from .store import Store

logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class ToolUse(BaseModel):
    tool: str
    outcome: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    path: str  # cache, simple, full or blocked
    tools: list[ToolUse]


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    read_token(settings, "")  # stop at startup, not on the first request, if JWT_SECRET is missing
    app.state.settings = settings
    app.state.store = Store(settings.database_path, settings.employees_file)
    llm = create_llm(settings)
    app.state.agent = Agent(
        settings,
        app.state.store,
        open_index(settings),
        llm,
        create_llm(settings, small=True),
        Guard(llm),
    )
    yield


app = FastAPI(title="Internal Ops Agent", lifespan=lifespan)


def signed_in_user(
    request: Request,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))
    ],
) -> str:
    state = request.app.state
    user_id = read_token(state.settings, credentials.credentials) if credentials else None
    if user_id is None or state.store.find_employee(user_id) is None:
        raise HTTPException(401, "Sign in first", headers={"WWW-Authenticate": "Bearer"})
    return user_id


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask")
def ask_agent(
    body: AskRequest, request: Request, user_id: Annotated[str, Depends(signed_in_user)]
) -> AskResponse:
    try:
        state = request.app.state.agent.ask(body.question, user_id)
    except Exception as error:
        # Usually the model provider is busy or out of credit. The request log has the error type.
        logger.exception("The request failed")
        raise HTTPException(503, "The assistant is unavailable. Please try again later.") from error
    return AskResponse(
        answer=state["answer"],
        sources=state["sources"],
        path=path_taken(state),
        tools=[ToolUse(tool=r.tool, outcome=r.outcome) for r in state.get("results", [])],
    )
