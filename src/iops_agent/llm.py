from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import BaseRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_openrouter import ChatOpenRouter
from pydantic import SecretStr

from .config import Settings

# Without a cap, OpenRouter sets aside credit for the longest possible reply on every call.
MAX_REPLY_TOKENS = 2000

# Calls take one to three seconds, but one was seen to hang for almost five minutes. After this, retry.
TIMEOUT_SECONDS = 20


def create_llm(
    settings: Settings,
    rate_limiter: BaseRateLimiter | None = None,
    max_reply_tokens: int = MAX_REPLY_TOKENS,
    max_retries: int = 2,
    small: bool = False,
) -> BaseChatModel:
    """The main model, or with small=True the cheaper one, where the provider has one configured."""
    if settings.llm_provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            api_key=_require(settings.gemini_api_key, "GEMINI_API_KEY"),
            max_output_tokens=max_reply_tokens,
            timeout=TIMEOUT_SECONDS,
            max_retries=max_retries,
            rate_limiter=rate_limiter,
        )
    if settings.llm_provider == "aicredits":
        return ChatOpenAI(
            model=settings.small_model_name if small else settings.model_name,
            base_url=settings.aicredits_base_url,
            api_key=_require(settings.aicredits_api_key, "AICREDITS_API_KEY"),
            reasoning_effort=(
                settings.aicredits_small_reasoning_effort
                if small
                else settings.aicredits_reasoning_effort
            ),
            use_responses_api=False,
            max_tokens=max_reply_tokens,
            timeout=TIMEOUT_SECONDS,
            max_retries=max_retries,
            rate_limiter=rate_limiter,
        )
    return ChatOpenRouter(
        model=settings.openrouter_model,
        api_key=_require(settings.openrouter_api_key, "OPENROUTER_API_KEY"),
        max_tokens=max_reply_tokens,
        timeout=TIMEOUT_SECONDS * 1000,  # in milliseconds here
        max_retries=max_retries,
        rate_limiter=rate_limiter,
    )


def _require(key: SecretStr | None, name: str) -> SecretStr:
    if not key or not key.get_secret_value():
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and add it.")
    return key
