from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["aicredits", "openrouter", "gemini"] = "aicredits"
    aicredits_api_key: SecretStr | None = None
    aicredits_model: str = "openai/gpt-6-luna"
    # Answers simple policy questions. Set it to the main model to switch model routing off.
    aicredits_small_model: str = "mistralai/mistral-5-nano"
    aicredits_small_reasoning_effort: str = "minimal"
    aicredits_base_url: str = "https://api.aicredits.in/v1"
    # gpt-6-luna can call tools over this kind of API only with reasoning switched off.
    aicredits_reasoning_effort: str = "none"
    openrouter_api_key: SecretStr | None = None
    openrouter_model: str = "openai/gpt-oss-120b"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"

    jwt_secret: SecretStr | None = None

    docs_dir: Path = Path("data/handbook")
    chroma_dir: Path = Path(".chroma")
    employees_file: Path = Path("data/employees.json")
    database_path: Path = Path(".data/ops.db")

    # Chosen by measurement. See evals/results/chunking.md.
    chunk_tokens: int = Field(default=128, gt=0, le=254)
    top_k: int = Field(default=3, gt=0)

    # Speed and cost switches, so that evals/performance.py can measure with and without them.
    simple_path: bool = True
    parallel_guard: bool = True
    answer_cache: bool = True

    @property
    def model_name(self) -> str:
        return getattr(self, f"{self.llm_provider}_model")

    @property
    def small_model_name(self) -> str:
        return getattr(self, f"{self.llm_provider}_small_model", self.model_name)

    @property
    def model_slug(self) -> str:
        """The model's short name, used to keep each model's test results in its own file."""
        return self.model_name.split("/")[-1].replace(":", "-")
