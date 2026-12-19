import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value or value.startswith("<"):
        raise ValueError(f"Set {name} in the environment or in .env.")
    return value


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str = field(repr=False)
    model: str
    search_provider: Literal["srezai", "disabled"]

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(ROOT / ".env")
        provider = os.getenv("WEB_SEARCH_PROVIDER", "srezai").strip().lower()
        if provider not in ("srezai", "disabled"):
            raise ValueError("WEB_SEARCH_PROVIDER must be srezai or disabled.")
        return cls(
            base_url=required_env("LITELLM_BASE_URL"),
            api_key=required_env("LITELLM_API_KEY"),
            model=required_env("MODEL_NAME"),
            search_provider=provider,
        )
