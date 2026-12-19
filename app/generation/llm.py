import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

SETTINGS_PATH = Path("data/settings.json")


class LLMConfig(BaseModel):
    base_url: str = Field(default_factory=lambda: os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"))
    api_key: str = Field(default_factory=lambda: os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY", ""))
    model: str = Field(default_factory=lambda: os.getenv("LLM_MODEL", "openai/gpt-oss-120b"))
    reasoning_effort: str = Field(default_factory=lambda: os.getenv("LLM_REASONING", "low"))
    temperature: float = 0.0
    timeout_sec: int = 300


def load_llm_config() -> LLMConfig:
    if SETTINGS_PATH.exists():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            return LLMConfig(**{k: v for k, v in data.items() if v not in (None, "")})
        except Exception:
            logging.warning("Bad %s, using .env values", SETTINGS_PATH, exc_info=True)
    return LLMConfig()


def save_llm_config(cfg: LLMConfig) -> None:
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(cfg.model_dump_json(indent=2, exclude={"api_key"}), encoding="utf-8")


class OpenAICompatibleLLM:
    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        cfg = self.config or load_llm_config()
        client = OpenAI(
            base_url=cfg.base_url,
            api_key=cfg.api_key or "ollama",
            timeout=cfg.timeout_sec,
            max_retries=5,  # backs off on 429 errors
        )
        extra = {"reasoning_effort": cfg.reasoning_effort} if cfg.reasoning_effort else {}
        response = client.chat.completions.create(
            model=cfg.model,
            temperature=cfg.temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **extra,
        )
        return response.choices[0].message.content or "{}"