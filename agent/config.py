"""Settings from the environment, and assembling the diagnoser chain.

The rule diagnoser is always appended last and there is no option to remove
it. That is deliberate: the chain's last entry is what the agent falls back
to when the model endpoint is unreachable, and an agent that stops healing
anything because an API is down is worse than no agent, because somebody is
relying on it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .diagnose import Diagnoser, DiagnoserChain, LlmDiagnoser, RuleDiagnoser
from .runner import Policy

__all__ = ["Settings", "ConfigError", "build_diagnoser"]


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Settings:
    target_url: str = "http://localhost:8081/api/v1/status"
    target_container: str = "mock-web-service"

    poll_seconds: float = 5.0
    max_attempts: int = 3
    cooldown_seconds: float = 15.0
    max_polls: int | None = None
    dry_run: bool = False

    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""

    log_level: str = "INFO"

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key and self.llm_base_url and self.llm_model)

    @classmethod
    def load(cls, env: dict[str, str] | None = None) -> Settings:
        env = dict(os.environ if env is None else env)

        api_key = env.get("LLM_API_KEY", "").strip()
        base_url = env.get("LLM_BASE_URL", "").strip()
        model = env.get("LLM_MODEL", "").strip()

        # Half-configured is a mistake worth catching at startup: an agent
        # with a key and no model silently never calls the model, and the
        # first anyone knows is that the diagnoses read oddly.
        if api_key and not (base_url and model):
            raise ConfigError(
                "LLM_API_KEY is set but LLM_BASE_URL or LLM_MODEL is missing"
            )

        max_attempts = _int(env, "MAX_ATTEMPTS", 3)
        if max_attempts < 1:
            raise ConfigError("MAX_ATTEMPTS must be at least 1")

        return cls(
            target_url=env.get("TARGET_URL", cls.target_url),
            target_container=env.get("TARGET_CONTAINER", cls.target_container),
            poll_seconds=_float(env, "POLL_SECONDS", 5.0),
            max_attempts=max_attempts,
            cooldown_seconds=_float(env, "COOLDOWN_SECONDS", 15.0),
            max_polls=_optional_int(env, "MAX_POLLS"),
            dry_run=env.get("DRY_RUN", "0").strip() in {"1", "true", "yes", "on"},
            llm_base_url=base_url,
            llm_api_key=api_key,
            llm_model=model,
            log_level=env.get("LOG_LEVEL", "INFO").upper(),
        )

    def policy(self) -> Policy:
        return Policy(
            poll_seconds=self.poll_seconds,
            max_attempts=self.max_attempts,
            cooldown_seconds=self.cooldown_seconds,
            max_polls=self.max_polls,
            dry_run=self.dry_run,
        )


def build_diagnoser(settings: Settings) -> Diagnoser:
    diagnosers: list[Diagnoser] = []
    if settings.llm_enabled:
        diagnosers.append(
            LlmDiagnoser(
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key,
                model=settings.llm_model,
            )
        )
    diagnosers.append(RuleDiagnoser())
    return DiagnoserChain(diagnosers)


def _int(env: dict[str, str], key: str, default: int) -> int:
    try:
        return int(env.get(key, default))
    except ValueError:
        raise ConfigError(f"{key} must be a whole number, got {env.get(key)!r}") from None


def _optional_int(env: dict[str, str], key: str) -> int | None:
    raw = env.get(key, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        raise ConfigError(f"{key} must be a whole number, got {raw!r}") from None


def _float(env: dict[str, str], key: str, default: float) -> float:
    try:
        return float(env.get(key, default))
    except ValueError:
        raise ConfigError(f"{key} must be a number, got {env.get(key)!r}") from None
