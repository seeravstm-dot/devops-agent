"""Configuration, and the one thing it will not let you switch off."""

from __future__ import annotations

import pytest

from agent.config import ConfigError, Settings, build_diagnoser
from agent.diagnose import RuleDiagnoser


def test_it_runs_with_nothing_configured() -> None:
    """No key, no endpoint: the rule diagnoser handles everything. That is
    the designed fallback, not a crippled mode."""
    settings = Settings.load({})

    assert not settings.llm_enabled
    assert [d.name for d in build_diagnoser(settings).diagnosers] == ["rules"]


def test_a_configured_model_goes_in_front_of_the_rules() -> None:
    settings = Settings.load(
        {
            "LLM_API_KEY": "k",
            "LLM_BASE_URL": "https://x.test/v1",
            "LLM_MODEL": "some-model",
        }
    )

    assert [d.name for d in build_diagnoser(settings).diagnosers] == ["llm", "rules"]


def test_the_rules_cannot_be_removed_from_the_chain() -> None:
    """There is no setting for it. An agent that stops healing anything when
    an API is down is worse than no agent, because somebody relies on it."""
    for env in ({}, {"LLM_API_KEY": "k", "LLM_BASE_URL": "u", "LLM_MODEL": "m"}):
        chain = build_diagnoser(Settings.load(env))
        assert isinstance(chain.diagnosers[-1], RuleDiagnoser)


def test_a_half_configured_model_is_a_startup_error() -> None:
    """A key with no model silently never calls the model, and the first
    anyone notices is that the diagnoses read oddly."""
    with pytest.raises(ConfigError, match="LLM_BASE_URL or LLM_MODEL"):
        Settings.load({"LLM_API_KEY": "k"})


def test_defaults_are_sane() -> None:
    settings = Settings.load({})

    assert settings.poll_seconds == 5.0
    assert settings.max_attempts == 3
    assert settings.dry_run is False
    assert settings.max_polls is None


@pytest.mark.parametrize("value", ["1", "true", "yes", "on"])
def test_dry_run_accepts_the_usual_spellings(value: str) -> None:
    assert Settings.load({"DRY_RUN": value}).dry_run is True


@pytest.mark.parametrize("value", ["0", "false", "no", "", "off"])
def test_everything_else_is_not_a_dry_run(value: str) -> None:
    assert Settings.load({"DRY_RUN": value}).dry_run is False


def test_zero_attempts_is_refused() -> None:
    """A budget of zero means the agent watches and never acts, which is what
    DRY_RUN is for and says more clearly."""
    with pytest.raises(ConfigError, match="at least 1"):
        Settings.load({"MAX_ATTEMPTS": "0"})


@pytest.mark.parametrize("key", ["MAX_ATTEMPTS", "MAX_POLLS"])
def test_a_non_numeric_whole_number_is_refused(key: str) -> None:
    with pytest.raises(ConfigError, match="whole number"):
        Settings.load({key: "lots"})


def test_a_non_numeric_interval_is_refused() -> None:
    with pytest.raises(ConfigError, match="must be a number"):
        Settings.load({"POLL_SECONDS": "often"})


def test_the_policy_is_derived_from_the_settings() -> None:
    policy = Settings.load(
        {"POLL_SECONDS": "7", "MAX_ATTEMPTS": "2", "COOLDOWN_SECONDS": "30", "DRY_RUN": "1"}
    ).policy()

    assert (policy.poll_seconds, policy.max_attempts, policy.cooldown_seconds) == (
        7.0,
        2,
        30.0,
    )
    assert policy.dry_run is True


def test_the_target_can_be_overridden() -> None:
    settings = Settings.load(
        {"TARGET_URL": "http://other:9000/health", "TARGET_CONTAINER": "mock-postgres-db"}
    )

    assert settings.target_url == "http://other:9000/health"
    assert settings.target_container == "mock-postgres-db"
