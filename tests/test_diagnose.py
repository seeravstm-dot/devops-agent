"""Diagnosis: parsing a model's reply, the rules, and the fallback chain."""

from __future__ import annotations

import json

import pytest

from agent.actions import ActionRequest
from agent.diagnose import (
    DiagnoserChain,
    DiagnosisError,
    LlmDiagnoser,
    RuleDiagnoser,
    build_prompt,
    parse_decision,
)
from agent.telemetry import Probe


def probe(**overrides) -> Probe:
    defaults = dict(
        timestamp=1_700_000_000.0,
        url="http://localhost:8081/api/v1/status",
        status_code=502,
        body="Bad Gateway",
        container="mock-web-service",
        container_state="running",
        logs="2026/11/29 [error] no live upstreams",
    )
    defaults.update(overrides)
    return Probe(**defaults)


def reply(action: str, **extra) -> str:
    payload = {"status": "ANOMALY", "action": action, "reason": "because"}
    payload.update(extra)
    return json.dumps(payload)


# ------------------------------------------------------------- the prompt


def test_the_prompt_lists_the_allowed_actions() -> None:
    text = build_prompt(probe())

    for name in ("none", "fix_nginx_config", "reload_nginx", "restart_container"):
        assert repr(name) in text


def test_the_prompt_says_a_command_will_be_discarded() -> None:
    """Worth stating. It costs nothing and removes a whole class of reply."""
    flat = " ".join(build_prompt(probe()).split())

    assert "cannot write a shell command" in flat


def test_the_prompt_carries_the_telemetry_not_the_whole_object() -> None:
    text = build_prompt(probe())

    assert "no live upstreams" in text
    assert "latency_ms" not in text


def test_a_long_body_is_truncated_for_the_prompt() -> None:
    text = build_prompt(probe(body="x" * 5_000))

    assert len(text) < 4_000


# -------------------------------------------------------------- parsing


def test_a_plain_json_reply_parses() -> None:
    decision = parse_decision(reply("reload_nginx"), source="llm")

    assert decision.action == "reload_nginx"
    assert decision.source == "llm"
    assert decision.reason == "because"


def test_a_fenced_reply_parses() -> None:
    text = f"```json\n{reply('reload_nginx')}\n```"

    assert parse_decision(text, source="llm").action == "reload_nginx"


def test_a_reply_wrapped_in_prose_parses() -> None:
    text = f"Looking at the logs, I think:\n{reply('reload_nginx')}\nHope that helps."

    assert parse_decision(text, source="llm").action == "reload_nginx"


def test_params_are_carried_through() -> None:
    decision = parse_decision(
        reply("restart_container", params={"container": "mock-web-service"}), source="llm"
    )

    assert decision.params == {"container": "mock-web-service"}


def test_non_string_params_are_dropped_rather_than_coerced() -> None:
    decision = parse_decision(
        reply("restart_container", params={"container": "mock-web-service", "force": True}),
        source="llm",
    )

    assert decision.params == {"container": "mock-web-service"}


@pytest.mark.parametrize(
    "text",
    ["", "   ", "I cannot help with that.", "{broken", "[]", '"a string"', "null", "42"],
)
def test_unusable_replies_raise(text: str) -> None:
    with pytest.raises(DiagnosisError):
        parse_decision(text, source="llm")


def test_a_reply_without_an_action_raises() -> None:
    with pytest.raises(DiagnosisError, match="no string 'action'"):
        parse_decision('{"status": "ANOMALY", "reason": "hmm"}', source="llm")


@pytest.mark.parametrize(
    "action",
    [
        "rm -rf /",
        "restart_container; rm -rf /",
        "docker rm -f mock-web-service",
        "shutdown",
        "RESTART_CONTAINER",
    ],
)
def test_an_action_outside_the_allowlist_raises_at_parse_time(action: str) -> None:
    """The first of two independent checks. build_argv() is the second, and
    it is the one that cannot be bypassed."""
    with pytest.raises(DiagnosisError, match="not on the allowlist"):
        parse_decision(reply(action), source="llm")


def test_bad_params_type_raises() -> None:
    with pytest.raises(DiagnosisError, match="'params' must be an object"):
        parse_decision(reply("reload_nginx", params="container=web"), source="llm")


def test_an_overlong_reason_is_truncated() -> None:
    decision = parse_decision(
        json.dumps({"action": "none", "reason": "x" * 1_000}), source="llm"
    )

    assert len(decision.reason) == 300


# ----------------------------------------------------------------- rules


def test_a_healthy_probe_does_nothing() -> None:
    decision = RuleDiagnoser().diagnose(probe(status_code=200))

    assert decision.action == "none"


def test_a_502_from_a_running_container_fixes_the_config() -> None:
    decision = RuleDiagnoser().diagnose(probe(status_code=502))

    assert decision.action == "fix_nginx_config"
    assert decision.params == {"container": "mock-web-service"}


@pytest.mark.parametrize("status", [502, 503, 504])
def test_all_gateway_errors_are_handled(status: int) -> None:
    assert RuleDiagnoser().diagnose(probe(status_code=status)).action == "fix_nginx_config"


def test_an_exited_container_is_restarted_not_reconfigured() -> None:
    """Rewriting the config of a container that is not running does nothing,
    and the agent would then report that it had acted."""
    decision = RuleDiagnoser().diagnose(
        probe(status_code=None, container_state="exited")
    )

    assert decision.action == "restart_container"


def test_a_missing_container_is_left_alone() -> None:
    """Restarting something that does not exist fails every time, so the
    agent would spend its whole attempt budget on it."""
    decision = RuleDiagnoser().diagnose(
        probe(status_code=None, container_state="missing")
    )

    assert decision.action == "none"
    assert "deploy" in decision.reason


def test_an_unreachable_but_running_container_is_restarted() -> None:
    decision = RuleDiagnoser().diagnose(
        probe(status_code=None, container_state="running", error="ConnectionRefused")
    )

    assert decision.action == "restart_container"


def test_a_404_is_not_treated_as_a_fault() -> None:
    """A wrong URL is a configuration mistake by whoever set up the agent,
    not something to restart containers over."""
    decision = RuleDiagnoser().diagnose(probe(status_code=404))

    assert decision.action == "none"


def test_a_500_is_not_treated_as_an_infrastructure_fault() -> None:
    decision = RuleDiagnoser().diagnose(probe(status_code=500))

    assert decision.action == "none"


# ----------------------------------------------------------------- chain


class Fake:
    def __init__(
        self, name: str, decision: ActionRequest | None = None, error: str = ""
    ) -> None:
        self.name = name
        self.decision = decision
        self.error = error
        self.calls = 0

    def diagnose(self, probe: Probe) -> ActionRequest:
        self.calls += 1
        if self.decision is None:
            raise DiagnosisError(self.error or "no")
        return self.decision


def test_the_first_diagnoser_wins() -> None:
    first = Fake("first", ActionRequest("reload_nginx", source="first"))
    second = Fake("second", ActionRequest("none", source="second"))

    decision = DiagnoserChain([first, second]).diagnose(probe())

    assert decision.source == "first"
    assert second.calls == 0


def test_the_chain_falls_back_when_the_model_is_down() -> None:
    """A provider outage should cost the agent its explanation, not its
    ability to heal anything."""
    down = Fake("llm", error="HTTP 503")
    rules = RuleDiagnoser()

    decision = DiagnoserChain([down, rules]).diagnose(probe(status_code=502))

    assert decision.source == "rules"
    assert decision.action == "fix_nginx_config"


def test_a_diagnoser_that_raises_an_unexpected_error_is_skipped() -> None:
    class Buggy:
        name = "buggy"

        def diagnose(self, probe: Probe) -> ActionRequest:
            raise TypeError("bad adapter")

    decision = DiagnoserChain([Buggy(), RuleDiagnoser()]).diagnose(probe(status_code=502))

    assert decision.source == "rules"


def test_all_failing_raises_with_every_reason() -> None:
    chain = DiagnoserChain([Fake("a", error="down"), Fake("b", error="also down")])

    with pytest.raises(DiagnosisError, match="a: down; b: also down"):
        chain.diagnose(probe())


def test_an_empty_chain_is_a_configuration_error() -> None:
    with pytest.raises(ValueError, match="at least one"):
        DiagnoserChain([])


# ------------------------------------------------------------ the llm call


class FakeHttpClient:
    def __init__(self, status: int, payload: object) -> None:
        self.status = status
        self.payload = payload
        self.requests: list[dict] = []

    def post(self, path, *, headers=None, json=None):  # noqa: A002
        self.requests.append({"path": path, "headers": headers, "json": json})
        return self

    @property
    def status_code(self) -> int:
        return self.status

    @property
    def text(self) -> str:
        return str(self.payload)

    def json(self) -> object:
        return self.payload


def llm(status: int, payload: object) -> tuple[LlmDiagnoser, FakeHttpClient]:
    client = FakeHttpClient(status, payload)
    return (
        LlmDiagnoser(base_url="https://x.test/v1", api_key="k", model="m", client=client),
        client,
    )


def completion(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


def test_a_model_decision_is_used() -> None:
    diagnoser, _ = llm(200, completion(reply("reload_nginx")))

    assert diagnoser.diagnose(probe()).action == "reload_nginx"


def test_the_request_is_deterministic() -> None:
    """The same fault should produce the same decision; an agent that acts
    differently on identical input cannot be reviewed after an incident."""
    diagnoser, client = llm(200, completion(reply("none")))
    diagnoser.diagnose(probe())

    assert client.requests[0]["json"]["temperature"] == 0


@pytest.mark.parametrize("status", [401, 429, 500])
def test_an_http_error_is_a_diagnosis_error_not_a_crash(status: int) -> None:
    diagnoser, _ = llm(status, {"error": "nope"})

    with pytest.raises(DiagnosisError, match=str(status)):
        diagnoser.diagnose(probe())


def test_an_unreadable_body_is_a_diagnosis_error() -> None:
    diagnoser, _ = llm(200, {"unexpected": "shape"})

    with pytest.raises(DiagnosisError, match="unreadable"):
        diagnoser.diagnose(probe())


def test_a_hostile_model_reply_never_becomes_a_decision() -> None:
    diagnoser, _ = llm(200, completion(reply("restart_container; rm -rf /")))

    with pytest.raises(DiagnosisError, match="not on the allowlist"):
        diagnoser.diagnose(probe())
